"""
Which audio track is the soundtrack (episort.audio_tracks), on synthetic files:
a "soundtrack" of noise bursts, a second mix of it (filtered, quieter, 3 ms late),
and a commentary (the soundtrack ducked 12 dB under bursts of its own). No media
in git: every file is built here with numpy and ffmpeg. Whisper is a fake that
returns the captions' words for the soundtrack and other words for anything else.
"""
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

import identifier as I
from episort import api
from episort.audio_tracks import AudioTracks, classify_audio_tracks

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="needs ffmpeg and ffprobe")

RATE = 16000
SECONDS = 240  # long enough that the words step listens 72 s in, as it would in an episode
SCRIPT = ("the painting was never in the vault and you know it neal said the agent "
          "we checked every frame of the security footage twice before the auction ") * 3
CHATTER = ("so this was our first day on the set and i remember the heat that afternoon "
           "everyone was laughing between takes because the lights kept failing ") * 3


def _bursts(rng: np.random.Generator, n: int) -> np.ndarray:
    """Noise in bursts of half a second to two seconds, like speech and effects."""
    x = rng.standard_normal(n)
    env = np.zeros(n)
    i = 0
    while i < n:
        length = int(rng.uniform(0.5, 2.0) * RATE)
        env[i: i + length] = rng.uniform(0.3, 1.0)
        i += length + int(rng.uniform(0.1, 0.8) * RATE)
    return x * env * 0.2


@pytest.fixture(scope="module")
def sounds():
    rng = np.random.default_rng(7)
    n = SECONDS * RATE
    soundtrack = _bursts(rng, n)
    other_mix = 0.7 * np.convolve(soundtrack, [0.5, 0.5], mode="same")
    other_mix = np.concatenate([np.zeros(48), other_mix[:-48]])  # 3 ms late
    commentary = 0.25 * soundtrack + _bursts(rng, n)
    return {"soundtrack": soundtrack, "other_mix": other_mix, "commentary": commentary,
            "dub": 0.25 * soundtrack + _bursts(rng, n)}


def _wav(path: Path, x: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _srt(path: Path, text: str) -> Path:
    words = text.split()
    cues, t, k = [], 1.0, 0
    while t < SECONDS - 3:
        line = " ".join(words[k % len(words): k % len(words) + 6]) or "..."
        a, b = t, t + 2.5
        cues.append(f"{len(cues) + 1}\n{_ts(a)} --> {_ts(b)}\n{line}\n")
        t, k = t + 3.0, k + 6
    path.write_text("\n".join(cues))
    return path


def _ts(s: float) -> str:
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(sec):02d},{int(round((sec % 1) * 1000)):03d}"


def _mkv(tmp: Path, name: str, sounds: dict, tracks: list[tuple[str, dict]], captions: bool = False) -> Path:
    """tracks: (sound name, {"language", "title", "default"}) in order."""
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for k, (sound, _) in enumerate(tracks):
        cmd += ["-i", str(_wav(tmp / f"{name}-{k}.wav", sounds[sound]))]
    if captions:
        cmd += ["-i", str(_srt(tmp / f"{name}.srt", SCRIPT))]
    for k in range(len(tracks)):
        cmd += ["-map", f"{k}:a"]
    if captions:
        cmd += ["-map", f"{len(tracks)}:s", "-c:s", "srt", "-metadata:s:s:0", "language=eng"]
    cmd += ["-c:a", "flac"]
    for k, (_, tags) in enumerate(tracks):
        cmd += [f"-metadata:s:a:{k}", f"language={tags.get('language', 'eng')}",
                f"-metadata:s:a:{k}", f"title={tags.get('title', '')}",
                f"-disposition:a:{k}", "default" if tags.get("default") else "0"]
    out = tmp / f"{name}.mkv"
    subprocess.run(cmd + [str(out)], check=True)
    return out


class FakeWhisper:
    """The soundtrack's tracks say the script; anything else chatters."""

    def __init__(self, script_tracks: set[int]):
        self.script_tracks = script_tracks
        self.calls: list[tuple[int, float, float]] = []

    def __call__(self, stream: int, start: float, seconds: float) -> str:
        self.calls.append((stream, start, seconds))
        return SCRIPT if stream in self.script_tracks else CHATTER


def roles(r: AudioTracks) -> list[str]:
    return [t.role for t in r.tracks]


def test_one_track_is_the_soundtrack(tmp_path, sounds):
    f = _mkv(tmp_path, "one", sounds, [("soundtrack", {"default": True})])
    r = classify_audio_tracks(f)
    assert (r.main, r.sure, r.how, roles(r)) == (0, True, "single", ["main"])


def test_a_title_naming_a_commentary_decides_it(tmp_path, sounds):
    f = _mkv(tmp_path, "tags", sounds, [("soundtrack", {"default": True}),
                                         ("commentary", {"title": "Director's Commentary"})])
    r = classify_audio_tracks(f)
    assert (r.main, r.sure, r.how, r.commentary) == (0, True, "tags", [1])


def test_two_mixes_of_the_soundtrack_agree(tmp_path, sounds):
    f = _mkv(tmp_path, "mixes", sounds, [("soundtrack", {"default": True, "title": "Stereo"}),
                                          ("other_mix", {"title": "Surround 5.1"})])
    r = classify_audio_tracks(f)
    assert (r.main, r.sure, r.how, roles(r)) == (0, True, "sound", ["main", "same"])
    assert r.similarity["0-1"] > 0.9


def test_the_odd_track_out_is_a_commentary(tmp_path, sounds):
    f = _mkv(tmp_path, "three", sounds, [("commentary", {"default": True, "title": "Stereo"}),
                                          ("soundtrack", {"title": "Surround 5.1"}),
                                          ("other_mix", {})])
    r = classify_audio_tracks(f)
    assert (r.main, r.sure, r.how, r.commentary) == (1, True, "sound", [0])
    assert roles(r) == ["commentary", "main", "same"]
    assert r.similarity["0-1"] < 0.5 and r.similarity["1-2"] > 0.9


def test_a_tie_is_settled_by_the_captions(tmp_path, sounds):
    """Two tracks that differ, the commentary first and flagged default (as a DVD can
    have it): the words of a minute of each, against the file's captions."""
    f = _mkv(tmp_path, "tie", sounds, [("commentary", {"default": True, "title": "Stereo"}),
                                        ("soundtrack", {"title": "Surround 5.1"})], captions=True)
    whisper = FakeWhisper({1})
    r = classify_audio_tracks(f, transcribe=whisper)
    assert (r.main, r.sure, r.how, r.commentary) == (1, True, "captions", [0])
    assert r.words["1"] > 0.9 and r.words["0"] < 0.2
    assert sorted(s for s, _, _ in whisper.calls) == [0, 1]
    assert all(start == pytest.approx(SECONDS * 0.3) and seconds == 60 for _, start, seconds in whisper.calls)


def test_without_captions_a_tie_uses_the_reference_scripts(tmp_path, sounds):
    f = _mkv(tmp_path, "refs", sounds, [("commentary", {"default": True}), ("soundtrack", {})])
    r = classify_audio_tracks(f, transcribe=FakeWhisper({1}), references=lambda: ["unrelated words here", SCRIPT])
    assert (r.main, r.sure, r.how, r.commentary) == (1, True, "references", [0])


def test_an_unsettled_tie_names_no_commentary(tmp_path, sounds):
    f = _mkv(tmp_path, "unsure", sounds, [("soundtrack", {}), ("commentary", {"default": True})], captions=True)
    r = classify_audio_tracks(f)  # no transcriber
    assert (r.main, r.sure, r.how, r.commentary) == (1, False, "default", [])
    assert roles(r) == ["different", "main"]
    # words that don't tell them apart don't settle it either
    r = classify_audio_tracks(f, transcribe=FakeWhisper({0, 1}))
    assert (r.sure, r.commentary) == (False, [])


def test_other_languages_are_left_out(tmp_path, sounds):
    f = _mkv(tmp_path, "langs", sounds, [("soundtrack", {"default": True}), ("dub", {"language": "spa"})])
    r = classify_audio_tracks(f)
    assert (r.main, r.sure, r.how, roles(r)) == (0, True, "single", ["main", "other_language"])


def test_round_trip_and_summary(tmp_path, sounds):
    f = _mkv(tmp_path, "trip", sounds, [("commentary", {"default": True, "title": "Stereo"}),
                                         ("soundtrack", {"title": "Surround 5.1"}), ("other_mix", {})])
    r = classify_audio_tracks(f)
    d = r.to_dict()
    assert d["commentary"] == [0] and AudioTracks.from_dict(d) == r
    assert d["summary"] == ("Track 2 (Surround 5.1) is the soundtrack; track 1 (Stereo) is a commentary; "
                            "track 3 (mono) is the same soundtrack (by sound)")


def test_commands_go_through_run(tmp_path, sounds):
    f = _mkv(tmp_path, "run", sounds, [("soundtrack", {"default": True}), ("other_mix", {})])
    seen = []

    def run(cmd, **kw):
        seen.append(cmd[0])
        return subprocess.run(cmd, **kw)

    classify_audio_tracks(f, run=run)
    assert seen[0] == "ffprobe" and set(seen[1:]) == {"ffmpeg"} and len(seen) == 6


def test_whisper_hears_the_soundtrack_not_the_first_track(tmp_path, sounds, monkeypatch):
    """The engine: a file with no subtitles whose first track is a commentary.
    Whisper's transcript comes from the soundtrack, and the choice is reported."""
    f = _mkv(tmp_path, "engine", sounds, [("commentary", {"default": True}), ("soundtrack", {})], captions=False)
    heard = []

    def fake_transcribe(mkv, model, minutes, url, local, skip_seconds=0, audio_stream=None, initial_prompt=None):
        heard.append((audio_stream, minutes))
        return SCRIPT if audio_stream == 1 else CHATTER

    monkeypatch.setattr(I, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(I, "MIN_DURATION_SECONDS", 60)
    ref = tmp_path / "S01E01.srt"
    _srt(ref, SCRIPT)
    text, _ = I.get_transcript(f, "medium", 0, 60, False, "http://x.invalid", True, references=[ref])
    assert text == SCRIPT
    assert heard[-1] == (1, 0)  # the whole file, from the soundtrack
    assert sorted(heard[:2]) == [(0, 1), (1, 1)]  # a minute of each to settle the tie
    assert I._AUDIO_CHOICES[str(f)]["commentary"] == [0]


def test_identify_reports_every_files_audio(tmp_path, sounds, monkeypatch):
    """The library API's evidence carries the check even when the text came from
    subtitles (the check runs after matching)."""
    f = _mkv(tmp_path, "api", sounds, [("commentary", {"default": True}), ("soundtrack", {}), ("other_mix", {})])
    found = api._audio_or_none(f, api.IdentifyConfig(whisper="none"), lambda: [])
    assert found is not None and found.commentary == [0]
    m = api.match_from_result({"file": f.name, "path": str(f), "status": "matched", "confidence": 1.0,
                               "episode": {"season": 1, "number": 1, "name": "Pilot"},
                               "audio": found.to_dict()})
    assert m.evidence["audio"]["commentary"] == [0]


def test_the_transcript_cache_key_names_the_audio_check(tmp_path, monkeypatch):
    """A cached transcript made before (or by another version of) the audio check
    isn't served: it may have come from a commentary."""
    f = tmp_path / "x.mkv"
    f.write_bytes(b"x")
    key = I._transcript_cache_key(f, "m", 0, 60, "u", True, None)
    monkeypatch.setattr(I, "AUDIO_TRACKS_VERSION", I.AUDIO_TRACKS_VERSION + 1)
    assert I._transcript_cache_key(f, "m", 0, 60, "u", True, None) != key
