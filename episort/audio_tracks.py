"""
Which of a file's audio tracks is the episode's soundtrack, and which are commentaries.

DVD rips name their tracks by layout ("Surround 5.1", "Stereo") or not at all, so a
commentary rarely says so in its tags. classify_audio_tracks() checks, cheapest first:

1. Tags. A title (or disposition) naming a commentary or an audio description decides
   that track.
2. Sound. The other tracks in the main language are compared over a few 20-second
   windows (mono, 8 kHz, best alignment within 50 ms). Two mixes of one soundtrack
   correlate near 1: 0.996-0.999 for HandBrake's AAC + AC3 pairs. White Collar
   S01E01's commentary measured 0.04-0.21 against its 5.1 track. Tracks that agree
   form a group. The largest group is the soundtrack, and every other track is a
   commentary.
3. Words, only to settle a tie (two tracks that differ, and nothing to outvote
   either). A minute of each track is transcribed, and its word pairs are looked up
   in the file's own captions for that minute, or else in the season's reference
   subtitles. White Collar S01E01, two minutes tried: the 5.1 track scored 0.74 and
   0.92 against the captions and 0.71 and 0.94 against the references; the
   commentary, which has the episode's audio under it, 0.19-0.35.
   The timing of the captions alone (speech loudness against caption on/off) was
   tried first and isn't reliable: rolled-up captions stay on screen 60-80% of the
   time, and the commentary's own dialogue follows them whenever the commentators
   pause.

When nothing settles a tie the result isn't sure: the default (or first) track is
taken, and no track is called a commentary.

Every command goes through `run` (subprocess.run's signature), so a caller can record
them.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np

Role = Literal["main", "same", "commentary", "description", "different", "other_language"]
How = Literal["none", "single", "tags", "sound", "captions", "references", "default"]
Transcriber = Callable[[int, float, float], Optional[str]]  # (stream index, start s, seconds) -> text
References = Union[Sequence[str], Callable[[], Sequence[str]]]

VERSION = 1

RATE = 8000                # Hz: plenty for telling two mixes apart
SOUND_WINDOWS = 5
SOUND_WINDOW_S = 20.0
SOUND_MAX_LAG_S = 0.05     # two mixes of a soundtrack can be a few ms apart
SAME_MIN = 0.5             # the same soundtrack: measured 0.996+; a commentary: 0.21 at most

WORDS_SECONDS = 60.0       # transcribed from each tied track (Whisper takes whole minutes)
WORDS_CAPTION_PAD_S = 10.0 # captions this far either side of the minute count too
WORDS_MIN_PAIRS = 20       # fewer transcribed word pairs than this scores 0
WORDS_FLOOR = 0.5          # the soundtrack's share of word pairs found
WORDS_MARGIN = 0.2         # and its lead over every other track

SILENT_RMS = 1e-4          # about -80 dBFS

_ENGLISH = {"eng", "en", "und", ""}
_COMMENTARY_WORDS = ("commentary", "director", "cast")
_DESCRIPTION_WORDS = ("description", "described", "visually impaired")
_TEXT_SUBTITLES = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
_SRT_TIME = re.compile(r"-->")
_WORD_RE = re.compile(r"[a-z']+")
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]*\}")


@dataclass
class AudioTrack:
    index: int                  # the stream's index in the file
    order: int                  # its place among the file's audio streams (ffmpeg's a:N)
    language: str
    channels: Optional[int]
    title: str
    default: bool
    role: Role = "main"


@dataclass
class AudioTracks:
    """The verdict. `main` is the stream index of the soundtrack (None when the file
    has no audio). `sure` is False when nothing settled a tie: `main` is then a guess
    and the other tracks are "different", never "commentary"."""

    tracks: list[AudioTrack]
    main: Optional[int]
    sure: bool
    how: How
    similarity: dict[str, float] = field(default_factory=dict)  # "1-2": median correlation
    words: dict[str, float] = field(default_factory=dict)       # "2": share of word pairs found
    note: str = ""
    version: int = VERSION

    @property
    def commentary(self) -> list[int]:
        return [t.index for t in self.tracks if t.role == "commentary"]

    def role_of(self, index: int) -> Optional[Role]:
        return next((t.role for t in self.tracks if t.index == index), None)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["commentary"] = self.commentary
        d["summary"] = self.summary()
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AudioTracks":
        return cls(
            tracks=[AudioTrack(**t) for t in d.get("tracks") or []],
            main=d.get("main"), sure=bool(d.get("sure")), how=d.get("how", "none"),
            similarity=dict(d.get("similarity") or {}), words=dict(d.get("words") or {}),
            note=d.get("note", ""), version=int(d.get("version", VERSION)),
        )

    def summary(self) -> str:
        """One line for a log or a page."""
        def name(t: AudioTrack) -> str:
            label = t.title or {1: "mono", 2: "stereo", 6: "5.1", 8: "7.1"}.get(t.channels or 0, "")
            return f"track {t.order + 1}" + (f" ({label})" if label else "")

        main = next((t for t in self.tracks if t.index == self.main), None)
        if main is None:
            return "no audio"
        parts = [f"{name(main)} is the soundtrack" + ("" if self.sure else " (a guess)")]
        for role, words in (("commentary", "a commentary"), ("same", "the same soundtrack"),
                            ("description", "an audio description"), ("different", "different, not sure how")):
            names = [name(t) for t in self.tracks if t.role == role]
            if names:
                parts.append(f"{', '.join(names)} {'is' if len(names) == 1 else 'are'} {words}")
        line = "; ".join(parts) + f" ({_HOW[self.how]})"
        return line[:1].upper() + line[1:]


_HOW = {"none": "no audio", "single": "one track", "tags": "by its tags", "sound": "by sound",
        "captions": "by its words, against the captions", "references": "by its words, against the scripts",
        "default": "the default track"}


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------
def classify_audio_tracks(
    path: Union[str, Path],
    *,
    media_info: Optional[Mapping[str, Any]] = None,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    run: Optional[Callable[..., Any]] = None,
    transcribe: Optional[Transcriber] = None,
    references: Optional[References] = None,
) -> AudioTracks:
    """Classify path's audio tracks. media_info is ffprobe's JSON (-show_streams
    -show_format) when the caller already has it. transcribe settles a tie, against
    the file's captions or else `references` (the season's reference subtitles, as
    text, or a callable returning them)."""
    run = run or subprocess.run
    path = Path(path)
    if media_info is None:
        media_info = _ffprobe(path, ffprobe, run)
    tracks = _tracks(media_info)
    if not tracks:
        return AudioTracks([], None, True, "none")

    langs = _main_languages(tracks)
    for t in tracks:
        t.role = (_role_from_tags(t, media_info) or "main") if t.language in langs else "other_language"
    candidates = [t for t in tracks if t.role == "main"]
    tagged = any(t.role in ("commentary", "description") for t in tracks)
    if not candidates:  # every track in the language is tagged a commentary: take one anyway
        pick = _pick([t for t in tracks if t.language in langs] or tracks)
        return AudioTracks(tracks, pick.index, False, "default", note="every track is tagged a commentary")
    if len(candidates) == 1:
        return AudioTracks(tracks, candidates[0].index, True, "tags" if tagged else "single")

    duration = _duration(media_info)
    similarity = _similarity(path, candidates, duration, ffmpeg, run)
    groups = _groups(candidates, similarity)
    top = [g for g in groups if len(g) == len(groups[0])]
    result = AudioTracks(tracks, None, True, "sound",
                         similarity={f"{a}-{b}": round(v, 3) for (a, b), v in similarity.items()})
    if len(top) == 1:
        return _settle(result, groups, top[0])

    reps = {_pick(g).index: g for g in top}
    if transcribe is not None:
        start = duration * 0.3 if duration > WORDS_SECONDS * 3 else 0.0
        refs: Optional[References] = None
        how: How = "captions"
        caption = _caption_stream(media_info, langs)
        if caption is not None:
            text = _caption_text(path, caption, max(0.0, start - WORDS_CAPTION_PAD_S),
                                 WORDS_SECONDS + 2 * WORDS_CAPTION_PAD_S, ffmpeg=ffmpeg, run=run)
            if len(_pairs(text)) >= WORDS_MIN_PAIRS:
                refs = [text]
        if refs is None and references is not None:
            refs, how = references, "references"
        if refs is not None:
            scores = _word_scores(list(reps), start, transcribe, refs)
            result.words = {str(k): round(v, 3) for k, v in scores.items()}
            winner = _decide(scores, WORDS_FLOOR, WORDS_MARGIN)
            if winner is not None:
                result.how = how
                return _settle(result, groups, reps[winner])

    pick = _pick([t for g in top for t in g])
    for t in candidates:
        t.role = "main" if t is pick else ("same" if _same_group(groups, t, pick) else "different")
    result.main, result.sure, result.how = pick.index, False, "default"
    result.note = "the tracks differ, and nothing settled which is the soundtrack"
    return result


def _settle(result: AudioTracks, groups: list[list[AudioTrack]], main_group: list[AudioTrack]) -> AudioTracks:
    main = _pick(main_group)
    for g in groups:
        for t in g:
            t.role = "main" if t is main else ("same" if g is main_group else "commentary")
    result.main = main.index
    return result


def _same_group(groups: list[list[AudioTrack]], a: AudioTrack, b: AudioTrack) -> bool:
    return any(a in g and b in g for g in groups)


def _pick(tracks: Sequence[AudioTrack]) -> AudioTrack:
    """The default-flagged track, else the first."""
    return min(tracks, key=lambda t: (not t.default, t.order))


def _decide(scores: Mapping[int, float], floor: float, margin: float) -> Optional[int]:
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if not ranked or ranked[0][1] < floor:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0][0]


# ---------------------------------------------------------------------------
# Streams and tags
# ---------------------------------------------------------------------------
def _text(out: Any) -> str:
    return out.decode("utf-8", "replace") if isinstance(out, bytes) else (out or "")


def _ffprobe(path: Path, ffprobe: str, run: Callable[..., Any]) -> dict[str, Any]:
    r = run([ffprobe, "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(path)],
            capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return {}
    try:
        return json.loads(_text(r.stdout))
    except ValueError:
        return {}


def _language(s: Mapping[str, Any]) -> str:
    lang = str((s.get("tags") or {}).get("language") or "und").lower()
    return "eng" if lang == "en" else lang


def _tracks(media_info: Mapping[str, Any]) -> list[AudioTrack]:
    audio = [s for s in media_info.get("streams") or [] if s.get("codec_type") == "audio"]
    return [AudioTrack(index=int(s.get("index", i)), order=i, language=_language(s),
                       channels=s.get("channels"), title=str((s.get("tags") or {}).get("title") or ""),
                       default=bool((s.get("disposition") or {}).get("default")))
            for i, s in enumerate(audio)]


def _main_languages(tracks: Sequence[AudioTrack]) -> set[str]:
    """English (with untagged tracks) when any track is; else the first track's language."""
    if any(t.language in _ENGLISH for t in tracks):
        return set(_ENGLISH)
    return {tracks[0].language, "und", ""}


def _role_from_tags(t: AudioTrack, media_info: Mapping[str, Any]) -> Optional[Role]:
    stream = next((s for s in media_info.get("streams") or [] if s.get("index") == t.index), {})
    disp = stream.get("disposition") or {}
    title = t.title.lower()
    if disp.get("comment") or any(w in title for w in _COMMENTARY_WORDS):
        return "commentary"
    if disp.get("visual_impaired") or any(w in title for w in _DESCRIPTION_WORDS):
        return "description"
    return None


def _duration(media_info: Mapping[str, Any]) -> float:
    try:
        return float((media_info.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _window_starts(duration: float, count: int, seconds: float) -> list[float]:
    """count windows of `seconds`, spread over the middle 90% of the file."""
    if duration <= seconds * 1.5:
        return [0.0]
    lo, hi = duration * 0.05, duration * 0.95 - seconds
    if hi <= lo:
        return [max(0.0, (duration - seconds) / 2)]
    if count == 1:
        return [(lo + hi) / 2]
    return [lo + (hi - lo) * i / (count - 1) for i in range(count)]


# ---------------------------------------------------------------------------
# Sound: do two tracks carry the same soundtrack?
# ---------------------------------------------------------------------------
def _decode(path: Path, indices: Sequence[int], start: float, seconds: float, *, ffmpeg: str,
            run: Callable[..., Any]) -> Optional[np.ndarray]:
    """The tracks as mono 8 kHz float columns, one ffmpeg call for all of them."""
    chains = [f"[0:{idx}]aresample={RATE},aformat=sample_fmts=flt:channel_layouts=mono[a{k}]"
              for k, idx in enumerate(indices)]
    if len(indices) > 1:
        graph = ";".join(chains) + ";" + "".join(f"[a{k}]" for k in range(len(indices))) \
            + f"amerge=inputs={len(indices)}[out]"
    else:
        graph = chains[0][: -len("[a0]")] + "[out]"
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(path),
           "-filter_complex", graph, "-map", "[out]", "-f", "f32le", "-"]
    r = run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout or not isinstance(r.stdout, bytes):
        return None
    data = np.frombuffer(r.stdout, dtype="<f4")
    n = len(indices)
    usable = len(data) // n * n
    if usable < RATE * n:  # under a second
        return None
    return data[:usable].reshape(-1, n).astype(np.float64)


def _best_corr(a: np.ndarray, b: np.ndarray, max_lag: int) -> Optional[float]:
    """The strongest normalized correlation of a and b within +-max_lag samples (sign
    ignored: a polarity-flipped mix is still the same soundtrack). None if either is silent."""
    if np.sqrt(np.mean(a * a)) < SILENT_RMS or np.sqrt(np.mean(b * b)) < SILENT_RMS:
        return None
    a = a - a.mean()
    b = b - b.mean()
    norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if norm == 0.0:
        return None
    size = 1 << (len(a) + len(b) - 1).bit_length()
    xc = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    lags = np.concatenate([xc[: max_lag + 1], xc[size - max_lag:]]) if max_lag else xc[:1]
    return float(np.abs(lags).max() / norm)


def _similarity(path: Path, candidates: Sequence[AudioTrack], duration: float, ffmpeg: str,
                run: Callable[..., Any]) -> dict[tuple[int, int], float]:
    """Median correlation of each pair of tracks over the windows they both have sound in."""
    per_pair: dict[tuple[int, int], list[float]] = {}
    indices = [t.index for t in candidates]
    max_lag = int(SOUND_MAX_LAG_S * RATE)
    for start in _window_starts(duration, SOUND_WINDOWS, SOUND_WINDOW_S):
        x = _decode(path, indices, start, SOUND_WINDOW_S, ffmpeg=ffmpeg, run=run)
        if x is None:
            continue
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                c = _best_corr(x[:, i], x[:, j], max_lag)
                if c is not None:
                    per_pair.setdefault((indices[i], indices[j]), []).append(c)
    return {pair: float(median(v)) for pair, v in per_pair.items()}


def _groups(candidates: Sequence[AudioTrack], similarity: Mapping[tuple[int, int], float]) -> list[list[AudioTrack]]:
    """Tracks joined where they carry the same soundtrack; largest group first, then by order."""
    parent = {t.index: t.index for t in candidates}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), v in similarity.items():
        if v >= SAME_MIN:
            parent[find(a)] = find(b)
    groups: dict[int, list[AudioTrack]] = {}
    for t in candidates:
        groups.setdefault(find(t.index), []).append(t)
    return sorted(groups.values(), key=lambda g: (-len(g), min(t.order for t in g)))


# ---------------------------------------------------------------------------
# Words: whose speech is the episode's script?
# ---------------------------------------------------------------------------
def _caption_stream(media_info: Mapping[str, Any], langs: set[str]) -> Optional[int]:
    subs = [s for s in media_info.get("streams") or []
            if s.get("codec_type") == "subtitle" and s.get("codec_name") in _TEXT_SUBTITLES
            and not (s.get("disposition") or {}).get("forced") and _language(s) in langs]
    return int(subs[0]["index"]) if subs else None


def _caption_text(path: Path, stream: int, start: float, seconds: float, *, ffmpeg: str,
                  run: Callable[..., Any]) -> str:
    """The captions shown in the window, as plain text. The length goes on the output:
    on the input, ffmpeg doesn't limit a subtitles-only extract, and every cue to the
    end of the file comes back."""
    r = run([ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(path),
             "-map", f"0:{stream}", "-t", f"{seconds:.3f}", "-f", "srt", "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return ""
    lines = [ln.strip() for ln in _text(r.stdout).splitlines()]
    return " ".join(_TAG_RE.sub("", ln) for ln in lines if ln and not ln.isdigit() and not _SRT_TIME.search(ln))


def _pairs(text: str) -> set[tuple[str, str]]:
    words = _WORD_RE.findall(text.lower())
    return set(zip(words, words[1:]))


def _word_scores(indices: Sequence[int], start: float, transcribe: Transcriber,
                 references: References) -> dict[int, float]:
    """Each track's share of transcribed word pairs found in its best reference."""
    refs = references() if callable(references) else references
    ref_pairs = [p for p in (_pairs(r) for r in refs or []) if p]
    if not ref_pairs:
        return {}
    scores: dict[int, float] = {}
    for idx in indices:
        pairs = _pairs(transcribe(idx, start, WORDS_SECONDS) or "")
        if len(pairs) < WORDS_MIN_PAIRS:
            scores[idx] = 0.0
            continue
        scores[idx] = max(len(pairs & rp) / len(pairs) for rp in ref_pairs)
    return scores
