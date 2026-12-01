"""
EpiSort as a library: identify a folder's episodes without touching the files,
then rename them later, after someone has reviewed the matches.

    from episort import IdentifyConfig, identify, apply_renames

    config = IdentifyConfig.from_env()            # OPENSUBTITLES_*, TMDB_API_KEY, ...
    matches = identify("/rips/White Collar/Season 1", tmdb_id=..., season=1, config=config)
    for m in matches:
        print(m.path.name, m.key, m.method, f"{m.confidence:.0%}")
    apply_renames([m for m in matches if m.method == "direct"])

identify() runs the same pipeline as the CLI (reference subtitles from
OpenSubtitles, text from embedded subtitles, PGS OCR or Whisper, the season-wide
rip-order alignment, alternates, AI fallback and the fill pass) with three
differences: it never renames (status "matched" where the CLI says "renamed"),
it never prompts (the show comes from an id or the first search hit), and every
setting arrives through IdentifyConfig instead of tv.secrets and the command line.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator, Literal, Mapping, Optional, Sequence, Union

import requests

from episort import identifier as engine
from episort import title_cards as title_cards_mod
from episort.audio_tracks import AudioTracks, classify_audio_tracks
from episort.title_cards import Ocr, TitleCards, TitleHit

log = logging.getLogger("tv-identifier")

Method = Literal["direct", "filled", "ai_fallback", "title_card", "unmatched"]
Progress = Callable[[str, float], None]
EpisodeRange = Union[tuple[int, int], Mapping[Union[str, Path], tuple[int, int]]]

_MATCHED_STATUSES = {"renamed", "matched", "conflict"}


class IdentifyError(RuntimeError):
    """identify() couldn't run at all: no episodes for the show, an OpenSubtitles
    login failure, or no reference subtitles and no AI to fall back on."""


@dataclass
class IdentifyConfig:
    """Everything identify() needs from outside: credentials, services and folders.

    ai: "local" asks an Ollama/LM Studio server (local_ai_url, local_ai_model),
        "claude" the Anthropic API (anthropic_api_key), "none" skips the AI step.
    whisper: "remote" uses a speaches server (whisper_url), "openai" the local
        openai-whisper package, "mlx" mlx-whisper on the Apple Silicon GPU, and
        "none" skips files without usable subtitles. whisper_model defaults to
        the right model for the backend.
    """

    opensubtitles_api_key: str = ""
    opensubtitles_username: str = ""
    opensubtitles_password: str = ""
    tmdb_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    ai: Literal["local", "claude", "none"] = "local"
    local_ai_url: str = engine.OLLAMA_BASE_URL
    local_ai_model: str = engine.OLLAMA_DEFAULT_MODEL
    whisper: Literal["remote", "openai", "mlx", "none"] = "remote"
    whisper_url: str = engine.WHISPER_BASE_URL
    whisper_model: Optional[str] = None
    whisper_duration: int = 0          # minutes of audio to transcribe; 0 = all of it
    whisper_skip: int = 60             # seconds skipped at the start (cold open, titles)
    ocr: bool = True                   # OCR PGS subtitles (needs Pillow and tesseract)
    alt_candidates: int = 4            # alternate OpenSubtitles uploads tried when unsure
    cache_dir: Optional[Path] = None   # reference subtitles; transcripts go next to it
    log_dir: Optional[Path] = None     # per-file match logs (none when unset)
    temp_dir: Optional[Path] = None    # audio clips and extracted subtitles
    audio_tracks: bool = True          # check every file's audio tracks (evidence["audio"]), not just Whisper's

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, **overrides) -> "IdentifyConfig":
        """Credentials from the environment (the same names tv.secrets uses),
        then any field given as a keyword."""
        env = os.environ if env is None else env
        config = cls(
            opensubtitles_api_key=env.get("OPENSUBTITLES_API_KEY", ""),
            opensubtitles_username=env.get("OPENSUBTITLES_USERNAME", ""),
            opensubtitles_password=env.get("OPENSUBTITLES_PASSWORD", ""),
            tmdb_api_key=env.get("TMDB_API_KEY") or None,
            anthropic_api_key=env.get("ANTHROPIC_API_KEY") or None,
        )
        return replace(config, **overrides)

    def resolved_whisper_model(self) -> str:
        if self.whisper_model:
            return self.whisper_model
        if self.whisper == "remote":
            return engine.WHISPER_REMOTE_DEFAULT_MODEL
        return engine.WHISPER_LOCAL_DEFAULT_MODEL


@dataclass
class EpisodeMatch:
    """One file's identification. season/episode/title are set unless the method
    is "unmatched"; an unmatched file's best guess, if any, is in
    evidence["best_guess"].

    method: "direct" (confident text match), "ai_fallback" (the AI step picked
    it), "filled" (below threshold, mapped onto the best unclaimed episode:
    weaker evidence, review it), "title_card" (the episode's title read on
    screen: evidence["title_card"] says where and what), "unmatched" (nothing
    qualified, or no usable text: evidence["status"] says which).
    """

    path: Path
    season: Optional[int]
    episode: Optional[int]
    title: Optional[str]
    confidence: float
    method: Method
    evidence: dict = field(default_factory=dict)

    @property
    def key(self) -> Optional[str]:
        """'S01E05', or None when unmatched."""
        if self.season is None or self.episode is None:
            return None
        return f"S{self.season:02d}E{self.episode:02d}"

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "season": self.season,
            "episode": self.episode,
            "key": self.key,
            "title": self.title,
            "confidence": round(self.confidence, 4),
            "method": self.method,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "EpisodeMatch":
        return cls(
            path=Path(d["path"]), season=d.get("season"), episode=d.get("episode"),
            title=d.get("title"), confidence=float(d.get("confidence") or 0.0),
            method=d["method"], evidence=dict(d.get("evidence") or {}),
        )


@dataclass
class Show:
    """A show and its episodes (the engine's dicts: season, number, name,
    summary, runtime), from TVMaze with TMDB summaries, or TMDB alone."""

    name: str
    tvmaze_id: Optional[int] = None
    tmdb_id: Optional[int] = None
    episodes: list[dict] = field(default_factory=list)
    language: Optional[str] = None     # TMDB's original_language ("ja"), once add_original_titles looked


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def match_from_result(result: Mapping) -> EpisodeMatch:
    """An EpisodeMatch from one of the engine's per-file result dicts (what
    process_file / process_file_group return, CLI runs included)."""
    status = result.get("status", "skipped")
    episode = result.get("episode")
    if status in _MATCHED_STATUSES and episode and result.get("method") == "title_card":
        method: Method = "title_card"
    elif status in _MATCHED_STATUSES and episode:
        method = "ai_fallback" if result.get("ai_picked") else "direct"
    elif status == "filled" and episode:
        method = "filled"
    else:
        method = "unmatched"

    evidence: dict = {
        "status": status,
        "top_scores": [
            {"key": key, "title": title, "score": round(score, 4)}
            for key, title, score in result.get("top_scores") or []
        ],
    }
    for name in ("raw_jaccard", "fill_score"):
        if result.get(name) is not None:
            evidence[name] = round(result[name], 4)
    for name in ("transcript_source", "words", "video_seconds", "window", "forced",
                 "group_confirmed", "ai_response", "fill_note", "audio", "title_card"):
        if result.get(name) is not None:
            evidence[name] = result[name]

    path = Path(result.get("path") or result.get("file", ""))
    confidence = float(result.get("confidence") or 0.0)
    if method == "unmatched":
        if episode:
            evidence["best_guess"] = {"season": episode["season"], "episode": episode["number"],
                                      "title": episode.get("name") or None}
        return EpisodeMatch(path, None, None, None, confidence, method, evidence)
    return EpisodeMatch(path, episode["season"], episode["number"], episode.get("name") or None,
                        confidence, method, evidence)


def matches_from_results(results: Sequence[Mapping]) -> list[EpisodeMatch]:
    return [match_from_result(r) for r in results]


def matches_to_json(matches: Sequence[EpisodeMatch]) -> str:
    return json.dumps([m.to_dict() for m in matches], indent=2)


def write_json(matches: Sequence[EpisodeMatch], dest: Union[str, Path]) -> None:
    """Write matches as a JSON list to a file, or to stdout when dest is '-'."""
    text = matches_to_json(matches) + "\n"
    if str(dest) == "-":
        sys.stdout.write(text)
        sys.stdout.flush()
    else:
        Path(dest).write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Show lookup (no prompts)
# ---------------------------------------------------------------------------
def load_show(
    *,
    name: Optional[str] = None,
    tvmaze_id: Optional[int] = None,
    tmdb_id: Optional[int] = None,
    season: Optional[int] = None,
    tmdb_api_key: Optional[str] = None,
) -> Show:
    """The show's episodes (one season, or all with season=None).

    TVMaze is the primary source, as in the CLI: by tvmaze_id, or else the first
    search hit for name (unless only a tmdb_id was given). TMDB, with a key, adds
    longer summaries, and is the whole source when TVMaze has nothing (looked up
    by tmdb_id, or by name)."""
    show = Show(name=name or "", tvmaze_id=tvmaze_id, tmdb_id=tmdb_id)

    if tvmaze_id is None and name and tmdb_id is None:
        hits = engine.tvmaze_search_shows(name)
        if hits:
            show.tvmaze_id = hits[0]["id"]
            show.name = hits[0].get("name") or name
            log.info(f"TVMaze: first hit for {name!r} is {show.name!r} (ID {show.tvmaze_id})")
    elif tvmaze_id is not None:
        try:
            r = requests.get(f"{engine.TVMAZE_BASE}/shows/{tvmaze_id}", timeout=10)
            r.raise_for_status()
            show.name = r.json().get("name") or show.name
        except Exception as exc:
            log.error(f"TVMaze show {tvmaze_id} lookup failed: {exc}")
    if show.tvmaze_id is not None:
        show.episodes = engine.tvmaze_get_episodes(show.tvmaze_id, season)

    if tmdb_api_key:
        if show.tmdb_id is None and (show.name or name):
            found = engine.tmdb_search_show(show.name or name, tmdb_api_key)
            if found:
                show.tmdb_id = found["id"]
                if not show.name:
                    show.name = found["name"]
        elif show.tmdb_id is not None and not show.name:
            try:
                r = requests.get(f"{engine.TMDB_BASE}/tv/{show.tmdb_id}",
                                 params={"api_key": tmdb_api_key, "language": "en-US"}, timeout=10)
                r.raise_for_status()
                show.name = r.json().get("name") or ""
            except Exception as exc:
                log.error(f"TMDB show {show.tmdb_id} lookup failed: {exc}")
        if show.tmdb_id is not None:
            tmdb_eps = engine.tmdb_get_episodes(show.tmdb_id, season, tmdb_api_key)
            if show.episodes and tmdb_eps:
                show.episodes = engine.merge_episode_summaries(show.episodes, tmdb_eps)
            elif tmdb_eps:
                show.episodes = tmdb_eps
    return show


_PLACEHOLDER_TITLE = re.compile(r"^\s*(第\s*\d+\s*[話回]|제?\s*\d+\s*[화회]|episode\s*\d+|エピソード\s*\d+|에피소드\s*\d+)\s*$",
                                re.IGNORECASE)


def add_original_titles(show: Show, season: Optional[int], tmdb_api_key: Optional[str]) -> list[str]:
    """For a show TMDB says is Japanese or Korean (title_cards.LANGUAGES), each episode's title in that language,
    added as ep["titles"][lang] (a title card shows it, not the English name). Returns the languages added; none
    without a TMDB key and id, for an English show, or when TMDB has only placeholders ("第1話", "Episode 1")."""
    if not tmdb_api_key or show.tmdb_id is None or not show.episodes:
        return []
    try:
        if show.language is None:
            r = requests.get(f"{engine.TMDB_BASE}/tv/{show.tmdb_id}", params={"api_key": tmdb_api_key}, timeout=10)
            r.raise_for_status()
            show.language = r.json().get("original_language") or ""
        tag = title_cards_mod.LANGUAGES.get(show.language or "")
        if not tag:
            return []
        seasons = sorted({ep["season"] for ep in show.episodes if season is None or ep["season"] == season})
        names: dict[tuple[int, int], str] = {}
        for s in seasons:
            r = requests.get(f"{engine.TMDB_BASE}/tv/{show.tmdb_id}/season/{s}",
                             params={"api_key": tmdb_api_key, "language": tag}, timeout=10)
            if r.status_code == 404:
                continue
            r.raise_for_status()
            for ep in r.json().get("episodes", []):
                name = (ep.get("name") or "").strip()
                if name and not _PLACEHOLDER_TITLE.match(name):
                    names[(ep["season_number"], ep["episode_number"])] = name
    except Exception as exc:
        log.error(f"TMDB {show.language or 'original'} titles of show {show.tmdb_id} failed: {exc}")
        return []
    added = 0
    for ep in show.episodes:
        name = names.get((ep["season"], ep["number"]))
        if name and name != ep.get("name"):
            ep.setdefault("titles", {})[show.language] = name
            added += 1
    return [show.language] if added else []


# ---------------------------------------------------------------------------
# identify()
# ---------------------------------------------------------------------------
def _engine_args(folder: Path, config: IdentifyConfig, threshold: float, fill_unmatched: bool,
                 fill_min_score: float, disc_window: int, progress: Optional[Progress]):
    """The argparse namespace process_file_group reads, from the CLI's own
    defaults, so a setting added to the CLI is never missing here."""
    args = engine.parse_args([str(folder)])
    args.threshold = threshold
    args.no_fill_unmatched = not fill_unmatched
    args.fill_min_score = fill_min_score
    args.disc_window = disc_window
    args.dry_run = True                       # belt and braces: identify_only never renames
    args.no_whisper = config.whisper == "none"
    args.local_whisper = {"openai": True, "mlx": "mlx"}.get(config.whisper, False)
    args.whisper_url = config.whisper_url
    args.whisper_model = config.resolved_whisper_model()
    args.whisper_duration = config.whisper_duration
    args.whisper_skip = config.whisper_skip
    args.full_scan = config.whisper_duration == 0
    args.no_ocr = not config.ocr
    args.alt_candidates = config.alt_candidates
    args.local_ai_url = config.local_ai_url
    args.identify_only = True
    args.progress = progress
    return args


@contextmanager
def _tempdir(path: Optional[Path]) -> Iterator[None]:
    """Point tempfile at path for the run (the engine's audio clips and
    subtitle extracts go there), and put the old setting back afterwards."""
    if path is None:
        yield
        return
    saved = tempfile.tempdir
    Path(path).mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(path)
    try:
        yield
    finally:
        tempfile.tempdir = saved


def _windows(files: Sequence[Path], folder: Path, season_eps: list[dict], season: Optional[int],
             episode_range: Optional[EpisodeRange], disc_totals: dict[int, int],
             disc_window: int) -> list[tuple[int, int]]:
    """Each file's (min, max) episode window: from episode_range when given (one
    range for every file, or per file, e.g. from a disc's title map), otherwise
    from its disc number the way the CLI estimates it."""
    numbers = [ep["number"] for ep in season_eps]
    lo_all, hi_all = min(numbers), max(numbers)
    out = []
    for f in files:
        given = None
        if isinstance(episode_range, tuple):
            given = episode_range
        elif episode_range is not None:
            given = episode_range.get(f) or episode_range.get(str(f)) or episode_range.get(f.name)
        if given is not None:
            lo, hi = max(given[0], lo_all), min(given[1], hi_all)
            if lo <= hi:
                out.append((lo, hi))
                continue
        disc = engine.infer_disc_number(f, folder)
        if disc is not None and engine.infer_part_number(f, folder) is not None:
            narrowed = season_eps
        else:
            narrowed = engine.narrow_by_disc(season_eps, disc, disc_totals.get(season, 0), disc_window)
        out.append((narrowed[0]["number"], narrowed[-1]["number"]))
    return out


def identify(
    folder: Union[str, Path],
    *,
    show: Optional[Show] = None,
    show_name: Optional[str] = None,
    tvmaze_id: Optional[int] = None,
    tmdb_id: Optional[int] = None,
    season: Optional[int] = None,
    files: Optional[Sequence[Union[str, Path]]] = None,
    threshold: float = 0.75,
    fill_unmatched: bool = True,
    fill_min_score: float = engine.FILL_MIN_SCORE,
    episode_range: Optional[EpisodeRange] = None,
    disc_window: int = 3,
    exclude_named: bool = True,
    config: Optional[IdentifyConfig] = None,
    progress: Optional[Progress] = None,
    title_cards: Optional[Union[TitleCards, Mapping]] = None,
    ocr: Optional[Ocr] = None,
) -> list[EpisodeMatch]:
    """Identify the episodes in folder (a season folder, or a show folder with
    season subfolders) and return one EpisodeMatch per file. Never renames.

    title_cards is a show's check_title_cards() verdict. When it found titles,
    each file's title is read first (with ocr; tesseract by default), and a sure
    one decides the file (method "title_card"). Only the other files go through
    dialogue, against the episodes no title took, so a season whose titles all
    read never logs in to OpenSubtitles.

    The show is `show` when given, else looked up by tvmaze_id / tmdb_id, else
    by show_name or the folder's name (first search hit). season defaults to
    what the folder name says (Season 1, S01). files limits the run to those
    files, in that order (the rip order the alignment relies on); by default
    every video under folder is used, sorted as the CLI sorts them. With
    exclude_named, episodes that other files in folder are already named after
    (S01E03.mkv) aren't offered to these files.

    episode_range (e.g. (5, 8) for disc 2; one range for every file, or a
    mapping per file path) bounds the rip-order alignment and the fill pass, as
    the CLI's disc estimate does. A decisive text match outside it still wins:
    evidence["window"] shows the range used, so a caller can flag that
    disagreement instead of trusting either side blindly.

    progress(message, fraction) is called as files are read.
    """
    folder = Path(folder).resolve()
    config = config or IdentifyConfig.from_env()
    inferred_name, inferred_season = engine.infer_show_season(folder, show_name, season)
    season = inferred_season if season is None else season

    if show is None:
        show = load_show(name=show_name or inferred_name, tvmaze_id=tvmaze_id, tmdb_id=tmdb_id,
                         season=season, tmdb_api_key=config.tmdb_api_key)
    episodes = [ep for ep in show.episodes if season is None or ep["season"] == season]
    if not episodes:
        raise IdentifyError(f"no episodes found for {show.name or show_name or inferred_name!r}"
                            + (f" season {season}" if season is not None else ""))

    cards = TitleCards.from_dict(title_cards) if isinstance(title_cards, Mapping) else title_cards
    by_title = cards is not None and cards.found
    if by_title and cards.languages and not title_cards_mod.title_languages(episodes):
        add_original_titles(show, season, config.tmdb_api_key)  # the check read them: look for them again
    subs = _Subtitles(config, show.name)
    if not by_title:
        subs.login()  # the credentials are checked before anything is read, as always

    ai_api_key = config.anthropic_api_key if config.ai == "claude" else None
    local_ai_model = config.local_ai_model if config.ai == "local" else None
    if config.ai == "claude" and not ai_api_key:
        raise IdentifyError("ai='claude' needs anthropic_api_key")

    cache_dir = Path(config.cache_dir) if config.cache_dir else folder / ".subtitle_cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / "subtitle_cache" / folder.name
        cache_dir.mkdir(parents=True, exist_ok=True)
    subs.cache_dir = cache_dir
    if config.log_dir:
        Path(config.log_dir).mkdir(parents=True, exist_ok=True)

    if files is None:
        paths = engine.find_video_files(folder, force=True)
    else:
        paths = [Path(f).resolve() for f in files]
    if not paths:
        return []

    args = _engine_args(folder, config, threshold, fill_unmatched, fill_min_score, disc_window, progress)
    claimed = engine.find_confidently_matched_episodes(folder, exclude=set(paths)) if exclude_named else {}
    disc_totals = engine.build_disc_totals(paths, folder, season)

    groups: dict[Optional[int], list[Path]] = {}
    for p in paths:
        groups.setdefault(engine.infer_file_season(p, folder, season), []).append(p)

    def candidates(file_season: Optional[int], taken_too: set = frozenset()) -> list[dict]:
        taken = claimed.get(file_season, set()) if file_season is not None else set()
        return sorted((ep for ep in episodes if (file_season is None or ep["season"] == file_season)
                       and ep["number"] not in taken and (ep["season"], ep["number"]) not in taken_too),
                      key=lambda ep: ep["number"])

    # 1. The title on screen, for a show whose titles were found readable (title_cards.check)
    titled: dict[Path, dict] = {}      # file -> its result
    unsure: dict[Path, dict] = {}      # file -> the title read that didn't decide, as evidence
    if by_title:
        with _tempdir(config.temp_dir):
            for file_season, group in groups.items():
                hits = title_cards_mod.identify_files(group, candidates(file_season), cards, ocr=ocr,
                                                      progress=progress)
                for p, hit in hits.items():
                    if hit.sure:
                        titled[p] = _title_result(p, hit, episodes)
                    else:
                        unsure[p] = hit.to_dict()
    by_title_keys = {(r["episode"]["season"], r["episode"]["number"]) for r in titled.values()}

    # 2. Dialogue, for every other file: references only for the episodes no title took
    results: list[dict] = []
    rest = {k: [p for p in g if p not in titled] for k, g in groups.items()}
    rest = {k: g for k, g in rest.items() if g}
    references: dict[str, Path] = {}
    matched_this_run: set[str] = set()
    ollama = engine.ollama_start(config.local_ai_url) if (local_ai_model and rest) else None
    try:
        if rest:
            subs.login()
            wanted = [ep for ep in episodes if (ep["season"], ep["number"]) not in by_title_keys]
            references = engine.prefetch_reference_subtitles(
                config.opensubtitles_api_key, subs.token, show.name, wanted, cache_dir)
            if not references and not (ai_api_key or local_ai_model):
                raise IdentifyError("no reference subtitles on OpenSubtitles for this season, and no AI "
                                    "fallback to identify by")
        with _tempdir(config.temp_dir):
            for file_season, group in rest.items():
                season_eps = candidates(file_season, by_title_keys)
                if not season_eps:
                    results.extend({"file": p.name, "path": str(p), "status": "skipped",
                                    "matched": None, "confidence": 0.0} for p in group)
                    continue
                results.extend(engine.process_file_group(
                    files=group,
                    candidate_episodes=season_eps,
                    reference_subtitles=references,
                    show_name=show.name,
                    args=args,
                    ai_api_key=ai_api_key,
                    local_ai_model=local_ai_model,
                    os_api_key=config.opensubtitles_api_key,
                    os_token=subs.token,
                    cache_dir=cache_dir,
                    matched_this_run=matched_this_run,
                    pending_renames=[],
                    processing_paths=set(group),
                    log_dir=Path(config.log_dir) if config.log_dir else None,
                    per_file_windows=_windows(group, folder, season_eps, file_season, episode_range,
                                              disc_totals, disc_window),
                    file_discs=[engine.infer_disc_number(p, folder) for p in group],
                ))
            for r in results:
                if r.get("path") and Path(r["path"]) in unsure:
                    r["title_card"] = unsure[Path(r["path"])]
            if titled:  # in the order the files were given
                order = {p: i for i, p in enumerate(paths)}
                results = sorted(results + list(titled.values()),
                                 key=lambda r: order.get(Path(r.get("path") or ""), len(order)))
            if config.audio_tracks:  # the files whose text came from subtitles weren't checked yet
                texts = _reference_texts(references)
                for i, r in enumerate(results):
                    if not r.get("audio") and r.get("path"):
                        if progress is not None:
                            progress(f"audio tracks of {Path(r['path']).name}", i / max(len(results), 1))
                        refs = subs.episode_texts(r["episode"]) if r.get("method") == "title_card" else texts
                        found = _audio_or_none(Path(r["path"]), config, refs)
                        if found is not None:
                            r["audio"] = found.to_dict()
    finally:
        engine.ollama_stop(ollama)
    return matches_from_results(results)


class _Subtitles:
    """OpenSubtitles for one identify() run: logged in only when something needs it."""

    def __init__(self, config: IdentifyConfig, show_name: str) -> None:
        self.config = config
        self.show_name = show_name
        self.token: Optional[str] = None
        self.cache_dir: Optional[Path] = None

    def login(self) -> str:
        if self.token:
            return self.token
        c = self.config
        if not (c.opensubtitles_api_key and c.opensubtitles_username and c.opensubtitles_password):
            raise IdentifyError("OpenSubtitles credentials are missing (OPENSUBTITLES_API_KEY, "
                                "OPENSUBTITLES_USERNAME, OPENSUBTITLES_PASSWORD)")
        self.token = engine.os_login(c.opensubtitles_api_key, c.opensubtitles_username, c.opensubtitles_password)
        if not self.token:
            raise IdentifyError("OpenSubtitles login failed")
        return self.token

    def episode_texts(self, episode: Mapping) -> Callable[[], list[str]]:
        """One episode's reference subtitle as text, fetched (one download) only if a tie asks for it."""
        cache: list[str] = []

        def load() -> list[str]:
            if not cache and self.cache_dir is not None:
                try:
                    srt, _ = engine.get_reference_subtitle(
                        self.config.opensubtitles_api_key, self.login(), self.show_name,
                        int(episode["season"]), int(episode["number"]), self.cache_dir)
                except Exception as exc:  # a tie stays unsure; the identification stands
                    log.warning(f"  No reference subtitle for the audio check: {exc}")
                    srt = None
                if srt is not None:
                    cache.append(engine.srt_to_text(Path(srt)))
            return cache
        return load


def _title_result(path: Path, hit: TitleHit, episodes: Sequence[Mapping]) -> dict:
    """An engine-style result dict for a file its title card identified."""
    ep = next(e for e in episodes if (e["season"], e["number"]) == (hit.season, hit.episode))
    return {"file": path.name, "path": str(path), "status": "matched", "method": "title_card", "episode": ep,
            "confidence": hit.score, "title_card": hit.to_dict(),
            "top_scores": [(hit.key, hit.title, hit.score)] + ([(
                f"S{hit.runner_up['season']:02d}E{hit.runner_up['episode']:02d}", hit.runner_up.get("title") or "",
                hit.runner_up["score"])] if hit.runner_up else [])}


# ---------------------------------------------------------------------------
# Title cards
# ---------------------------------------------------------------------------
def check_title_cards(
    files: Sequence[Union[str, Path]],
    *,
    show: Optional[Show] = None,
    show_name: Optional[str] = None,
    tvmaze_id: Optional[int] = None,
    tmdb_id: Optional[int] = None,
    season: Optional[int] = None,
    config: Optional[IdentifyConfig] = None,
    ocr: Optional[Ocr] = None,
    frames_dir: Optional[Union[str, Path]] = None,
    samples: int = title_cards_mod.SAMPLE_FILES,
    progress: Optional[Progress] = None,
) -> TitleCards:
    """Whether a show's files show the episode's title on screen (episort.title_cards.check), read from a few
    of files (spread over the list) against the show's episode titles (season's, or all with season=None).
    A Japanese or Korean show's titles in that language are looked for too (add_original_titles; needs the TMDB
    key). Pass the verdict to identify(title_cards=...). With frames_dir, the frame each title was read on is
    saved there for someone to look at. Costs no OpenSubtitles downloads."""
    config = config or IdentifyConfig.from_env()
    if show is None:
        show = load_show(name=show_name, tvmaze_id=tvmaze_id, tmdb_id=tmdb_id, season=season,
                         tmdb_api_key=config.tmdb_api_key)
    if not title_cards_mod.title_languages(show.episodes):
        add_original_titles(show, season, config.tmdb_api_key)
    episodes = [ep for ep in show.episodes if season is None or ep["season"] == season]
    if not episodes:
        raise IdentifyError(f"no episodes found for {show.name or show_name!r}"
                            + (f" season {season}" if season is not None else ""))
    with _tempdir(config.temp_dir):
        return title_cards_mod.check([Path(f) for f in files], episodes, ocr=ocr,
                                     frames_dir=Path(frames_dir) if frames_dir else None, samples=samples,
                                     progress=progress)


# ---------------------------------------------------------------------------
# Audio tracks
# ---------------------------------------------------------------------------
def audio_tracks(
    path: Union[str, Path],
    *,
    config: Optional[IdentifyConfig] = None,
    references: Optional[Sequence[str]] = None,
    media_info: Optional[Mapping] = None,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> AudioTracks:
    """Which of path's audio tracks is the soundtrack and which are commentaries
    (episort.audio_tracks). A tie between two tracks that differ is settled by
    transcribing a minute of each with config's Whisper settings (none when
    config.whisper is "none" or there's no config), against the file's captions or
    else references (reference subtitle texts). Commands run through the engine's
    subprocess module, so a caller that swaps it records them too."""
    transcribe = None
    if config is not None and config.whisper != "none":
        local = {"openai": True, "mlx": "mlx"}.get(config.whisper, False)
        transcribe = engine.audio_transcriber(Path(path), config.resolved_whisper_model(), config.whisper_url,
                                              local)
    return classify_audio_tracks(path, media_info=media_info, ffmpeg=ffmpeg, ffprobe=ffprobe,
                                 run=engine.subprocess.run, transcribe=transcribe, references=references)


def _reference_texts(references: Mapping[str, Path]):
    """The reference subtitles as text, read once and only if a tie needs them."""
    cache: list[str] = []

    def load() -> list[str]:
        if not cache:
            cache.extend(engine.srt_to_text(Path(p)) for p in references.values() if Path(p).exists())
        return cache
    return load


def _audio_or_none(path: Path, config: IdentifyConfig, references) -> Optional[AudioTracks]:
    try:
        found = audio_tracks(path, config=config, references=references)
    except Exception as exc:  # the audio check never stops an identification
        log.warning(f"  Audio tracks of {path.name}: the check failed ({exc})")
        return None
    if len(found.tracks) > 1:
        log.info(f"  Audio of {path.name}: {found.summary()}")
    return found


# ---------------------------------------------------------------------------
# Renaming, after review
# ---------------------------------------------------------------------------
DEFAULT_TEMPLATE = "S{season:02d}E{episode:02d}"


def target_name(match: EpisodeMatch, template: str = DEFAULT_TEMPLATE, show: str = "") -> str:
    """The new file name for a match: template (fields: season, episode, title,
    show, stem) plus the file's own extension. Characters that aren't allowed in
    file names are dropped from the text fields."""
    if match.key is None:
        raise ValueError(f"{match.path.name} is unmatched; it has no episode to name it after")
    name = template.format(
        season=match.season, episode=match.episode,
        title=engine.sanitize_name(match.title or ""), show=engine.sanitize_name(show),
        stem=match.path.stem,
    )
    return engine.sanitize_name(name) + match.path.suffix


def apply_renames(
    matches: Sequence[EpisodeMatch],
    template: str = DEFAULT_TEMPLATE,
    *,
    show: str = "",
    dry_run: bool = False,
) -> list[tuple[Path, Path]]:
    """Rename each matched file in place (same folder) after the template, and
    return the (old, new) paths that changed. Unmatched files are left alone.
    Files that swap names with each other are handled; a target that exists and
    isn't one of these files is skipped with a warning."""
    todo = [m for m in matches if m.key is not None and m.method != "unmatched"]
    processing = {m.path for m in todo}
    pending: list[tuple[Path, Path]] = []
    done: list[tuple[Path, Path]] = []
    for m in todo:
        target = m.path.with_name(target_name(m, template, show))
        if target == m.path:
            continue
        before = len(pending)
        if engine.do_rename(m.path, target, dry_run, pending, processing):
            if len(pending) == before:
                done.append((m.path, target))
    for parked, final in pending:
        original = next(m.path for m in todo if m.path.with_name(target_name(m, template, show)) == final)
        if engine.do_rename(parked, final, dry_run):
            done.append((original, final))
    return done
