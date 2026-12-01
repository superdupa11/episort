"""
Episodes identified by the title shown on screen (a title card), without any subtitles.

Cartoons and anime often show the episode's title: Avatar's "CHAPTER ONE: THE BOY IN
THE ICEBERG" after the opening, Trollhunters' in the end credits. Reading it costs
no OpenSubtitles downloads. Frames are read at one a second from the opening minutes
and the closing minutes, put through an OCR, and the lines (alone, and two or three
that sit together) are matched against the show's episode titles.

check() decides, once per show, whether its titles can be read this way, from a few
files:

- A file's title is *sure* when it matches one episode at MIN_SCORE or better and
  leads every other episode by MIN_MARGIN.
- Text in the same window of more than one file (the show's name, the opening's
  credits) is *recurring*: never a title. Code Geass's "Knightmare Design" credit
  contains episode 17's title, in every episode.
- The show has title cards when at least two files (one, if only one was read) are
  sure in the same window, each with a different episode. That window (the opening
  or the end) is where its files are read from then on.
- When a file's closing minutes show the title one past its opening's, they're a
  preview of the next episode (Ouran's "next time"): only the opening counts.

Numbers in a title must be on screen too: "Becoming: Part 1" isn't "Part 2" however
alike the rest is. Number words and Roman numerals after Part/Chapter count as
digits ("Part I" is "Part 1").

Japanese and Korean shows (TMDB's original language, LANGUAGES) are matched against
their original titles too (an episode's "titles", {"ja": "新生"}), and the OCR is asked
to read that language (TitleCards.languages). Their text is compared without spaces
(TMDB writes "覚醒　の　白き　騎士", an OCR "魔神 が 生まれた 日"), episode counters
(第1話, 제1화) and brackets are dropped, and an OCR's pieces on one row are joined
left to right whatever its confidence (Apple Vision rates Death Note's 新生 0.3). A
title of fewer than SHORT_CJK characters must be read on two frames, each showing at most
two lines (a card shows it alone: Code Geass's "ゼロ" is also on an org chart).

Measured on the pro (Apple Vision, 1 fps, 6 minutes + 2): Avatar, Ouran High School
Host Club, The Ancient Magus' Bride and Trollhunters read their titles; Kim Possible
shows none. Death Note's and Code Geass's are in Japanese (新生 at 3:40; 魔神が生まれた日
under "STAGE 1"). About 30-40 s a file.

Every command goes through this module's `subprocess` (ffprobe, ffmpeg, tesseract),
so a caller can record them.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from rapidfuzz import fuzz

Window = Literal["head", "tail"]
Progress = Callable[[str, float], None]

VERSION = 2              # 2: Japanese and Korean titles (languages, CJK text)

HEAD_S = 360.0          # the opening read: cold opens run to ~2 min, titles came at 0:49-3:53
TAIL_S = 180.0          # and the closing minutes (end credits, next-episode previews)
FPS = 1.0               # title cards stay up 2-5 s
WIDTH = 960             # frames are read at the picture's display shape, at most this wide
MIN_SCORE = 0.9         # a title read this well
MIN_MARGIN = 0.15       # and this far ahead of any other episode's title
SUBSTRING_MIN_CHARS = 6 # a title inside a longer line ("CHAPTER ONE: THE BOY IN THE ICEBERG") counts whole
SAMPLE_FILES = 3
SHORT_CJK = 4           # a Japanese or Korean title shorter than this (新生) must be read on SHORT_FRAMES frames,
SHORT_FRAMES = 2        # each with at most SHORT_LINES lines: a card shows it alone (Code Geass's ゼロ, "Zero",
SHORT_LINES = 2         # is also a name on an org chart in episode 18)

# Languages whose titles are read too: TMDB's original_language -> its language tag for episode names. The OCR is
# asked for them by these codes (tesseract's are in _TESSERACT).
LANGUAGES = {"ja": "ja-JP", "ko": "ko-KR"}
LANGUAGE_NAMES = {"en": "English", "ja": "Japanese", "ko": "Korean"}

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10,
          "xi": 11, "xii": 12}
_ROMAN_ALWAYS = {"ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii"}   # never English words
_COUNTED = {"part", "pt", "chapter", "book", "episode", "volume", "vol", "stage", "act", "phase", "no"}

# Japanese kana and kanji, Korean hangul (and the iteration marks 々〆〇). The katakana middle dot ・ is punctuation.
_CJK = "\u1100-\u11ff\u3005-\u3007\u3040-\u30fa\u30fc-\u30ff\u3130-\u318f\u3400-\u4dbf\u4e00-\u9fff" \
       "\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f"
_CJK_RE = re.compile(f"[{_CJK}]")
# Episode counters around a title: 第1話, 第十二話, 第3回, 제1화, 1화, 제 3 회
# Small kana read as full size (Code Geass's シャーリー came back シヤ一リ), and the long-vowel mark as the kanji one
_KANA_FOLD = str.maketrans("ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ一", "あいうえおつやゆよわかけアイウエオツヤユヨワカケー")
_COUNTER_RE = re.compile(r"第\s*[0-9一二三四五六七八九十百〇零]+\s*[話回章幕夜]|제?\s*[0-9]+\s*[화회]")


@dataclass
class OcrLine:
    """One line of text an OCR found. box = (x, y, w, h) as fractions of the frame,
    origin at the top left; lines are read top to bottom."""

    text: str
    confidence: float = 1.0
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


Ocr = Callable[..., Sequence[OcrLine]]
"""ocr(image) reads English; for a show with titles in another language the frame is also read with
ocr(image, languages=["ja"]) (codes as in LANGUAGES), and only that read's Japanese or Korean lines are used."""


@dataclass
class Read:
    """The lines read on one frame (and the frame, when read_file was asked to keep it)."""

    window: Window
    t: float
    lines: list[str]
    image: Optional[str] = None


@dataclass
class TitleHit:
    """A file's best title in one window. `sure` says whether it identifies the file."""

    window: Window
    season: int
    episode: int
    title: str
    score: float
    t: float                       # seconds into the file
    text: str                      # what was read
    frames: int                    # frames it was read on at MIN_SCORE or better
    runner_up: Optional[dict] = None   # {season, episode, title, score}
    sure: bool = False
    image: Optional[str] = None    # the frame, when the caller asked for pictures
    language: Optional[str] = None  # the language of the title matched ("ja"), when it isn't the episode's name
    matched: Optional[str] = None   # that title ("新生")

    @property
    def key(self) -> str:
        return f"S{self.season:02d}E{self.episode:02d}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["key"] = self.key
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "TitleHit":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class TitleCards:
    """check()'s verdict for a show. `where` is the window its titles are read from;
    `preview` is the other window when it shows the next episode's title."""

    found: bool
    where: Optional[Window] = None
    preview: Optional[Window] = None
    samples: list[dict] = field(default_factory=list)   # {"path", "head": hit|None, "tail": hit|None}
    recurring: dict[str, list[str]] = field(default_factory=dict)  # window -> normalized lines
    note: str = ""
    version: int = VERSION
    languages: list[str] = field(default_factory=list)   # the OCR read these too ("ja"), as the titles have them

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping) -> "TitleCards":
        return cls(found=bool(d.get("found")), where=d.get("where"), preview=d.get("preview"),
                   samples=list(d.get("samples") or []),
                   recurring={k: list(v) for k, v in (d.get("recurring") or {}).items()},
                   note=d.get("note", ""), version=int(d.get("version", VERSION)),
                   languages=list(d.get("languages") or []))


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def cjk_chars(text: str) -> int:
    return len(_CJK_RE.findall(text or ""))


def normalize(text: str) -> str:
    """Lower case, accents and punctuation gone, & as "and", numbers as digits. Japanese and Korean text keeps its
    characters, without the spaces between them, and loses its episode counters (第1話) and brackets."""
    if has_cjk(text):
        return _normalize_cjk(text)
    return _normalize_latin(text)


def _normalize_cjk(text: str) -> str:
    t = _COUNTER_RE.sub("\n", unicodedata.normalize("NFKC", text).lower()).translate(_KANA_FOLD)
    segments = []
    for segment in re.split(rf"[^\w\s{_CJK}]|_|\n", t.replace("&", " and ").replace("'", "").replace("’", "")):
        out: list[str] = []
        for i, part in enumerate(re.split(f"([{_CJK}]+)", segment)):
            if i % 2:
                if out and out[-1][0] == "cjk":   # only spaces since the last run: the same words
                    out[-1] = ("cjk", out[-1][1] + part)
                else:
                    out.append(("cjk", part))
            elif part.strip():
                latin = _normalize_latin(part)
                if latin:
                    out.append(("latin", latin))
        if out:
            segments.append(" ".join(x for _, x in out))
    return " ".join(segments)


def _normalize_latin(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = t.replace("&", " and ").replace("'", "").replace("’", "")
    words = re.sub(r"[^a-z0-9]+", " ", t).split()
    out: list[str] = []
    for i, w in enumerate(words):
        before = words[i - 1] if i else ""
        if w in _NUMBER_WORDS:
            w = str(_NUMBER_WORDS[w])
        elif w in _ROMAN and (w in _ROMAN_ALWAYS or before in _COUNTED):
            w = str(_ROMAN[w])
        out.append(w)
    return " ".join(out)


def _numbers(norm: str) -> Counter:
    return Counter(w for w in norm.split() if w.isdigit())


def title_score(title: str, text: str) -> float:
    """How well `text` (normalized) reads as `title` (normalized), 0..1."""
    if not title or not text:
        return 0.0
    if _numbers(title) - _numbers(text):  # a number of the title isn't on screen
        return min(0.5, fuzz.ratio(title, text) / 100)
    if has_cjk(title):
        if f" {title} " in f" {text} ":
            return 1.0
        score = fuzz.ratio(title, text) / 100
        if cjk_chars(title) >= SHORT_CJK and len(text) > len(title):
            score = max(score, fuzz.partial_ratio(title, text) / 100 - 0.03)
        return score
    if " " in title and len(title) >= SUBSTRING_MIN_CHARS and f" {title} " in f" {text} ":
        return 1.0
    score = fuzz.ratio(title, text) / 100
    if " " in title and len(title) >= 8 and len(text) > len(title):
        # the title inside a longer line, with a misread letter or two
        score = max(score, fuzz.partial_ratio(title, text) / 100 - 0.03)
    return score


def _candidates(lines: Sequence[str]) -> list[str]:
    """Each line, and each two and three neighbouring lines (titles wrap)."""
    out = list(lines)
    out += [f"{a} {b}" for a, b in zip(lines, lines[1:])]
    out += [f"{a} {b} {c}" for a, b, c in zip(lines, lines[1:], lines[2:])]
    return [c for c in out if c]


# ---------------------------------------------------------------------------
# Frames and OCR
# ---------------------------------------------------------------------------
def _probe(path: Path) -> tuple[int, int, Fraction, float]:
    done = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,sample_aspect_ratio:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path.name}: {(done.stderr or '').strip()[-300:]}")
    d = json.loads(done.stdout or "{}")
    st = (d.get("streams") or [{}])[0]
    sar = Fraction(1)
    raw = st.get("sample_aspect_ratio") or "1:1"
    if re.fullmatch(r"\d+:\d+", raw) and not raw.startswith("0:"):
        sar = Fraction(*map(int, raw.split(":")))
    return int(st.get("width") or 0), int(st.get("height") or 0), sar, float((d.get("format") or {}).get("duration") or 0)


def frame_size(width: int, height: int, sar: Fraction, max_width: int = WIDTH) -> tuple[int, int]:
    """The picture's display shape (square pixels: OCR reads squeezed text worse), at most max_width wide."""
    dw = width * sar
    scale = min(Fraction(1), Fraction(max_width) / dw) if dw else Fraction(1)
    w = int(dw * scale) // 2 * 2
    h = int(height * scale) // 2 * 2
    return max(w, 2), max(h, 2)


def _extract(path: Path, start: float, length: float, size: tuple[int, int], fps: float, dest: Path) -> list[Path]:
    """One ffmpeg call: a JPEG per sampled frame, in order."""
    w, h = size
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{start:.3f}", "-i", str(path), "-t", f"{length:.3f}",
         "-map", "0:v:0", "-an", "-sn", "-vf", f"fps={fps},scale={w}:{h},setsar=1", "-q:v", "3",
         str(dest / "f%05d.jpg")],
        capture_output=True, text=True, timeout=max(120, length * 2))
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg couldn't read {path.name}: {(done.stderr or '').strip()[-300:]}")
    return sorted(dest.glob("f*.jpg"))


def save_frame(path: Path, t: float, dest: Path, max_width: int = WIDTH) -> Optional[Path]:
    """The frame at t seconds, as a JPEG (the picture a reviewer sees)."""
    w0, h0, sar, _ = _probe(path)
    w, h = frame_size(w0, h0, sar, max_width)
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{max(t, 0):.3f}", "-i", str(path), "-frames:v", "1",
         "-vf", f"scale={w}:{h},setsar=1", "-q:v", "2", str(dest)],
        capture_output=True, text=True, timeout=120)
    return dest if done.returncode == 0 and dest.is_file() else None


_TESSERACT = {"en": "eng", "ja": "jpn", "ko": "kor"}
_tesseract_langs: Optional[set[str]] = None


def tesseract_languages() -> set[str]:
    """The languages tesseract has data for (jpn and kor are extra: brew install tesseract-lang)."""
    global _tesseract_langs
    if _tesseract_langs is None:
        done = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=30)
        _tesseract_langs = {x.strip() for x in (done.stdout or "").splitlines()[1:] if x.strip()}
    return _tesseract_langs


def tesseract_ocr(image: Path, languages: Optional[Sequence[str]] = None) -> list[OcrLine]:
    """The default OCR: tesseract (brew install tesseract), sparse text, a line per text line. Of `languages`, the
    ones it has data for."""
    cmd = ["tesseract", str(image), "stdout", "--psm", "11"]
    if languages:
        have = tesseract_languages()
        codes = [_TESSERACT[x] for x in languages if x in _TESSERACT and _TESSERACT[x] in have]
        if codes and codes != ["eng"]:
            cmd += ["-l", "+".join(codes)]
    done = subprocess.run(cmd + ["tsv"], capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise RuntimeError(f"tesseract failed: {(done.stderr or '').strip()[-300:]}")
    rows = [r.split("\t") for r in (done.stdout or "").splitlines()[1:]]
    page_w = page_h = 1.0
    lines: dict[tuple[str, str, str], list[tuple[int, int, int, int, float, str]]] = {}
    for r in rows:
        if len(r) < 12:
            continue
        if r[0] == "1":
            page_w, page_h = float(r[8]) or 1.0, float(r[9]) or 1.0
        if r[0] != "5" or not r[11].strip():
            continue
        try:
            conf = float(r[10])
        except ValueError:
            continue
        if conf < 0:
            continue
        lines.setdefault((r[2], r[3], r[4]), []).append(
            (int(r[6]), int(r[7]), int(r[8]), int(r[9]), conf, r[11].strip()))
    out = []
    for words in lines.values():
        x0 = min(w[0] for w in words)
        y0 = min(w[1] for w in words)
        x1 = max(w[0] + w[2] for w in words)
        y1 = max(w[1] + w[3] for w in words)
        conf = sum(w[4] for w in words) / len(words) / 100
        out.append(OcrLine(" ".join(w[5] for w in words), conf,
                           (x0 / page_w, y0 / page_h, (x1 - x0) / page_w, (y1 - y0) / page_h)))
    return out


def ocr_available() -> bool:
    return shutil.which("tesseract") is not None


MIN_LINE_CONFIDENCE = 0.5
MIN_LINE_CHARS = 3
MIN_CJK_CHARS = 2


def _rows(pieces: Sequence[OcrLine]) -> list[OcrLine]:
    """Pieces of text on one row, joined left to right: an OCR returns Code Geass's tiled title as 魔神 / が / 生 /
    た / 日."""
    rows: list[list[OcrLine]] = []
    for x in sorted(pieces, key=lambda x: x.box[1] + x.box[3] / 2):
        mid, height = x.box[1] + x.box[3] / 2, x.box[3]
        if rows:
            last = rows[-1]
            last_mid = sum(y.box[1] + y.box[3] / 2 for y in last) / len(last)
            if abs(mid - last_mid) <= max(height, max(y.box[3] for y in last)) / 2:
                last.append(x)
                continue
        rows.append([x])
    out = []
    for row in rows:
        row.sort(key=lambda x: x.box[0])
        x0, y0 = min(x.box[0] for x in row), min(x.box[1] for x in row)
        x1 = max(x.box[0] + x.box[2] for x in row)
        y1 = max(x.box[1] + x.box[3] for x in row)
        out.append(OcrLine(" ".join(x.text for x in row), min(x.confidence for x in row), (x0, y0, x1 - x0, y1 - y0)))
    return out


def ocr_lines(ocr: Ocr, image: Path, languages: Sequence[str] = ()) -> list[str]:
    """A frame's normalized lines, top to bottom. With languages, the frame is read twice: English text comes from
    the English read (Apple Vision's Japanese rates English lines 0.3-0.5 and misses some), the rest from a read in
    those languages. Japanese and Korean pieces are kept at any confidence and joined by row; a line of them needs
    MIN_CJK_CHARS."""
    found = list(ocr(image))
    if languages:
        found = [x for x in found if not has_cjk(x.text)]
        found += [x for x in ocr(image, languages=list(languages)) if has_cjk(x.text)]
    kept = [x for x in found if not has_cjk(x.text)
            and x.confidence >= MIN_LINE_CONFIDENCE and len(x.text.strip()) >= MIN_LINE_CHARS]
    cjk = [x for x in found if has_cjk(x.text)]
    if cjk:
        kept += _rows(cjk)
    kept.sort(key=lambda x: (x.box[1], x.box[0]))
    lines = [normalize(x.text) for x in kept]
    return [n for n in lines if n and (not has_cjk(n) or cjk_chars(n) >= MIN_CJK_CHARS)]


def read_file(path: Path, windows: Sequence[Window] = ("head", "tail"), *, ocr: Optional[Ocr] = None,
              head_s: float = HEAD_S, tail_s: float = TAIL_S, fps: float = FPS,
              max_width: int = WIDTH, keep: Optional[Path] = None, languages: Sequence[str] = ()) -> list[Read]:
    """The lines on each sampled frame of the file's opening and closing minutes. With keep, every frame that had
    text is kept there (Read.image): the picture a reviewer sees must be the very frame that was read, and seeking
    to its time again can land a second off, on another frame of fast credits. languages: titles in these are read
    too (the OCR is asked for them)."""
    ocr = ocr or tesseract_ocr
    w0, h0, sar, duration = _probe(path)
    size = frame_size(w0, h0, sar, max_width)
    spans: list[tuple[Window, float, float]] = []
    if "head" in windows:
        spans.append(("head", 0.0, min(head_s, duration) if duration else head_s))
    if "tail" in windows and duration:
        start = max(duration - tail_s, head_s if "head" in windows else 0.0)
        if duration - start > 1:
            spans.append(("tail", start, duration - start))
    reads: list[Read] = []
    for window, start, length in spans:
        with tempfile.TemporaryDirectory(prefix="episort-frames-") as tmp:
            for i, image in enumerate(_extract(path, start, length, size, fps, Path(tmp))):
                lines = ocr_lines(ocr, image, languages)
                if lines:
                    kept = None
                    if keep is not None:
                        Path(keep).mkdir(parents=True, exist_ok=True)
                        kept = str(shutil.move(str(image), str(Path(keep) / f"{window}-{i:05d}.jpg")))
                    reads.append(Read(window, round(start + i / fps, 2), lines, kept))
    return reads


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def recurring_lines(per_file: Sequence[Sequence[Read]], min_files: int = 2) -> dict[str, set[str]]:
    """Lines read in the same window of at least min_files files: the show's name and credits, never a title."""
    seen: dict[str, Counter] = {"head": Counter(), "tail": Counter()}
    for reads in per_file:
        mine: dict[str, set[str]] = {"head": set(), "tail": set()}
        for r in reads:
            mine[r.window].update(r.lines)
        for w, lines in mine.items():
            seen[w].update(lines)
    return {w: {line for line, n in c.items() if n >= min_files} for w, c in seen.items()}


def episode_titles(ep: Mapping) -> list[tuple[Optional[str], str]]:
    """An episode's titles to look for, normalized: (None, its name), then (language, its title there)."""
    out = [(None, normalize(ep.get("name") or ""))]
    out += [(lang, normalize(t or "")) for lang, t in sorted((ep.get("titles") or {}).items())]
    seen: set[str] = set()
    titles = []
    for lang, t in out:
        if t and t not in seen:
            seen.add(t)
            titles.append((lang, t))
    return titles


def _short(title: str) -> bool:
    return has_cjk(title) and cjk_chars(title) < SHORT_CJK


def best_title(reads: Sequence[Read], episodes: Sequence[Mapping], window: Window,
               ignore: Optional[set[str]] = None) -> Optional[TitleHit]:
    """The episode whose title the window shows best (in any of its languages), with the runner-up. None when no
    title scored at all."""
    titles = [(ep, episode_titles(ep)) for ep in episodes]
    titles = [(ep, t) for ep, t in titles if t]
    # key -> (score, t, text read, (language, title matched))
    best: dict[tuple[int, int], tuple[float, float, str, tuple[Optional[str], str]]] = {}
    frames: Counter = Counter()
    ignore = ignore or set()
    for r in reads:
        if r.window != window:
            continue
        lines = [x for x in r.lines if x not in ignore]
        cands = _candidates(lines)
        if not cands:
            continue
        crowded = len(lines) > SHORT_LINES
        for ep, mine in titles:
            key = (int(ep["season"]), int(ep["number"]))
            score, text, which = max(((0.0 if crowded and _short(title) else title_score(title, c), c, (lang, title))
                                      for lang, title in mine for c in cands), key=lambda x: x[0])
            if score >= MIN_SCORE:
                frames[key] += 1
            if score > best.get(key, (-1.0,))[0]:
                best[key] = (score, r.t, text, which)
    if not best:
        return None
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
    (season, number), (score, t, text, (lang, matched)) = ranked[0]
    ep = next(e for e, _ in titles if (int(e["season"]), int(e["number"])) == (season, number))
    runner = None
    margin = score
    if len(ranked) > 1:
        (s2, n2), (score2, _, _, _) = ranked[1]
        ep2 = next(e for e, _ in titles if (int(e["season"]), int(e["number"])) == (s2, n2))
        runner = {"season": s2, "episode": n2, "title": ep2.get("name"), "score": round(score2, 4)}
        margin = score - score2
    sure = score >= MIN_SCORE and margin >= MIN_MARGIN
    if sure and _short(matched) and frames[(season, number)] < SHORT_FRAMES:
        sure = False  # two characters read once could be anything on screen
    return TitleHit(window=window, season=season, episode=number, title=ep.get("name") or "",
                    score=round(score, 4), t=t, text=text, frames=frames[(season, number)], runner_up=runner,
                    sure=sure, language=lang,
                    matched=(ep.get("titles") or {}).get(lang) if lang else None)


# ---------------------------------------------------------------------------
# The check, once per show
# ---------------------------------------------------------------------------
def pick_samples(files: Sequence[Path], n: int = SAMPLE_FILES) -> list[Path]:
    """Files spread over the list (first, middle, last): far apart episodes share no title."""
    files = list(files)
    if len(files) <= n:
        return files
    idx = sorted({round(i * (len(files) - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
    return [files[i] for i in idx]


def title_languages(episodes: Sequence[Mapping]) -> list[str]:
    """The languages the episodes have titles in besides their names ("ja"), for the OCR."""
    return sorted({lang for ep in episodes for lang in (ep.get("titles") or {}) if lang != "en"})


def check(files: Sequence[Path], episodes: Sequence[Mapping], *, ocr: Optional[Ocr] = None,
          frames_dir: Optional[Path] = None, samples: int = SAMPLE_FILES, head_s: float = HEAD_S,
          tail_s: float = TAIL_S, fps: float = FPS, progress: Optional[Progress] = None) -> TitleCards:
    """Whether the show's files show their episode's title on screen (see the module's notes). With frames_dir,
    the frame each title was read on is saved there (NN-head.jpg, NN-tail.jpg) for someone to look at. Episodes
    with titles in another language ("titles") have them read too."""
    chosen = pick_samples([Path(f) for f in files], samples)
    languages = title_languages(episodes)
    if not chosen:
        return TitleCards(found=False, note="no files to read", languages=languages)
    with tempfile.TemporaryDirectory(prefix="episort-kept-") as kept:
        return _check(chosen, episodes, ocr=ocr, frames_dir=frames_dir, keep=Path(kept) if frames_dir else None,
                      head_s=head_s, tail_s=tail_s, fps=fps, progress=progress, languages=languages)


def _check(chosen: list[Path], episodes: Sequence[Mapping], *, ocr: Optional[Ocr], frames_dir: Optional[Path],
           keep: Optional[Path], head_s: float, tail_s: float, fps: float,
           progress: Optional[Progress], languages: list[str]) -> TitleCards:
    per_file: list[list[Read]] = []
    for i, f in enumerate(chosen):
        if progress is not None:
            progress(f"title cards: reading {f.name}", i / len(chosen))
        per_file.append(read_file(f, ("head", "tail"), ocr=ocr, head_s=head_s, tail_s=tail_s, fps=fps,
                                  keep=keep / f"{i:02d}" if keep is not None else None, languages=languages))
    recurring = recurring_lines(per_file, 2) if len(chosen) > 1 else {"head": set(), "tail": set()}
    out_samples: list[dict] = []
    hits: dict[Window, list[TitleHit]] = {"head": [], "tail": []}
    for i, (f, reads) in enumerate(zip(chosen, per_file)):
        sample: dict[str, Any] = {"path": str(f), "head": None, "tail": None}
        for window in ("head", "tail"):
            hit = best_title(reads, episodes, window, recurring[window])
            if hit is None:
                continue
            if hit.sure:
                hits[window].append(hit)
            if frames_dir is not None and hit.score >= MIN_SCORE:
                hit.image = _picture(f, reads, hit, Path(frames_dir) / f"{i + 1:02d}-{window}.jpg")
            sample[window] = hit
        out_samples.append(sample)
    previews = sum(1 for x in out_samples if x["head"] is not None and x["tail"] is not None
                   and x["head"].sure and x["tail"].sure and x["tail"].season == x["head"].season
                   and x["tail"].episode == x["head"].episode + 1)
    need = 1 if len(chosen) == 1 else 2

    def enough(window: Window) -> bool:
        distinct = {(h.season, h.episode) for h in hits[window]}
        return len(distinct) >= need

    where: Optional[Window] = None
    preview: Optional[Window] = None
    if enough("head"):
        where = "head"
        preview = "tail" if previews else None
    elif enough("tail"):
        where = "tail"
    n = len(chosen)
    if where is not None:
        keys = ", ".join(h.key for h in hits[where])
        place = "opening" if where == "head" else "end credits"
        note = f"Read the episode's title in the {place} of {len(hits[where])} of {n} files ({keys})."
        langs = Counter(h.language for h in hits[where] if h.language)
        if langs and sum(langs.values()) * 2 > len(hits[where]):
            note = note[:-1] + f", in {LANGUAGE_NAMES.get(langs.most_common(1)[0][0], langs.most_common(1)[0][0])}."
        if preview:
            note += " The closing minutes show the next episode's title."
    else:
        best = max(len(hits["head"]), len(hits["tail"]))
        note = (f"No episode title on screen in {n} file{'s' if n != 1 else ''}." if not best else
                f"A title was read in only {best} of {n} files, or the same one in several: not enough to go by.")
    for x in out_samples:
        for window in ("head", "tail"):
            if x[window] is not None:
                x[window] = x[window].to_dict()
    return TitleCards(found=where is not None, where=where, preview=preview, samples=out_samples,
                      recurring={w: sorted(v)[:200] for w, v in recurring.items()}, note=note, languages=languages)


def _picture(path: Path, reads: Sequence[Read], hit: TitleHit, dest: Path) -> Optional[str]:
    """The frame the title was read on, copied to dest (or, when it wasn't kept, seeked to again)."""
    read = next((r for r in reads if r.window == hit.window and r.t == hit.t and r.image), None)
    if read is not None and Path(read.image).is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(read.image, dest)
        return str(dest)
    saved = save_frame(path, hit.t, dest)
    return str(saved) if saved else None


# ---------------------------------------------------------------------------
# Identifying files by their titles
# ---------------------------------------------------------------------------
def identify_files(files: Sequence[Path], episodes: Sequence[Mapping], cards: TitleCards, *,
                   ocr: Optional[Ocr] = None, head_s: float = HEAD_S, tail_s: float = TAIL_S, fps: float = FPS,
                   progress: Optional[Progress] = None) -> dict[Path, TitleHit]:
    """Each file's title in the show's window. Text the check found in several files is ignored, and so is text
    in more than half of these files (at least two). Only sure hits identify a file; the rest come back too, as
    evidence for the caller."""
    if not cards.found or cards.where is None or not files:
        return {}
    window: Window = cards.where
    per_file: list[list[Read]] = []
    for i, f in enumerate(files):
        if progress is not None:
            progress(f"title card of {Path(f).name}", i / len(files))
        try:
            per_file.append(read_file(Path(f), (window,), ocr=ocr, head_s=head_s, tail_s=tail_s, fps=fps,
                                      languages=cards.languages))
        except RuntimeError:
            per_file.append([])
    ignore = set(cards.recurring.get(window) or [])
    if len(files) > 1:
        ignore |= recurring_lines(per_file, max(2, math.ceil(len(files) / 2)))[window]
    out: dict[Path, TitleHit] = {}
    for f, reads in zip(files, per_file):
        hit = best_title(reads, episodes, window, ignore)
        if hit is not None:
            out[Path(f)] = hit
    return out
