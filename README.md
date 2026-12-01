# EpiSort

![EpiSort](docs/banner.png)

Matches ripped discs to real episodes by their dialogue, then names the files properly.

Scans a directory of MKV files ripped from BluRay discs, extracts dialogue via embedded subtitles or local Whisper transcription, compares against reference subtitles from OpenSubtitles, and renames each file to standard `S01E01 - Title.mkv` format when confidence meets the threshold.

Files below the threshold get a second chance: once a season's files have all been scored, each one is mapped onto its highest-scoring episode that no other file has claimed and reported as `filled` (not `renamed`) in the summary. This rescues files whose text clearly points at one episode but whose confidence lands just under the threshold because a runner-up is close. An episode only qualifies if its raw text score reaches `--fill-min-score` (default 0.40; `0` takes the best unclaimed episode regardless), and each file stays within its own disc's episode range. Use `--no-fill-unmatched` to turn this off.

Whatever still doesn't qualify is renamed with an `UNMATCHED_` prefix so it is visible for manual review but does not get silently lost.

## Usage

```bash
python identifier.py "/path/to/Show/Season 1"
python identifier.py /path/to/Show --season 1 --dry-run
python identifier.py "/path/to/Show/Season 2" --threshold 0.85 --whisper-model small
```

`--json FILE` also writes every file's result as JSON (`-` for stdout; the log then goes to stderr). `--mlx-whisper` transcribes on the Apple Silicon GPU with mlx-whisper instead of the remote server.

## Setup

Copy `.secrets.example` to `tv.secrets` and fill in your OpenSubtitles credentials (and optionally an Anthropic key for `--ai-fallback`). See `.secrets.example` for the full key list.

```bash
pip install -r requirements.txt
```

Or install it as a package (adds the `episort` command). Whisper and OCR are extras: `whisper` (local openai-whisper), `mlx` (mlx-whisper, Apple Silicon) and `ocr` (Pillow, plus the tesseract binary).

```bash
pip install ".[ocr]"
```

## Library use

`identify()` runs the same matching as the CLI but never renames, never prompts, and takes its credentials and settings as arguments. Rename after you've reviewed the matches:

```python
from episort import IdentifyConfig, identify, apply_renames

config = IdentifyConfig.from_env()          # OPENSUBTITLES_*, TMDB_API_KEY, ANTHROPIC_API_KEY
matches = identify("/rips/White Collar/Season 1", tvmaze_id=323, season=1, config=config)
for m in matches:
    print(m.path.name, m.key, m.method, f"{m.confidence:.0%}", m.evidence["top_scores"][:2])
apply_renames([m for m in matches if m.method == "direct"])   # S01E01.mkv, ...
```

Each `EpisodeMatch` has the path, season, episode, title, confidence, a method (`direct`, `ai_fallback`, `filled` or `unmatched`) and the evidence behind it (top scores, where the text came from, the episode window, why a file wasn't matched). `episode_range` bounds the candidates, for example from a disc's title map.

### Commentary tracks

DVD rips name their audio tracks by layout ("Surround 5.1", "Stereo"), so a commentary rarely says so. Whisper always hears the soundtrack: `episort.audio_tracks` compares the tracks' sound (two mixes of one soundtrack correlate near 1, a commentary far lower), and settles a tie between two tracks that differ by transcribing a minute of each against the file's captions or the season's reference subtitles. When nothing settles it, the default track is used and no track is called a commentary.

```python
import episort

found = episort.audio_tracks("B1.mkv", config=episort.IdentifyConfig(whisper="remote", whisper_url="http://speaches:8000"))
print(found.summary())   # Track 1 (Surround 5.1) is the soundtrack; track 2 (Stereo) is a commentary (...)
print(found.main, found.commentary, found.sure)
```

`identify()` reports every file's verdict in `evidence["audio"]`.

### Title cards

Cartoons and anime often show the episode's title on screen (Avatar's "CHAPTER ONE: THE BOY IN THE ICEBERG"). `check_title_cards()` reads a few of a show's files (one frame a second, the first six minutes and the last three) through an OCR and matches the text against the show's episode titles. It decides whether the titles are readable, and where they are (the opening or the end credits). Text that every file shows, like the show's name and the credits, is never taken for a title, and the numbers in a title must match ("Part 1" isn't "Part 2"). Pass the verdict to `identify()`: each file's title is read first, and only the files without a sure title go through dialogue, against the episodes no title took. A season whose titles all read never logs in to OpenSubtitles.

```python
cards = episort.check_title_cards(files, tvmaze_id=..., season=1, frames_dir="frames/")   # tesseract by default
if cards.found:                         # look at frames/ first: each picture is the frame a title was read on
    matches = identify(folder, tvmaze_id=..., season=1, title_cards=cards)   # method "title_card" where it read
```

The OCR is any `ocr(image_path) -> [OcrLine]`; tesseract (`brew install tesseract`) is the default.

Japanese and Korean shows: with a TMDB key and id, `check_title_cards()` asks TMDB for the show's original language. For Japanese or Korean, it adds each episode's title in that language (`ep["titles"]["ja"]`, see `add_original_titles()`), so a card such as Death Note's 新生 matches "Rebirth". The OCR is then called as `ocr(image_path, languages=["ja", "en"])`, and the verdict's `languages` carries that choice over to `identify()`. That text is compared without spaces, and episode counters (第1話, 제1화) and brackets are ignored. Pieces on one row are joined left to right. A title shorter than four characters must be read on two frames. Tesseract needs the extra language data (`brew install tesseract-lang`). Apple Vision reads both languages without it.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```
