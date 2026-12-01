"""EpiSort: identify TV episodes in ripped files by their dialogue.

The command line is `python identifier.py ...` (or `episort ...` once
installed). As a library, see episort.api:

    from episort import IdentifyConfig, identify, apply_renames
"""

from episort.audio_tracks import AudioTrack, AudioTracks, classify_audio_tracks
from episort.title_cards import OcrLine, TitleCards, TitleHit, tesseract_ocr
from episort.api import (
    DEFAULT_TEMPLATE,
    EpisodeMatch,
    IdentifyConfig,
    IdentifyError,
    Show,
    add_original_titles,
    apply_renames,
    audio_tracks,
    check_title_cards,
    identify,
    load_show,
    match_from_result,
    matches_from_results,
    matches_to_json,
    target_name,
    write_json,
)

__version__ = "0.2.0"

__all__ = [
    "AudioTrack",
    "AudioTracks",
    "classify_audio_tracks",
    "OcrLine",
    "TitleCards",
    "TitleHit",
    "tesseract_ocr",
    "check_title_cards",
    "add_original_titles",
    "DEFAULT_TEMPLATE",
    "EpisodeMatch",
    "IdentifyConfig",
    "IdentifyError",
    "Show",
    "apply_renames",
    "audio_tracks",
    "identify",
    "load_show",
    "match_from_result",
    "matches_from_results",
    "matches_to_json",
    "target_name",
    "write_json",
    "__version__",
]
