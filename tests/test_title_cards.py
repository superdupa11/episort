"""
Title cards (episort.title_cards): the per-show check and identify() by the title
on screen. Frames and OCR are scripted (read_file is replaced) except in the last
test, which draws a title card into a clip and reads it back with ffmpeg and
tesseract. The scripted shows follow what the real ones did on 2026-11-30:
Avatar's title after the opening, Ouran's next-episode preview at the end,
Trollhunters' in the end credits, Code Geass's credit that contains a title;
and (2026-12-01) Death Note's and Code Geass's Japanese cards.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

import identifier as I
from episort import api
from episort import title_cards as tc
from episort.api import IdentifyConfig, Show
from episort.title_cards import Read, TitleCards

AVATAR = ["The Boy in the Iceberg", "The Avatar Returns", "The Southern Air Temple", "The Warriors of Kyoshi",
          "The King of Omashu", "Imprisoned", "The Spirit World (Winter Solstice, Part 1)",
          "Avatar Roku (Winter Solstice, Part 2)"]


def _eps(titles, season=1):
    return [{"season": season, "number": i + 1, "name": t, "runtime": 23, "summary": ""} for i, t in enumerate(titles)]


def _script(monkeypatch, reads_by_file):
    """read_file returns the scripted reads of a file (by name), in the windows asked for."""
    calls = []

    def fake(path, windows=("head", "tail"), keep=None, **kw):
        calls.append((Path(path).name, tuple(windows)))
        out = [r for r in reads_by_file.get(Path(path).name, []) if r.window in windows]
        if keep is not None:  # the frames read are kept, as the real read_file does
            keep.mkdir(parents=True, exist_ok=True)
            for r in out:
                (keep / f"{r.window}-{int(r.t)}.jpg").write_bytes(f"frame {Path(path).name} {r.t}".encode())
            out = [Read(r.window, r.t, r.lines, str(keep / f"{r.window}-{int(r.t)}.jpg")) for r in out]
        return out

    monkeypatch.setattr(tc, "read_file", fake)
    monkeypatch.setattr(tc, "save_frame", lambda path, t, dest, *a: (dest.parent.mkdir(parents=True, exist_ok=True),
                                                                      dest.write_bytes(b"jpg"), dest)[2])
    return calls


def _r(window, t, *lines):
    return Read(window, t, [tc.normalize(x) for x in lines])


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def test_normalize_numbers_roman_numerals_and_punctuation():
    assert tc.normalize("CHAPTER ONE: THE BOY IN THE ICEBERG") == "chapter 1 the boy in the iceberg"
    assert tc.normalize("The Spirit World (Winter Solstice, Part I)") == "the spirit world winter solstice part 1"
    assert tc.normalize("Part II") == "part 2" and tc.normalize("Chapter VII") == "chapter 7"
    assert tc.normalize("I Am Here, and V") == "i am here and v"  # a pronoun and a letter stay words
    assert tc.normalize("Café & Bar's") == "cafe and bars"


def test_title_score_wants_the_numbers_and_takes_a_title_inside_a_line():
    s = lambda title, text: tc.title_score(tc.normalize(title), tc.normalize(text))
    assert s("The Boy in the Iceberg", "CHAPTER ONE: THE BOY IN THE ICEBERG") == 1.0
    assert s("The Spirit World (Winter Solstice, Part 1)",
             "CHAPTER SEVEN: THE SPIRIT WORLD (WINTER SOLSTICE, PART I)") == 1.0
    assert s("Becoming: Part 2", "BECOMING PART 1") <= 0.5   # Trollhunters: 0.93 by letters alone
    assert s("Becoming: Part 1", "BECOMING PART 1") == 1.0
    assert s("The Boy in the Iceberg", "THE B0Y IN THE ICEBERG") >= 0.9   # a misread letter
    assert s("Knightmare", "KNIGHTMARE DESIGN") < 0.9   # one word inside a credit isn't the title


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------
def test_check_finds_titles_after_the_opening_and_ignores_recurring_text(monkeypatch, tmp_path):
    files = [tmp_path / f"t0{i}.mkv" for i in range(1, 6)]
    credits = ("BOOK ONE:", "WATER")
    script = {
        "t01.mkv": [_r("head", 73, "AVATAR", "THE LAST AIRBENDER"),
                    _r("head", 82, *credits, "CHAPTER ONE:", "THE BOY IN THE ICEBERG"),
                    _r("tail", 1370, "WRITTEN BY", "AARON EHASZ")],
        "t03.mkv": [_r("head", 70, "AVATAR", "THE LAST AIRBENDER"),
                    _r("head", 49, *credits, "CHAPTER THREE:", "THE SOUTHERN AIR TEMPLE"),
                    _r("tail", 1365, "WRITTEN BY", "AARON EHASZ")],
        "t05.mkv": [_r("head", 75, "AVATAR", "THE LAST AIRBENDER"),
                    _r("head", 90, *credits, "CHAPTER FIVE:", "THE KING OF OMASHU")],
    }
    calls = _script(monkeypatch, script)

    cards = tc.check(files, _eps(AVATAR), frames_dir=tmp_path / "frames")

    assert [c[0] for c in calls] == ["t01.mkv", "t03.mkv", "t05.mkv"]   # first, middle, last
    assert cards.found and cards.where == "head" and cards.preview is None
    heads = [x["head"] for x in cards.samples]
    assert [h["key"] for h in heads] == ["S01E01", "S01E03", "S01E05"] and all(h["sure"] for h in heads)
    assert heads[0]["t"] == 82 and heads[0]["image"].endswith("01-head.jpg")
    assert (tmp_path / "frames" / "01-head.jpg").read_bytes() == b"frame t01.mkv 82"  # the very frame read
    assert "book 1" in cards.recurring["head"] and "aaron ehasz" in cards.recurring["tail"]
    assert "opening of 3 of 3 files" in cards.note
    assert TitleCards.from_dict(cards.to_dict()) == cards


def test_check_takes_the_closing_title_for_a_preview_of_the_next_episode(monkeypatch, tmp_path):
    titles = ["Starting Today, You Are a Host!", "The Job of a High School Host!", "Beware the Physical Exam!",
              "Attack of the Lady Manager!", "The Twins Fight!", "Fuji Is Coming!", "Jungle Pool SOS!",
              "The Sun, the Sea, and the Host Club!"]
    files = [tmp_path / f"E0{i}.mp4" for i in (1, 4, 7)]
    _script(monkeypatch, {
        "E01.mp4": [_r("head", 141, "Starting Today, You Are a Host!"),
                    _r("tail", 1394, "The Job of a High School Host!")],
        "E04.mp4": [_r("head", 150, "Attack of the Lady Manager!"), _r("tail", 1390, "The Twins Fight!")],
        "E07.mp4": [_r("head", 233, "Jungle Pool SOS!"), _r("tail", 1393, "The Sun, the Sea, and the Host Club!")],
    })

    cards = tc.check(files, _eps(titles))

    assert cards.found and cards.where == "head" and cards.preview == "tail"
    assert "next episode's title" in cards.note


def test_check_reads_titles_in_the_end_credits_with_strict_part_numbers(monkeypatch, tmp_path):
    titles = ["Becoming: Part 1", "Becoming: Part 2", "Wherefore Art Thou, Trollhunter?", "Gaggle Gone Wild",
              "Waka Chaka!", "Return of the Trollhunter", "To Catch a Changeling"]
    files = [tmp_path / f"S01e0{i}.m4v" for i in (1, 4, 7)]
    _script(monkeypatch, {
        "S01e01.m4v": [_r("head", 3, "ANIMATION TELEVISION"), _r("tail", 1335, "BECOMING", "PART 1")],
        "S01e04.m4v": [_r("tail", 1330, "GAGGLE GONE WILD")],
        "S01e07.m4v": [_r("head", 206, "DREAMWORKS TROLLHUNTERS"), _r("tail", 1330, "TO CATCH A CHANGELING")],
    })

    cards = tc.check(files, _eps(titles))

    assert cards.found and cards.where == "tail"
    first = cards.samples[0]["tail"]
    assert first["key"] == "S01E01" and first["sure"]
    assert first["runner_up"]["episode"] == 2 and first["runner_up"]["score"] <= 0.5


def test_check_finds_nothing_in_a_credit_every_file_shows_or_in_no_text(monkeypatch, tmp_path):
    titles = ["The Day a New Demon Was Born", "The White Knight Awakens", "Lelouch of the Rebellion",
              "Knightmare"]
    files = [tmp_path / f"S01e0{i}.mp4" for i in (1, 2, 3)]
    _script(monkeypatch, {name: [_r("head", 109, "CODE GEASS", "Lelouch of", "the Rebellion"),
                                 _r("head", 129, "Knightmare Design", "AKIRA YASUDA")]
                          for name in ("S01e01.mp4", "S01e02.mp4", "S01e03.mp4")})

    cards = tc.check(files, _eps(titles))
    assert not cards.found and cards.where is None
    assert all(x["head"] is None or not x["head"]["sure"] for x in cards.samples)

    _script(monkeypatch, {})
    cards = tc.check(files, _eps(titles))
    assert not cards.found and cards.note == "No episode title on screen in 3 files."


def test_check_one_title_in_three_files_is_not_enough_but_one_file_alone_is(monkeypatch, tmp_path):
    files = [tmp_path / f"t0{i}.mkv" for i in (1, 2, 3)]
    _script(monkeypatch, {"t01.mkv": [_r("head", 82, "THE BOY IN THE ICEBERG")]})
    assert not tc.check(files, _eps(AVATAR)).found
    assert tc.check(files[:1], _eps(AVATAR)).found


# ---------------------------------------------------------------------------
# identify() by title
# ---------------------------------------------------------------------------
@pytest.fixture
def titled_season(tmp_path, monkeypatch):
    folder = tmp_path / "Avatar" / "Season 1"
    folder.mkdir(parents=True)
    files = [folder / f"title_t0{i}.mkv" for i in range(3)]
    for f in files:
        f.write_bytes(b"x")
    show = Show(name="Avatar", tvmaze_id=1, episodes=_eps(AVATAR))
    config = IdentifyConfig(opensubtitles_api_key="k", opensubtitles_username="u", opensubtitles_password="p",
                            ai="none", ocr=False, alt_candidates=0, cache_dir=tmp_path / "subcache",
                            audio_tracks=False)
    cards = TitleCards(found=True, where="head", recurring={"head": ["book 1", "water"], "tail": []})
    return folder, files, show, config, cards


def test_identify_by_title_never_logs_in_when_every_title_reads(titled_season, monkeypatch):
    folder, files, show, config, cards = titled_season
    _script(monkeypatch, {
        "title_t00.mkv": [_r("head", 82, "BOOK ONE:", "WATER", "CHAPTER ONE:", "THE BOY IN THE ICEBERG")],
        "title_t01.mkv": [_r("head", 64, "BOOK ONE:", "WATER", "CHAPTER TWO:", "THE AVATAR RETURNS")],
        "title_t02.mkv": [_r("head", 49, "CHAPTER SEVEN:", "THE SPIRIT WORLD (WINTER SOLSTICE, PART I)")],
    })
    monkeypatch.setattr(I, "os_login", lambda *a, **k: pytest.fail("logged in to OpenSubtitles"))
    monkeypatch.setattr(I, "prefetch_reference_subtitles", lambda *a, **k: pytest.fail("downloaded references"))

    matches = api.identify(folder, show=show, config=config, title_cards=cards.to_dict())

    assert [m.key for m in matches] == ["S01E01", "S01E02", "S01E07"]
    assert all(m.method == "title_card" and m.confidence == 1.0 for m in matches)
    ev = matches[2].evidence["title_card"]
    assert ev["t"] == 49 and ev["window"] == "head" and ev["runner_up"]["episode"] == 8
    assert matches[0].evidence["top_scores"][0]["key"] == "S01E01"


def test_identify_by_title_sends_only_the_rest_to_dialogue(titled_season, monkeypatch):
    folder, files, show, config, cards = titled_season
    _script(monkeypatch, {
        "title_t00.mkv": [_r("head", 82, "CHAPTER ONE:", "THE BOY IN THE ICEBERG")],
        "title_t02.mkv": [_r("head", 60, "THE KING 0F 0MASH")],   # too poor to be sure
    })
    logins, wanted = [], []
    monkeypatch.setattr(I, "os_login", lambda *a, **k: logins.append(1) or "token")
    monkeypatch.setattr(I, "get_alternate_reference_subtitles", lambda *a, **k: [])
    refs_dir = folder.parent / "refs"
    refs_dir.mkdir()
    ref_text = {2: "aaron betrayed lighthouse marble nectar octopus pancake quartz",
                5: "rooster sunlight tornado umbrella volcano walnut xylophone yellow zebra",
                3: "alpha bravo charlie delta", 4: "echo foxtrot golf hotel", 6: "india juliet kilo",
                7: "lima mike november", 8: "oscar papa quebec"}
    refs = {}
    for n, text in ref_text.items():
        p = refs_dir / f"S01E{n:02d}.srt"
        p.write_text(f"1\n00:00:01,000 --> 00:00:02,000\n{text}\n\n2\n00:22:00,000 --> 00:22:00,500\n(end)\n")
        refs[f"S01E{n:02d}"] = p

    def prefetch(api_key, token, show_name, episodes, cache_dir):
        wanted.extend((e["season"], e["number"]) for e in episodes)
        return {k: v for k, v in refs.items() if (1, int(k[-2:])) in wanted}

    monkeypatch.setattr(I, "prefetch_reference_subtitles", prefetch)
    filler = "the and of to a in is that it was for on with " * 8
    texts = {files[1]: filler + ref_text[2], files[2]: filler + ref_text[5]}

    def transcript(mkv_path, *a, **k):
        I._TRANSCRIPT_SOURCES[str(mkv_path)] = "whisper"
        return texts[mkv_path], 23 * 60

    monkeypatch.setattr(I, "get_transcript", transcript)

    matches = api.identify(folder, show=show, config=config, title_cards=cards)

    assert logins == [1] and (1, 1) not in wanted and len(wanted) == 7
    assert [(m.key, m.method) for m in matches] == [("S01E01", "title_card"), ("S01E02", "direct"),
                                                    ("S01E05", "direct")]
    assert matches[2].evidence["title_card"]["sure"] is False   # what was read stays as evidence


def test_a_title_matched_file_fetches_one_reference_only_for_an_audio_tie(titled_season, monkeypatch):
    folder, files, show, config, cards = titled_season
    config.audio_tracks = True
    _script(monkeypatch, {"title_t00.mkv": [_r("head", 82, "THE BOY IN THE ICEBERG")]})
    fetched = []
    monkeypatch.setattr(I, "os_login", lambda *a, **k: "token")
    monkeypatch.setattr(I, "get_reference_subtitle", lambda key, token, show, season, ep, cache: (
        fetched.append((season, ep)), (None, "unavailable"))[1])

    def audio(path, cfg, refs):
        assert callable(refs) and not fetched   # nothing fetched until the tie asks
        refs()
        return None

    monkeypatch.setattr(api, "_audio_or_none", audio)

    matches = api.identify(folder, show=show, config=config, title_cards=cards, files=files[:1])

    assert matches[0].method == "title_card" and fetched == [(1, 1)]


def test_check_title_cards_loads_the_season_and_passes_the_ocr(monkeypatch, tmp_path):
    seen = {}

    def fake_check(files, episodes, **kw):
        seen.update(files=files, episodes=episodes, **kw)
        return TitleCards(found=False, note="none")

    monkeypatch.setattr(tc, "check", fake_check)
    show = Show(name="Avatar", episodes=_eps(AVATAR) + _eps(["Bitter Work"], season=2))
    ocr = lambda image: []
    cards = api.check_title_cards([tmp_path / "a.mkv"], show=show, season=1, ocr=ocr, frames_dir=tmp_path / "f")
    assert cards.note == "none" and len(seen["episodes"]) == 8 and seen["ocr"] is ocr
    assert seen["frames_dir"] == tmp_path / "f"
    with pytest.raises(api.IdentifyError, match="no episodes"):
        api.check_title_cards([tmp_path / "a.mkv"], show=show, season=3)


# ---------------------------------------------------------------------------
# Japanese and Korean titles (Death Note's and Code Geass's cards, 2026-12-01)
# ---------------------------------------------------------------------------
DEATH_NOTE = [("Rebirth", "新生", "신생"), ("Confrontation", "対決", "대결"), ("Dealings", "取引", "거래"),
              ("Pursuit", "追跡", "추적"), ("Tactics", "駆引", "흥정"), ("Unraveling", "綻び", "빈틈")]
CODE_GEASS = [("The Day a New Demon was Born", "魔神 が 生まれた 日", "마신이 태어난 날"),
              ("The White Knight Awakens", "覚醒　の　白き　騎士", "하얀 기사의 각성"),
              ("The False Classmate", "偽り　の　クラス　メイト", "거짓된 클래스메이트"),
              ("His Name is Zero", "その　名　は　ゼロ", "그 이름은 제로"),
              ("The Princess and the Witch", "皇女　と　魔女", "황녀와 마녀"),
              ("The Stolen Mask", "奪われた　仮面", "빼앗긴 가면"),
              ("Attack Cornelia", "コーネリア　を　撃て", "코넬리아를 쏴라")]


def _eps_lang(rows, lang="ja"):
    col = {"ja": 1, "ko": 2}[lang]
    return [{"season": 1, "number": i + 1, "name": r[0], "titles": {lang: r[col]}} for i, r in enumerate(rows)]


def test_normalize_keeps_japanese_and_korean_without_spaces_counters_or_brackets():
    n = tc.normalize
    assert n("第1話「新生」") == n("第1話 新生") == n("新生") == "新生"
    assert n("覚醒　の　白き　騎士") == n("覚醒 の 白き 騎士") == "覚醒の白き騎士"   # TMDB's spaces
    assert n("STAGE 1 魔神 が 生まれた 日") == "stage 1 魔神が生まれた日"
    assert n("제1화 신생") == "신생" and n("마신이 태어난 날") == "마신이태어난날"
    assert n("ﾃﾞｽﾉｰﾄ") == "デスノート"                     # half-width katakana
    assert n("D.N.ドリーム・パートナーズ") == "d n ドリーム パートナーズ"   # ・ is punctuation
    assert n("シヤ一リ と 銃口") == n("シャーリー　と　銃口")[:4] + "と銃口"   # small kana and 一 read as ー fold
    assert n("CHAPTER ONE: THE BOY") == "chapter 1 the boy"   # English text is unchanged


def test_title_score_compares_japanese_by_character():
    s = lambda title, text: tc.title_score(tc.normalize(title), tc.normalize(text))
    assert s("新生", "第1話「新生」") == 1.0 and s("対決", "新生") == 0.0
    assert s("新生", "STAGE 1 新生") == 1.0                       # a title on its own beside other text
    assert s("コーネリア を 撃て", "コーネリア を 撃") >= 0.9       # a tile missed
    assert s("魔神 が 生まれた 日", "魔神 が 生 た 日") < 0.9        # two missed: not sure
    assert s("新生", "新生活") < 0.9                               # a short title inside another word
    assert s("シャーリー　と　銃口", "シヤ一リと銃口") >= 0.9           # Code Geass E13 as Vision read it


def test_ocr_lines_join_pieces_on_a_row_at_any_confidence_and_ask_for_the_language(tmp_path):
    asked = []

    def ocr(image, **kw):
        asked.append(kw)
        return [tc.OcrLine("STAGE 1", 1.0, (0.4, 0.25, 0.2, 0.05)), tc.OcrLine("GAG", 0.3, (0.4, 0.3, 0.1, 0.05)),
                tc.OcrLine("日", 1.0, (0.77, 0.62, 0.04, 0.06)), tc.OcrLine("魔神", 1.0, (0.2, 0.62, 0.1, 0.06)),
                tc.OcrLine("が", 0.3, (0.36, 0.625, 0.04, 0.06)), tc.OcrLine("生", 1.0, (0.46, 0.62, 0.04, 0.06)),
                tc.OcrLine("た", 1.0, (0.65, 0.625, 0.04, 0.06)), tc.OcrLine("口", 0.3, (0.1, 0.9, 0.03, 0.03))]

    lines = tc.ocr_lines(ocr, tmp_path / "f.jpg", ["ja"])
    assert asked == [{}, {"languages": ["ja"]}]    # English from the English read, the rest from the Japanese
    assert lines == ["stage 1", "魔神が生た日"]     # GAG's confidence is too low; 口 alone is one character
    tc.ocr_lines(lambda image: [], tmp_path / "f.jpg")  # an English show's OCR is called as before


def test_check_reads_japanese_titles_and_says_so(monkeypatch, tmp_path):
    files = [tmp_path / f"S01e0{i}.mp4" for i in (1, 3, 6)]
    seen = []

    def fake(path, windows=("head", "tail"), languages=(), **kw):
        seen.append(list(languages))
        title = {"S01e01.mp4": "新生", "S01e03.mp4": "取引", "S01e06.mp4": "綻び"}[Path(path).name]
        credits = _r("head", 30, "キャラクターデザイン", "北尾勝")
        return [credits] + [_r("head", t, title) for t in (220, 221, 222)] + [_r("tail", 1283, "続く")]

    monkeypatch.setattr(tc, "read_file", fake)
    cards = tc.check(files, _eps_lang(DEATH_NOTE))
    assert cards.found and cards.where == "head" and cards.languages == ["ja"] and seen == [["ja"]] * 3
    assert cards.note.endswith("(S01E01, S01E03, S01E06), in Japanese.")
    hit = cards.samples[0]["head"]
    assert hit["key"] == "S01E01" and hit["title"] == "Rebirth" and hit["language"] == "ja"
    assert hit["matched"] == "新生" and hit["frames"] == 3
    assert tc.normalize("キャラクターデザイン") in cards.recurring["head"]


def test_a_short_title_must_be_read_twice_and_alone():
    eps = _eps_lang(DEATH_NOTE)
    once = tc.best_title([_r("head", 220, "新生")], eps, "head")
    twice = tc.best_title([_r("head", 220, "新生"), _r("head", 221, "新生")], eps, "head")
    assert once.key == twice.key == "S01E01" and not once.sure and twice.sure
    chart = [_r("head", t, "ゼロ", "総司令", "執行部", "藤堂 ディートハルト") for t in (217, 218, 219)]
    zero = tc.best_title(chart, _eps_lang(CODE_GEASS) + [{"season": 1, "number": 25, "name": "Zero",
                                                         "titles": {"ja": "ゼ　ロ"}}], "head")
    assert zero.key != "S01E25" and not zero.sure   # a short title among other text isn't a card (Code Geass E18)
    long = tc.best_title([_r("head", 225, "コーネリア を 撃")], _eps_lang(CODE_GEASS), "head")
    assert long.key == "S01E07" and long.sure and long.frames == 1   # a long one needs only the one read


def test_korean_titles_are_matched_too():
    hit = tc.best_title([_r("head", 100, "제1화", "마신이 태어난 날")], _eps_lang(CODE_GEASS, "ko"), "head")
    assert hit.key == "S01E01" and hit.sure and hit.language == "ko" and hit.matched == "마신이 태어난 날"
    english = tc.best_title([_r("head", 100, "THE WHITE KNIGHT AWAKENS")], _eps_lang(CODE_GEASS, "ko"), "head")
    assert english.key == "S01E02" and english.sure and english.language is None   # the English name still counts


class _Tmdb:
    """requests.get for TMDB: the show's original language and its season's titles in that language."""

    def __init__(self, language, names):
        self.language, self.names, self.calls = language, names, []

    def __call__(self, url, params=None, timeout=None):
        self.calls.append((url.rsplit("/3/", 1)[-1], dict(params or {})))
        if url.endswith("/season/1"):
            body = {"episodes": [{"season_number": 1, "episode_number": i + 1, "name": n}
                                 for i, n in enumerate(self.names)]}
        else:
            body = {"original_language": self.language}
        return type("R", (), {"status_code": 200, "json": lambda self: body, "raise_for_status": lambda self: None})()


def test_add_original_titles_fetches_the_shows_own_language_from_tmdb(monkeypatch):
    tmdb = _Tmdb("ja", ["新生", "対決", "第3話", ""])
    monkeypatch.setattr(api.requests, "get", tmdb)
    show = Show(name="Death Note", tmdb_id=13916, episodes=_eps([r[0] for r in DEATH_NOTE[:4]]))
    assert api.add_original_titles(show, 1, "key") == ["ja"]
    assert [ep.get("titles") for ep in show.episodes] == [{"ja": "新生"}, {"ja": "対決"}, None, None]   # placeholders
    assert tmdb.calls[1][1]["language"] == "ja-JP" and show.language == "ja"

    english = _Tmdb("en", [])
    monkeypatch.setattr(api.requests, "get", english)
    avatar = Show(name="Avatar", tmdb_id=246, episodes=_eps(AVATAR))
    assert api.add_original_titles(avatar, 1, "key") == [] and len(english.calls) == 1   # no season fetched
    assert api.add_original_titles(Show(name="x", episodes=_eps(AVATAR)), 1, "key") == []   # no TMDB id


def test_identify_reads_japanese_titles_when_the_check_did(tmp_path, monkeypatch):
    folder = tmp_path / "Death Note" / "Season 1"
    folder.mkdir(parents=True)
    f = folder / "dn_t00.mkv"
    f.write_bytes(b"x")
    monkeypatch.setattr(api.requests, "get", _Tmdb("ja", [r[1] for r in DEATH_NOTE]))
    show = Show(name="Death Note", tmdb_id=13916, episodes=_eps([r[0] for r in DEATH_NOTE]))
    config = IdentifyConfig(opensubtitles_api_key="k", opensubtitles_username="u", opensubtitles_password="p",
                            tmdb_api_key="t", ai="none", ocr=False, alt_candidates=0, audio_tracks=False,
                            cache_dir=tmp_path / "subcache")
    asked = []

    def fake(path, windows=("head", "tail"), languages=(), **kw):
        asked.append(list(languages))
        return [_r("head", 108, "駆引"), _r("head", 109, "駆引")]

    monkeypatch.setattr(tc, "read_file", fake)
    monkeypatch.setattr(I, "os_login", lambda *a, **k: pytest.fail("logged in to OpenSubtitles"))
    cards = TitleCards(found=True, where="head", languages=["ja"])

    matches = api.identify(folder, show=show, config=config, title_cards=cards.to_dict())

    assert asked == [["ja"]] and [(m.key, m.method) for m in matches] == [("S01E05", "title_card")]
    assert matches[0].title == "Tactics" and matches[0].evidence["title_card"]["matched"] == "駆引"


# ---------------------------------------------------------------------------
# Real frames: ffmpeg and tesseract
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("tesseract")), reason="needs ffmpeg and tesseract")
def test_a_drawn_title_card_is_read_back_with_tesseract(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    ImageFont = pytest.importorskip("PIL.ImageFont")
    w, h, fps, seconds = 640, 360, 4, 12
    font = ImageFont.load_default(size=34)
    blank = Image.new("RGB", (w, h), (20, 30, 60)).tobytes()
    card = Image.new("RGB", (w, h), (235, 235, 230))
    draw = ImageDraw.Draw(card)
    draw.text((60, 120), "CHAPTER ONE:", fill=(40, 40, 40), font=font)
    draw.text((60, 180), "THE BOY IN THE ICEBERG", fill=(40, 40, 40), font=font)
    clip = tmp_path / "S01E01.mkv"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "ffv1", str(clip)], stdin=subprocess.PIPE)
    for i in range(seconds * fps):
        p.stdin.write(card.tobytes() if 4 * fps <= i < 8 * fps else blank)
    p.stdin.close()
    assert p.wait() == 0

    reads = tc.read_file(clip, ("head",), head_s=seconds, keep=tmp_path / "kept")
    hit = tc.best_title(reads, _eps(AVATAR), "head")

    assert hit is not None and hit.key == "S01E01" and hit.sure and 4 <= hit.t < 8
    assert all(r.image and Path(r.image).parent == tmp_path / "kept" for r in reads)
    cards = tc.check([clip], _eps(AVATAR), frames_dir=tmp_path / "frames", head_s=seconds, tail_s=0)
    assert cards.found and Path(cards.samples[0]["head"]["image"]).read_bytes()[:2] == b"\xff\xd8"
    saved = tc.save_frame(clip, hit.t, tmp_path / "card.jpg")
    assert saved is not None and saved.stat().st_size > 1000
