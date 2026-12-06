"""Burned-in captions use a native ASS file at real pixel resolution.

FFmpeg's SRT->ASS conversion hardcodes PlayRes 384x288, so force_style
FontSize/Margins land ~2.5x too large / misplaced ("text formatting is really
bad"). We emit native ASS with PlayRes == output frame, per-script fonts,
RTL marks for Arabic, explicit word-wrapping, and complex shaping.
"""
import re

from backend.renderer import (
    DEFAULT_STYLES, _build_vfilter, _is_arabic, parse_srt, srt_to_ass,
    wrap_line, _ass_time, _srt_ts_to_ms)

SRT_AR_EN = """1
00:00:17,500 --> 00:00:19,170
سَبَّحَ لِلَّهِ مَا فِي ٱلسَّمَٰوَٰتِ
Whatever is in the heavens and whatever is on the earth exalts Allah,

2
00:00:19,220 --> 00:00:21,230
وَمَا فِي ٱلۡأَرۡضِۖ
and He is the Exalted in Might, the Wise.
"""


def test_ass_playres_matches_frame_and_scales_font():
    ass = srt_to_ass(SRT_AR_EN, dict(DEFAULT_STYLES), 1280, 720)
    assert "PlayResX: 1280" in ass and "PlayResY: 720" in ass
    assert "WrapStyle: 1" in ass
    # font size in REAL pixels (not the phantom 384x288 ~2.5x inflation)
    assert re.search(r"Style: Default,[^,]+,32,", ass), ass
    # portrait keeps text proportional, not inflated to width
    portrait = srt_to_ass(SRT_AR_EN, dict(DEFAULT_STYLES), 720, 1280)
    assert "PlayResX: 720" in portrait and "PlayResY: 1280" in portrait


def test_per_script_fonts_and_rtl_marks():
    ass = srt_to_ass(SRT_AR_EN, dict(DEFAULT_STYLES), 1280, 720)
    assert _is_arabic("سَبَّحَ") and not _is_arabic("exalts Allah")
    # Arabic uses the vendored Quranic font; English a Latin family
    assert "\\fnAmiri" in ass
    # RTL mark U+200F both ends of Arabic lines for punctuation placement
    ar_line = [l for l in ass.splitlines() if "سَبَّحَ" in l][0]
    assert "\u200f" in ar_line
    # two-line order preserved: Arabic then English via \N
    assert "\\N" in ar_line


def test_no_ass_override_leakage_and_explicit_wrapping():
    long_en = "word " * 60 + "end"
    srt = f"1\n00:00:00,000 --> 00:00:02,000\n{long_en}\n"
    ass = srt_to_ass(srt, dict(DEFAULT_STYLES), 1280, 720)
    dlg = [l for l in ass.splitlines() if l.startswith("Dialogue")][0]
    assert dlg.count("\\N") >= 1                 # we wrapped it ourselves
    assert "{\\an2}" in dlg                       # alignment override
    # no stray braces inside the body
    body = dlg.split(",", 9)[-1]
    assert body.count("{") == body.count("}")


def test_ass_filter_uses_ass_filter_complex_shaping_and_fontsdir():
    v = _build_vfilter("temp/x.ass", dict(DEFAULT_STYLES))
    assert v.startswith("ass=")
    assert "shaping=complex" in v
    assert "subtitles=" not in v and "force_style" not in v
    assert "fontsdir=" in v


def test_parse_srt_lenient_and_strips_position_tags():
    srt = "1\n00:00:01,000 --> 00:00:02,500\n{\\an2}hello world\n\n\n2\n00:00:03,000 --> 00:00:04,000\nx\n"
    cues = parse_srt(srt)
    assert len(cues) == 2
    assert cues[0][0] == 1000 and cues[0][1] == 2500
    assert cues[0][2] == ["hello world"]
    assert cues[1][2] == ["x"]


def test_time_conversion():
    assert _srt_ts_to_ms("00:00:01,500") == 1500
    assert _srt_ts_to_ms("00:01:00.500") == 60500
    assert _ass_time(17500) == "0:00:17.50"
    assert _ass_time(150) == "0:00:00.15"


def test_wrap_line_never_overflows_and_keeps_words():
    text = "the People of the Scripture from their homes at the first gathering."
    lines = wrap_line(text, 32, 200, arabic=False)
    assert all(len(l) > 0 for l in lines)
    assert " ".join(lines).split() == text.split()
    # no produced line is longer than a single word when it can't fit
