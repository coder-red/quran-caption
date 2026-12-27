"""Captions rebuilt from a QUD³ alignment.

QUD tells us WHICH words were recited (ayah + word refs) and WHEN
(phoneme-level word times), so this path has no detector, no chain-hole
filling and no VAD snapping. The properties pinned here are exactly what the
Groq path got wrong on the 8-minute Al-Hashr clip: a repeated passage lost its
caption, and the words after a long madd went on screen ~1 s early.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.providers.qud import QudUnavailable
from backend.segmenter import (
    WORD_CUE_WORDS,
    _OPENER_RAW,
    _qud_retag_leading_opener,
    _qud_breath_runs,
    _qud_trim_silence_overhang,
    segments_from_qud_alignment,
)
from data.quran_text import _normalize, load_ayah_texts, load_english_texts


def _qseg(surah, ayah, w0, w1, t0=0.0, step=0.8, dur=0.6, conf=0.93, rel0=0.0):
    """One quran segment reciting canon words w0..w1 of (surah, ayah).

    Word times are relative to the segment's `time_from` (as QUD sends them);
    rel0 lets a second ayah be appended to the same segment."""
    words = []
    for i, wpos in enumerate(range(w0, w1 + 1)):
        words.append({
            "location": f"{surah}:{ayah}:{wpos}",
            "start": round(rel0 + i * step, 3),
            "end": round(rel0 + i * step + dur, 3),
        })
    return {
        "kind": "quran",
        "ref_from": f"{surah}:{ayah}:{w0}",
        "ref_to": f"{surah}:{ayah}:{w1}",
        "time_from": t0,
        "time_to": round(t0 + rel0 + (w1 - w0) * step + dur, 3),
        "confidence": conf,
        "words": words,
    }


def _joined(segments):
    return " ".join(s["text_ar"] for s in segments).split()


def test_full_ayah_one_phrase_complete_text_and_short_cues():
    canon = load_ayah_texts()["59:15"].split()
    segments, words = segments_from_qud_alignment([_qseg(59, 15, 1, 11)], [], [])
    assert segments, "expected captions"
    assert _joined(segments) == canon, _joined(segments)
    assert len(words) == 11
    for cue in segments:
        assert 1 <= len(cue["text_ar"].split()) <= WORD_CUE_WORDS
        assert cue["text_ar"].strip() and cue["text_en"].strip()
    for a, b in zip(segments, segments[1:]):
        assert a["end"] <= b["start"] + 0.001, (a, b)
    assert all(c["ayah"] == 15 for c in segments)


def test_mid_ayah_text_is_sliced_to_the_recited_words():
    canon = load_ayah_texts()["59:2"].split()
    segments, _ = segments_from_qud_alignment([_qseg(59, 2, 5, 8)], [], [])
    assert _joined(segments) == canon[4:8], _joined(segments)
    assert segments[0]["start"] < segments[-1]["start"]


def test_multi_ayah_segment_splits_per_ayah():
    q = _qseg(59, 1, 9, 11, t0=0.0)
    q2 = _qseg(59, 2, 1, 3, t0=0.0, rel0=2.4)
    q["words"].extend(q2["words"])
    q["ref_to"] = "59:2:3"
    q["time_to"] = q2["time_to"]
    segments, _ = segments_from_qud_alignment([q], [], [])
    assert {c["ayah"] for c in segments} == {1, 2}
    a1 = load_ayah_texts()["59:1"].split()
    a2 = load_ayah_texts()["59:2"].split()
    assert _joined([c for c in segments if c["ayah"] == 1]) == a1[8:11]
    assert _joined([c for c in segments if c["ayah"] == 2]) == a2[:3]


def test_repeat_is_captioned_twice_in_recitation_order():
    """The real Al-Hashr failure: 59:7:9-11 said twice. QUD returns the
    repeat as its own segment; both must caption, in order, with the
    repeated words — never the previous ayah's text."""
    canon = load_ayah_texts()["59:7"].split()
    first = _qseg(59, 7, 9, 11, t0=140.0)
    again = _qseg(59, 7, 9, 11, t0=146.0)
    segments, words = segments_from_qud_alignment([first, again], [], [])
    assert len(words) == 6
    stamps = sorted({round(w["start"], 1) for w in words})
    assert len(stamps) >= 5 and min(stamps) < 146.5 <= max(stamps)
    early = [c for c in segments if c["start"] < 145.0]
    late = [c for c in segments if c["start"] >= 145.0]
    assert early and late
    assert _joined(early) == canon[8:11]
    assert _joined(late) == canon[8:11]


def test_split_pieces_of_one_ayah_advance_through_its_translation():
    """QUD splits one ayah into several segments at a pause. Each piece used
    to show the whole clause its first word fell in, so consecutive cues
    repeated the same translation; the pieces must instead split the ayah's
    English between them, in order and complete."""
    en = load_english_texts()["59:2"].split()
    first = _qseg(59, 2, 1, 3, t0=10.0)
    rest = _qseg(59, 2, 4, 6, t0=13.0)
    segments, _ = segments_from_qud_alignment([first, rest], [], [])
    a = [c for c in segments if c["start"] < 12.9]
    b = [c for c in segments if c["start"] >= 12.9]
    assert a and b
    # Each piece shows a complete phrase; a phrase may be held over both
    # cues, but the cues never jump backwards or cut a clause in half. The
    # clip recites only the ayah's first six words, so coverage is partial.
    starts = []
    for cue in a + b:
        w = cue["text_en"].split()
        assert w
        pos = next((i for i in range(len(en) - len(w) + 1)
                    if en[i:i + len(w)] == w), None)
        assert pos is not None, cue["text_en"]
        starts.append(pos)
    assert starts == sorted(starts), starts


def test_basmala_special_displays_1_1():
    canon = load_ayah_texts()["1:1"]
    qs = {
        "kind": "special", "special_type": "Basmala", "time_from": 0.3,
        "words": [{"location": f"0:0:{i}", "start": i * 0.9, "end": i * 0.9 + 0.7}
                  for i in range(1, 5)],
    }
    segments, _ = segments_from_qud_alignment([qs], [], [])
    assert {c["surah"] for c in segments} == {1}
    assert {c["ayah"] for c in segments} == {1}
    assert _joined(segments) == canon.split()


def test_istiadha_special_displays_1_0():
    qs = {
        "kind": "special", "special_type": "Isti'adha", "time_from": 0.0,
        "words": [{"location": f"0:1:{i}", "start": i * 0.9, "end": i * 0.9 + 0.7}
                  for i in range(1, 6)],
    }
    segments, _ = segments_from_qud_alignment([qs], [], [])
    assert {c["ayah"] for c in segments} == {0}
    assert _joined(segments) == _OPENER_RAW["istiadha"].split()


def test_istiadha_plus_basmala_splits_into_two_captions():
    words = []
    for i in range(1, 6):
        words.append({"location": f"0:1:{i}", "start": i * 0.9,
                      "end": i * 0.9 + 0.7})
    for i in range(1, 5):
        words.append({"location": f"0:0:{i}", "start": 5.0 + i * 0.9,
                      "end": 5.0 + i * 0.9 + 0.7})
    qs = {"kind": "special", "special_type": "Isti'adha+Basmala",
          "time_from": 0.0, "words": words}
    segments, _ = segments_from_qud_alignment([qs], [], [])
    ayahs = sorted({c["ayah"] for c in segments})
    assert ayahs == [0, 1], ayahs
    isti = [c for c in segments if c["ayah"] == 0]
    basm = [c for c in segments if c["ayah"] == 1]
    assert _joined(isti) == _OPENER_RAW["istiadha"].split()
    assert _joined(basm) == load_ayah_texts()["1:1"].split()
    assert max(c["end"] for c in isti) <= min(c["start"] for c in basm) + 0.001


def test_out_of_range_location_raises():
    q = _qseg(59, 2, 1, 2)
    q["words"][0]["location"] = "59:2:999"
    with pytest.raises(QudUnavailable):
        segments_from_qud_alignment([q], [], [])


def test_empty_alignment_raises():
    with pytest.raises(QudUnavailable):
        segments_from_qud_alignment([], [], [])


def test_leading_takbir_is_retagged_to_the_opener():
    """QUD has no takbir special; a recording that opens with takbir must not
    be captioned as whatever canon ayah merely contains those words."""
    seg = {"surah": 59, "ayah": 22, "start": 0.0, "end": 2.0,
           "text_ar": "x", "text_en": "x"}
    ws = [{"text": "ٱللَّهُ", "start": 0.0, "end": 1.0},
          {"text": "أَكْبَرُ", "start": 1.0, "end": 2.0}]
    base = [(seg, ws)]
    _qud_retag_leading_opener(base)
    out, words = base[0]
    assert (out["surah"], out["ayah"]) == (1, 0)
    assert out["text_ar"] == _OPENER_RAW["takbir"]
    assert [w["text"] for w in words] == _OPENER_RAW["takbir"].split()


def test_retag_only_applies_to_the_first_piece():
    opener = {"surah": 1, "ayah": 1, "start": 0.0, "end": 3.0,
              "text_ar": "بسم", "text_en": "b"}
    ows = [{"text": "بِسْمِ", "start": 0.0, "end": 3.0}]
    seg = {"surah": 9, "ayah": 72, "start": 4.0, "end": 6.0,
           "text_ar": "x", "text_en": "x"}
    ws = [{"text": "ٱللَّهُ", "start": 4.0, "end": 5.0},
          {"text": "أَكْبَرُ", "start": 5.0, "end": 6.0}]
    base = [(opener, ows), (seg, ws)]
    _qud_retag_leading_opener(base)
    assert base[1][0]["ayah"] == 72, "a mid-clip takbir is legitimate canon"


def test_caption_never_runs_through_a_measured_breath():
    """QUD's last word end can absorb the trailing pause (measured: a 0.49 s
    breath at 44.25 inside a cue ending 44.77). The cue must be cut back to
    the silence onset so the screen is blank while the reciter breathes."""
    seg = _qseg(59, 15, 1, 6)          # words every 0.8 s, 0.6 s each
    segments, _ = segments_from_qud_alignment([seg], [((2.1), 2.6)], [(0.0, 20.0)])
    first = segments[0]
    assert first["end"] <= 2.101, segments[:2]
    assert first["start"] < 2.1


def test_a_short_articulation_dip_does_not_blank_the_next_words():
    """A 0.38 s VAD dip is not a breath; trimming there left 1.18 s of recited
    "أَنَّهُم" with no caption (real Al-Hashr run at 40.1 s)."""
    seg = _qseg(59, 15, 1, 6)
    segments, _ = segments_from_qud_alignment([seg], [(2.1, 2.48)], [(0.0, 20.0)])
    # the cue keeps its word end (2.2 s) plus lead-out instead of being
    # pulled back to the dip at 2.1
    assert segments[0]["end"] >= 2.2, segments[:2]


def test_trust_times_keeps_the_qud_start_not_the_vad_edge():
    """The word after a long madd starts at 1.2 s; the VAD run began at 0.0
    (continuous voicing). Snapping to the VAD edge would put the next words on
    screen over the held madd — trust_times must keep QUD's phoneme times."""
    seg = _qseg(59, 15, 1, 6, t0=1.2)
    segments, _ = segments_from_qud_alignment([seg], [], [(0.0, 20.0)])
    assert segments[0]["start"] > 1.1, segments[0]


def test_engine_is_reported():
    from backend.main import _align_with_qud

    class FakeQud:
        name = "qud"

        def align(self, path, progress_cb=None):
            return {"segments": [_qseg(59, 1, 1, 11)]}

    resp = _align_with_qud(FakeQud(), "x.wav", None, None, None, None)
    assert resp.engine == "qud"
    assert resp.surah.id == 59
    assert (resp.start_ayah, resp.end_ayah) == (1, 1)
    assert len(resp.words) == 11


def test_coverage_guard_fires_on_a_barely_aligned_clip():
    from backend.main import _align_with_qud

    class FakeQud:
        name = "qud"

        def align(self, path, progress_cb=None):
            return {"segments": [_qseg(59, 1, 1, 11, t0=0.0)]}  # 8.8 s

    with pytest.raises(QudUnavailable) as exc:
        _align_with_qud(FakeQud(), "x.wav", [(0.0, 100.0)], None, None, None)
    assert "voiced audio" in str(exc.value)


def test_coverage_guard_spares_a_partially_aligned_intro():
    """A du'a intro the aligner skipped must not veto a solid Quran stretch."""
    from backend.main import _align_with_qud

    class FakeQud:
        name = "qud"

        def align(self, path, progress_cb=None):
            # 30 s intro the aligner skipped; the Quran stretch is solid
            return {"segments": [_qseg(59, 1, 1, 11, t0=30.0, step=7.0, dur=6.0)]}

    resp = _align_with_qud(FakeQud(), "x.wav", [(0.0, 100.0)], None, None, None)
    assert resp.engine == "qud"


def test_few_quran_words_raises():
    from backend.main import _align_with_qud

    class FakeQud:
        name = "qud"

        def align(self, path, progress_cb=None):
            return {"segments": [_qseg(59, 1, 1, 3)]}

    with pytest.raises(QudUnavailable):
        _align_with_qud(FakeQud(), "x.wav", None, None, None, None)


def test_align_impl_falls_back_to_groq(monkeypatch):
    """A QUD quota/outage must run the unchanged Groq path, not fail."""
    import backend.main as m

    wav = os.path.join("data", "test_multisurah.wav")
    if not os.path.exists(wav):
        pytest.skip("no wav fixture")

    class FakeQud:
        name = "qud"

    class FakeGroq:
        name = "groq"

    sentinel = object()
    calls = {"fallback": 0}

    monkeypatch.setattr(m, "get_asr_provider",
                        lambda name=None: FakeQud() if name == "qud" else FakeGroq())

    def _bad_qud(*a, **k):
        raise QudUnavailable("quota exhausted")

    def _ok_groq(provider, *a, **k):
        calls["fallback"] += 1
        assert isinstance(provider, FakeGroq)
        return sentinel

    monkeypatch.setattr(m, "_align_with_qud", _bad_qud)
    monkeypatch.setattr(m, "_align_with_provider", _ok_groq)
    out = m._align_impl(None, asr_backend="qud", media_path=wav)
    assert out is sentinel
    assert calls["fallback"] == 1


def test_align_impl_reports_fallback_reason(monkeypatch):
    """The response must say WHY the fallback ran: the deployed host cannot
    be probed from outside and the stage text is gone once the job finishes."""
    import backend.main as m
    from backend.models import AlignResponse

    wav = os.path.join("data", "test_multisurah.wav")
    if not os.path.exists(wav):
        pytest.skip("no wav fixture")

    class FakeQud:
        name = "qud"

    class FakeGroq:
        name = "groq"

    monkeypatch.setattr(m, "get_asr_provider",
                        lambda name=None: FakeQud() if name == "qud" else FakeGroq())
    monkeypatch.setattr(m, "_align_with_qud",
                        lambda *a, **k: (_ for _ in ()).throw(
                            QudUnavailable("HTTP 402: GPU quota exhausted")))
    monkeypatch.setattr(
        m, "_align_with_provider",
        lambda *a, **k: AlignResponse(
            surah={"id": 1, "name_ar": "الفاتحة", "name_en": "Al-Fatihah"},
            start_ayah=1, end_ayah=1, confidence=1.0,
            words=[], chunks=[], segments=[], srt="", vtt="", engine="groq"))
    out = m._align_impl(None, asr_backend="qud", media_path=wav)
    assert out.engine == "groq"
    assert "402" in out.engine_note and "QUD unavailable" in out.engine_note


def test_qud_request_overlaps_the_local_vad(monkeypatch):
    """The remote QUD call must be in flight while the local VAD runs, so its
    network/GPU time hides behind the VAD instead of adding to the align."""
    import threading
    import time
    import backend.main as m
    from backend import vad as vad_mod

    wav = os.path.join("data", "test_multisurah.wav")
    if not os.path.exists(wav):
        pytest.skip("no wav fixture")

    events = []
    qud_started = threading.Event()
    vad_started = threading.Event()
    vad_done = threading.Event()

    class FakeQud:
        name = "qud"

        def align(self, path, progress_cb=None):
            events.append("qud_start")
            qud_started.set()
            assert vad_started.wait(5), "VAD never started while QUD was in flight"
            assert vad_done.wait(5), "VAD never finished"
            time.sleep(0.05)
            if progress_cb:
                progress_cb(30, "queued gpu")
            events.append("qud_end")
            return {"segments": [_qseg(59, 1, 1, 11)]}

    def fake_vad(path, sr):
        events.append("vad_start")
        vad_started.set()
        assert qud_started.wait(5), "QUD was not started before the VAD"
        time.sleep(0.05)
        events.append("vad_end")
        vad_done.set()
        return [(0.0, 9.0)]

    monkeypatch.setattr(m, "get_asr_provider", lambda name=None: FakeQud())
    monkeypatch.setattr(vad_mod, "get_speech_segments_from_file", fake_vad)
    monkeypatch.setattr(m, "_audible_end_from_file", lambda *a, **k: 9.0)
    stages = []
    out = m._align_impl(None, asr_backend="qud", media_path=wav,
                        p=lambda stage, pct: stages.append((stage, pct)))
    assert out.engine == "qud"
    # Both sides waited on each other's start event, so the QUD request was
    # already in flight before the VAD finished, and it only completed after.
    assert events.index("qud_start") < events.index("vad_end")
    assert events.index("vad_end") < events.index("qud_end")
    # QUD's stage labels are buffered until the VAD reports, so the progress
    # display never jumps backwards.
    labels = [s for s, _ in stages]
    assert labels.index("speech segments found") < labels.index("queued gpu")


def test_align_impl_reports_qud_failure_when_no_fallback(monkeypatch):
    import backend.main as m

    wav = os.path.join("data", "test_multisurah.wav")
    if not os.path.exists(wav):
        pytest.skip("no wav fixture")

    class FakeQud:
        name = "qud"

    # QUD is configured, but no usable fallback provider exists.
    monkeypatch.setattr(m, "get_asr_provider",
                        lambda name=None: FakeQud() if name == "qud" else None)
    monkeypatch.setattr(m, "_align_with_qud",
                        lambda *a, **k: (_ for _ in ()).throw(
                            QudUnavailable("rate limited")))
    out = m._align_impl(None, asr_backend="qud", media_path=wav)
    assert "QUD aligner failed" in getattr(out, "error", "")


# ---------------------------------------------------------------------------
# Cue English must be the translation of the words on screen. The ayah-level
# translation is allocated across cues with the word-by-word glosses as the
# alignment key (data/quran_wbw.json); proportional word counts alone jumped
# across clauses (Al-Mulk 67:8 showed "Every time" over "ٱلْغَيۡظِ").
# ---------------------------------------------------------------------------

def _cues_of(segments, needle):
    return [c for c in segments if needle and needle in c["text_ar"]]


def assert_complete_phrases(expected, cues):
    """Each cue shows one complete, contiguous phrase of the ayah translation.
    A phrase can be held over two cues while that part is being recited, so
    concatenation is no longer one-to-one — but every word is shown, in order,
    and no cue reads mid-phrase."""
    covered = [False] * len(expected)
    last = -1
    for cue in cues:
        words = cue["text_en"].split()
        assert words, cue
        start = next((i for i in range(len(expected) - len(words) + 1)
                      if expected[i:i + len(words)] == words), None)
        assert start is not None, (cue["text_en"], expected)
        assert start >= last, (start, last, cue["text_en"])
        last = start
        for i in range(start, start + len(words)):
            covered[i] = True
    # Standalone dash tokens are display debris the cleaner drops from
    # cue edges (2026-12-11) — not words that must be shown.
    assert all(c or set(w) <= {"-", "\u2013", "\u2014"}
               for c, w in zip(covered, expected)), expected


def test_english_within_a_cue_is_the_translation_of_its_arabic():
    qs = [_qseg(67, 8, 1, 3, t0=0.0), _qseg(67, 8, 4, 4, t0=3.0),
          _qseg(67, 8, 5, 7, t0=5.0), _qseg(67, 8, 8, 10, t0=9.0),
          _qseg(67, 8, 11, 13, t0=13.0)]
    segments, _ = segments_from_qud_alignment(qs, [], [])
    rage = _cues_of(segments, "ٱلۡغَيۡظِ")
    assert rage, "the rage cue must exist"
    assert "rage" in rage[0]["text_en"], rage[0]["text_en"]
    assert "Every" not in rage[0]["text_en"], rage[0]["text_en"]
    every = _cues_of(segments, "كُلَّمَآ")
    assert every and every[0]["text_en"].startswith("Every time"), every


def test_english_reordering_is_not_misplaced():
    """67:9 recites "... Allah has not sent ...", whose translation says
    "They will say, 'Yes, a warner had come to us ...'" — the first cue must
    show the start of the sentence, not swallow a later phrase. Under the
    exact-stop model its boundary is the gloss target for قد (whose
    translation "had" sits AFTER "a warner" in English order), so the cue
    may include "a warner" but must not reach "come to us" (next words)."""
    qs = [_qseg(67, 9, 1, 3, t0=0.0), _qseg(67, 9, 4, 6, t0=3.0),
          _qseg(67, 9, 7, 9, t0=6.0), _qseg(67, 9, 10, 12, t0=9.0),
          _qseg(67, 9, 13, 15, t0=12.0), _qseg(67, 9, 16, 18, t0=15.0)]
    segments, _ = segments_from_qud_alignment(qs, [], [])
    first = segments[0]["text_en"]
    assert first.startswith("They will say"), first
    assert "come to us" not in first, first
    assert len(first.split()) <= 8, first


def test_every_ayah_cue_has_english_and_shows_its_arabics_clause():
    """Whole Al-Mulk through the QUD path: every cue carries English, the
    cues of an ayah read as its complete translation in order (each cue one
    complete contiguous clause slice), no cue stops on a dangling function
    word, and no cue trails its last Arabic word by more than 2 gloss
    words. (2026-12-10: the clause model replaced exact-stop — English
    translates the Arabic on screen, it is no longer cut at the voice.)"""
    from backend.segmenter import _EN_DANGLING, _ar_to_en_pos, _word_core
    from data.quran_text import load_word_glosses

    def ends_dangling(text):
        shown = text.split()
        if not shown or len(shown) <= 1:
            return False
        # A clause-terminated ending governs its last word ("...leave with
        # you," / "...thrown into it,") — dangling only without punctuation.
        w = shown[-1].rstrip("\"'”’)]")
        return _word_core(shown[-1]) in _EN_DANGLING and not (
            w and w[-1] in ".,;:!?")

    qs, t0 = [], 0.0
    for a in range(1, 15):
        n = len(load_ayah_texts()[f"67:{a}"].split())
        qs.append(_qseg(67, a, 1, n, t0=t0))
        t0 += n * 0.8 + 1.0
    segments, _ = segments_from_qud_alignment(qs, [], [])
    texts_en = load_english_texts()
    glosses = load_word_glosses()
    for ayah in range(1, 15):
        cues = [c for c in segments if c["surah"] == 67 and c["ayah"] == ayah]
        assert cues
        for cue in cues:
            assert cue["text_en"].strip(), cue
            assert not ends_dangling(cue["text_en"]), cue
        expected = texts_en[f"67:{ayah}"].split()
        assert_complete_phrases(expected, cues)
        gl = glosses.get(f"67:{ayah}")
        n_ar = len(load_ayah_texts()[f"67:{ayah}"].split())
        if gl and len(gl) == n_ar:
            pos = _ar_to_en_pos(gl, expected, n_ar)
            ar_cum = last_start = 0
            for cue in cues:
                words = cue["text_en"].split()
                start = next(i for i in range(len(expected) - len(words) + 1)
                             if expected[i:i + len(words)] == words)
                ar_cum += len(cue["text_ar"].split())
                assert pos[ar_cum - 1] <= start + len(words) + 2, (
                    ayah, cue["text_ar"], cue["text_en"], pos[ar_cum - 1])
                last_start = start


def test_repeat_shows_the_same_english_both_times():
    first = _qseg(67, 8, 4, 4, t0=100.0)
    again = _qseg(67, 8, 4, 4, t0=110.0)
    segments, _ = segments_from_qud_alignment([first, again], [], [])
    assert len(segments) == 2
    assert segments[0]["text_en"] == segments[1]["text_en"]
    assert "rage" in segments[0]["text_en"]
    assert "Every" not in segments[0]["text_en"]


def test_gloss_data_aligns_with_canon_everywhere_it_is_used():
    from data.quran_text import load_word_glosses

    canon = load_ayah_texts()
    gloss = load_word_glosses()
    assert len(gloss) > 6000
    for key, words in gloss.items():
        assert key in canon, key
        assert len(words) == len(canon[key].split()), key


def test_missing_gloss_data_falls_back_to_a_complete_translation(monkeypatch):
    import backend.segmenter as seg

    monkeypatch.setattr(seg, "load_word_glosses", lambda: {})
    qs = [_qseg(67, 8, 1, 3, t0=0.0), _qseg(67, 8, 4, 4, t0=3.0),
          _qseg(67, 8, 5, 7, t0=5.0)]
    segments, _ = segments_from_qud_alignment(qs, [], [])
    expected = load_english_texts()["67:8"].split()
    # A missing-gloss ayah still gets complete phrases, in order — the clip
    # stops before the ayah's end, so only its recited part is covered.
    starts = []
    for cue in segments:
        words = cue["text_en"].split()
        assert words
        start = next((i for i in range(len(expected) - len(words) + 1)
                      if expected[i:i + len(words)] == words), None)
        assert start is not None, cue["text_en"]
        starts.append(start)
    assert starts == sorted(starts), starts


# ---------------------------------------------------------------------------
# A VAD dip inside a QUD word is articulation, not a breath (2026-11-28 live
# diagnosis). The Opus soundtrack the live host analyses measures a 0.42 s dip
# at 39.646 that overlaps the word أَنَّهُم (QUD 40.09-41.52); trimming there
# blanked 1.8 s of recited text. Measured dips: 39.646, 160.382, 306.174.
# ---------------------------------------------------------------------------

def test_qud_vad_dip_inside_a_word_is_not_a_breath():
    words = [{"start": 38.65, "end": 40.09},
             {"start": 40.09, "end": 41.52},
             {"start": 305.645, "end": 307.275}]
    runs = [(39.646, 40.066),   # 0.42 s dip while word 17 is still sounding
            (45.662, 46.466),   # real breath between words
            (306.174, 306.690)]  # 0.52 s dip while a word is sounding
    assert _qud_breath_runs(runs, words) == [(45.662, 46.466)]
    assert _qud_breath_runs(runs, []) == runs  # no word evidence: all dips are breaths


def test_qud_dip_spanning_quiet_word_onsets_is_not_a_breath():
    """The VAD can miss quiet onsets entirely: a 1.45 s "silence" (2.9-4.35)
    spans two recited QUD words (measured on the qurancaptions.com demo
    clip, 55:2). No single word starts before the dip, so the per-word rule
    missed it and padding pushed the cue start mid-word (and squeezed the
    whole 55:4 cue away). Union coverage >= 60% proves voicing; a real
    breath with one over-long stamp clipping its onset stays a breath."""
    words = [{"start": 0.5, "end": 3.0},
             {"start": 3.3, "end": 4.1},
             {"start": 4.1, "end": 6.3}]
    assert _qud_breath_runs([(2.9, 4.35)], words) == []
    # real breath: previous word's stamp clips the onset by 0.05 s only
    words2 = [{"start": 44.0, "end": 44.30},
              {"start": 44.77, "end": 45.5}]
    assert _qud_breath_runs([(44.25, 44.77)], words2) == [(44.25, 44.77)]


def test_qud_real_breath_still_blanks_a_straddling_cue():
    cue = {"start": 45.5, "end": 46.2}
    out = _qud_trim_silence_overhang([cue], [(45.662, 46.466)])
    assert out[0]["end"] == 45.662


def test_qud_word_is_not_blanked_by_an_opus_dip():
    """Real Al-Hashr 59:2:13-22 QUD word times, with the VAD runs measured on
    the extracted Opus soundtrack the live service aligns. The dip at 39.646
    must not cut the cue that carries word 18 (40.09-41.52)."""
    t0 = 34.60
    rel = [(0.320, 0.650), (0.650, 1.950), (1.950, 2.980),
           (2.980, 4.050), (4.050, 5.490), (5.490, 6.920),
           (6.920, 8.360), (8.360, 9.980), (9.980, 10.240),
           (10.240, 11.050)]
    qs = {
        "kind": "quran", "ref_from": "59:2:13", "ref_to": "59:2:22",
        "time_from": t0, "time_to": t0 + 11.050, "confidence": 0.976,
        "words": [{"location": f"59:2:{13 + i}",
                   "start": round(a, 3), "end": round(b, 3)}
                  for i, (a, b) in enumerate(rel)],
    }
    sil = [(39.646, 40.066), (45.662, 46.466)]
    segs, _ = segments_from_qud_alignment([qs], sil, [])
    canon = load_ayah_texts()["59:2"].split()
    word18 = canon[17]  # 59:2:18, QUD 40.09-41.52
    carrying = [c for c in segs if word18 in c["text_ar"]]
    assert carrying, f"{word18} was never shown: {[c['text_ar'] for c in segs]}"
    assert max(c["end"] for c in carrying) >= 41.45, carrying
    # No voiced stretch between 37.5 and the last word is left blank.
    spans = sorted((c["start"], c["end"]) for c in segs)
    gaps = [(a[1], b[0]) for a, b in zip(spans, spans[1:]) if b[0] > a[1] + 0.01]
    assert not [g for g in gaps if 37.5 <= g[0] <= 45.7 and g[1] - g[0] > 0.4], gaps
