"""English is driven by the recited Arabic range, not just cue count.

`_assign_spans_to_cues` picks which complete English clause each cue shows from
the cue's canonical Arabic word range `_a`,`_b`, while staying monotone and
covering every span. Regression for 41:31 where a short cue ending the first
clause (`...الأخرةۖ`) used to jump to the NEXT clause.
"""
from backend.segmenter import segments_from_qud_alignment, _assign_spans_to_cues


def test_short_arabic_cue_ending_clause_does_not_jump_to_next_clause():
    # minimal QUD-style segment stream for 41:31 (Sahih translation has 33
    # words / 3 clauses; canon has 16 Arabic words, first clause 7 words).
    ar = ("نَحۡنُ أَوۡلِيَآؤُكُمۡ فِي ٱلۡحَيَوٰةِ ٱلدُّنۡيَا وَفِي ٱلۡأٓخِرَةِۖ "
          "وَلَكُمۡ فِيهَا مَا تَشۡتَهِيٓ أَنْفُسُكُمۡ وَلَكُمۡ فِيهَا مَا تَدَّعُونَ").split()
    assert len(ar) == 16

    def qword(loc, start, end):
        return {"location": loc, "start": start, "end": end}

    def qseg(locs, t0, t1):
        words = [qword(locs[i], i * 0.5, i * 0.5 + 0.4) for i in range(len(locs))]
        n = len(locs)
        return {"kind": "quran", "ref_from": locs[0], "ref_to": locs[-1],
                "time_from": t0, "time_to": t1, "confidence": 1.0, "words": words}

    # recited cue boundaries in canon order; one cue ends exactly at ar_pos=7
    bounds = [(0, 3), (3, 6), (6, 7), (7, 10), (10, 12), (12, 16)]
    qsegs = []
    t = 0.0
    for a, b in bounds:
        locs = [f"41:31:{i+1}" for i in range(a, b)]
        qsegs.append(qseg(locs, t, t + 0.5)); t += 0.5
    segments, _ = segments_from_qud_alignment(qsegs, [], [])
    first = [s for s in segments if s["surah"] == 41 and s["ayah"] == 31]
    # the cue whose Arabic ends the first clause must still show the FIRST clause
    cue_end_first = [s for s in first if s["text_ar"].strip().endswith("ۖ")]
    assert cue_end_first, first
    assert "Hereafter" in cue_end_first[0]["text_en"], cue_end_first[0]["text_en"]
    assert "And you will have" not in cue_end_first[0]["text_en"], cue_end_first[0]["text_en"]
    # ordering preserved overall
    en_texts = " ".join(s["text_en"] for s in first).split()
    assert "Hereafter." in en_texts


def test_assign_spans_monotone_and_covers():
    items = [({}, 0, 3), ({}, 3, 7), ({}, 7, 10), ({}, 10, 14)]
    spans = [(0, 13), (13, 22)]
    out = _assign_spans_to_cues(items, spans, 0, 22, 14)
    assert out[0] == 0 and out[-1] == len(spans) - 1
    assert all(out[i] <= out[i + 1] for i in range(len(out) - 1))


def test_assign_spans_never_skips_a_span_when_evidence_jumps():
    """59:8 shape: the gloss anchor sits in span 1 for five cues then jumps
    straight to span 3. The repair must build a staircase (…, 1, 2, 3), not
    skip span 2 — "[there is also a share]." was never shown live."""
    spans = [(0, 13), (13, 26), (26, 31), (31, 35)]
    items = [({}, a, a + 3) for a in range(0, 18, 3)]
    pos = [2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 16, 17, 20, 22, 25, 31, 32, 34]
    out = _assign_spans_to_cues(items, spans, 0, 35, 18, pos, 0)
    assert set(out) == {0, 1, 2, 3}, out
    assert all(out[i] <= out[i + 1] <= out[i] + 1 for i in range(len(out) - 1)), out
