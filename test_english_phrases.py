"""English cues are complete phrases that advance with the recitation.

No cue ends on a dangling function word; a clause is not split inside a noun
phrase ("the People" | "of the Scripture"); an over-long clause splits at a
fresh phrase boundary, never inside a bracketed gloss; ordering is monotone
and every word is shown exactly once per contiguous run.
"""
from backend.segmenter import _split_span, _clause_spans, _EN_DANGLING, _EN_LIGHT

CLAUSE_59_2 = (
    "It is He who expelled the ones who disbelieved among the People of the "
    "Scripture from their homes at the first gathering."
).split()


def test_split_span_does_not_separate_noun_from_of_complement():
    cut = _split_span(CLAUSE_59_2, 0, len(CLAUSE_59_2))
    assert cut is not None
    # must not cut "the People" | "of the Scripture"
    assert not (CLAUSE_59_2[cut - 1].lower() == "people" and CLAUSE_59_2[cut].lower() == "of")
    # ...nor strand a relative pronoun's antecedent ("the ones" | "who
    # disbelieved" was the live cut — the screen showed that fragment while
    # the reciter was already past it). The cut lands after a complete verb
    # phrase, before a fresh prepositional phrase.
    assert CLAUSE_59_2[cut].lower() not in {"who", "which", "that", "of"}
    assert CLAUSE_59_2[cut - 1].lower() in {"disbelieved", "scripture", "expelled"}


def test_split_span_leaves_a_17_word_sentence_whole():
    """26:102 (16 words) split at the span-count step produced the fragment
    "and could be of the believers..." — the reference captioned video shows
    the whole sentence as one caption. Sentences under 18 words stay whole."""
    from data.quran_text import load_english_texts
    en = load_english_texts()["26:102"].split()
    assert _split_span(en, 0, len(en)) is None
    spans = _clause_spans(en, 0, len(en), min_spans=3)
    assert spans == [(0, len(en))], spans


def test_split_span_avoids_dangling_and_open_bracket():
    words = ("[the decree of] Allah came upon them from where they had not "
             "expected and He cast terror into their hearts").split()
    cut = _split_span(words, 0, len(words))
    assert cut is not None
    prev = words[cut - 1].strip("[]()\"'“”‘’.,;:!?-").lower()
    assert prev not in _EN_DANGLING and prev not in _EN_LIGHT
    assert sum(w.count("[") - w.count("]") for w in words[:cut]) == 0


def test_clause_spans_merge_mid_thought_comma_fragments():
    """59:11's quoted sentence carries a comma every few words. The old
    spans showed "in regard to you," alone on screen and stranded the verb's
    object ("anyone - ever; and if you are fought,"). Short comma fragments
    accumulate forward into complete phrases; coverage stays contiguous."""
    from data.quran_text import load_english_texts
    en = load_english_texts()["59:11"].split()
    spans = _clause_spans(en, 0, len(en), min_spans=2)
    texts = [" ".join(en[a:b]) for a, b in spans]
    assert 'in regard to you,' not in texts, texts
    assert '"If you are expelled,' not in texts, texts
    assert not any(t.endswith("anyone -") for t in texts), texts
    flat = [i for a, b in spans for i in range(a, b)]
    assert flat == list(range(len(en))), spans


def test_clause_spans_keep_the_final_tail_words():
    """Regression: the dash-fragment skip also fired at the slice end, so
    67:2's last span ("the Forgiving -") was dropped from every span and its
    words were never shown."""
    from data.quran_text import load_english_texts
    en = load_english_texts()["67:2"].split()
    spans = _clause_spans(en, 0, len(en), min_spans=2)
    flat = [i for a, b in spans for i in range(a, b)]
    assert flat == list(range(len(en))), spans
    assert "Forgiving" in " ".join(en[spans[-1][0]:spans[-1][1]]), spans


def _canon_cues(key, bounds):
    from data.quran_text import load_ayah_texts
    surah, ayah = (int(x) for x in key.split(":"))
    ar = load_ayah_texts()[key].split()
    return [{"surah": surah, "ayah": ayah, "start": float(i), "end": float(i) + 0.8,
             "text_ar": " ".join(ar[a:b]), "text_en": ""} for i, (a, b) in enumerate(bounds)]


def test_repeat_run_english_starts_at_the_phrase_head():
    """A repeated passage re-shows the same phrase — from its head, not
    cropped mid-phrase. Measured live: the 59:6 repeat showed "it [in an
    expedition] any horses ..." and the 59:5 repeat "of Allah and so He
    would disgrace..." while the reciter was repeating the full phrase."""
    from backend.segmenter import _qud_cue_english
    from data.quran_text import load_ayah_texts, load_english_texts

    cues = _canon_cues("59:6", [(0, 6), (6, 13), (6, 13), (13, 19), (19, 25)])
    _qud_cue_english(cues, load_ayah_texts(), load_english_texts())
    assert cues[2]["text_en"].startswith("you did not spur"), cues[2]["text_en"]
    assert cues[1]["text_en"] == cues[2]["text_en"], (cues[1], cues[2])

    cues = _canon_cues("59:5", [(0, 4), (4, 7), (7, 9), (9, 11), (9, 12), (12, 13)])
    _qud_cue_english(cues, load_ayah_texts(), load_english_texts())
    assert cues[4]["text_en"].startswith("it was by permission"), cues[4]["text_en"]


def test_provider_path_shows_complete_phrases_not_proportional_chunks():
    """The Groq/provider path used to slice English proportionally per cue
    ("It is He who expelled the", "You did not") while QUD showed complete
    phrases. Both paths now run the same final-cue assignment: every cue
    carries the complete English clause its Arabic words belong to
    (2026-12-10 Arabic-anchored model; supersedes exact-stop), no cue ends
    on a dangling function word, and the English never trails a cue's last
    Arabic word by more than 2 gloss words."""
    from backend.segmenter import _ar_to_en_pos, _word_core, segments_from_provider_times
    from data.quran_text import _normalize, load_ayah_texts, load_english_texts, load_word_glosses

    key = "59:11"
    canon = load_ayah_texts()[key].split()
    en_words = load_english_texts()[key].split()
    words, t = [], 0.0
    for w in canon:
        words.append({"text": _normalize(w), "start": round(t, 3),
                      "end": round(t + 0.6, 3)})
        t += 0.9

    class M:
        chain = [(i, 59, 11) for i in range(len(canon))]
        surah = 59

    segs = segments_from_provider_times([M()], words, silence_runs=[],
                                        raw_segs=[(0.0, t)])
    assert segs
    covered: set[int] = set()
    last = -1
    gl = load_word_glosses()[key]
    pos = _ar_to_en_pos(gl, en_words, len(canon)) if gl and len(gl) == len(canon) else None
    ar_cum = 0
    for cue in segs:
        shown = cue["text_en"].split()
        assert shown, cue
        if len(shown) > 1:
            # "...leave with you," is a complete comma-terminated clause,
            # not a dangling ending — punctuation governs the last word.
            w = shown[-1].rstrip("\"'”’)]")
            assert _word_core(shown[-1]) not in _EN_DANGLING or (
                w and w[-1] in ".,;:!?"), cue["text_en"]
        ar_cum += len(cue["text_ar"].split())
        start = next((i for i in range(max(last, 0), len(en_words) - len(shown) + 1)
                      if en_words[i:i + len(shown)] == shown), None)
        assert start is not None, cue["text_en"]
        if pos is not None and ar_cum:
            assert pos[ar_cum - 1] <= start + len(shown) + 2, (
                cue["text_ar"], cue["text_en"], pos[ar_cum - 1])
        last = start
        covered.update(range(start, start + len(shown)))
    assert covered == set(range(len(en_words))), (covered, en_words)


def test_clause_spans_no_dangling_end_and_contiguous():
    en = ("Whatever is in the heavens and whatever is on the earth exalts "
          "Allah, and He is the Exalted in Might, the Wise.").split()
    spans = _clause_spans(en, 0, len(en), min_spans=2)
    # contiguous, ordered, complete coverage of the slice
    flat = [i for a, b in spans for i in range(a, b)]
    assert flat == list(range(len(en))), spans
    for a, b in spans[:-1]:
        last = en[b - 1].strip("[]()\"'“”‘’.,;:!?-").lower()
        assert last not in _EN_DANGLING, (en[b - 1], spans)


def test_openers_carry_their_complete_translation():
    """Regression (Qaf 50 fresh-clip test, 2026-12-10): the isti'adha cues
    showed "I seek refuge" / "in Allah from the accursed Satan." and the
    Bismillah cues lost their English entirely in this pass — phrase-level
    slices cut mid-sentence. Openers now hold their complete translation
    on every cue reciting part of them, whatever surah tag they carry."""
    from backend.segmenter import _qud_cue_english
    from data.quran_text import load_ayah_texts, load_english_texts

    cues = [
        {"surah": 50, "ayah": 0, "start": 0.0, "end": 1.4,
         "text_ar": "أَعُوذُ بِٱللَّهِ", "text_en": ""},
        {"surah": 50, "ayah": 0, "start": 1.5, "end": 5.4,
         "text_ar": "مِنَ ٱلشَّيْطَٰنِ ٱلرَّجِيمِ", "text_en": ""},
        {"surah": 50, "ayah": 1, "start": 7.7, "end": 10.7,
         "text_ar": "بِسۡمِ ٱللَّهِ ٱلرَّحۡمَٰنِ", "text_en": ""},
        {"surah": 50, "ayah": 1, "start": 10.7, "end": 12.7,
         "text_ar": "ٱلرَّحِيمِ", "text_en": ""},
    ]
    _qud_cue_english(cues, load_ayah_texts(), load_english_texts())
    assert cues[0]["text_en"] == cues[1]["text_en"] == \
        "I seek refuge in Allah from the accursed Satan.", cues
    assert cues[2]["text_en"] == cues[3]["text_en"] == \
        "In the name of Allah, the Entirely Merciful, the Especially Merciful.", cues


def test_clause_spans_never_end_on_a_standalone_dash():
    """Regression (Waqi'ah fresh clip): spans ended "...companions of the
    left -" — Sahih's clause dash as the last on-screen token reads cut
    off. Spans now accumulate past the dash within the ayah."""
    from data.quran_text import load_english_texts
    for key in ("56:41", "56:9", "56:27"):
        en = load_english_texts()[key].split()
        spans = _clause_spans(en, 0, len(en), min_spans=2)
        for a, b in spans:
            assert not (set(en[b - 1]) <= {"-", "\u2013", "\u2014"} and b < len(en)), (key, spans)
        flat = [i for a, b in spans for i in range(a, b)]
        assert flat == list(range(len(en))), (key, spans)


def test_clean_cue_en_drops_trailing_debris():
    """Trailing quote tokens (68:28), a trailing dash, and a helper-only
    bracket gloss with no terminal punctuation (56:38 "[who are]") are
    display debris; content brackets with punctuation are kept."""
    from backend.segmenter import _clean_cue_en
    assert _clean_cue_en("Why do you not exalt [Allah]? ' \"".split()) == \
        "Why do you not exalt [Allah]?"
    assert _clean_cue_en("And the companions of the left -".split()) == \
        "And the companions of the left"
    assert _clean_cue_en("For the companions of the right [who are]".split()) == \
        "For the companions of the right"
    assert _clean_cue_en("prepared [to record].".split()) == "prepared [to record]."
    assert _clean_cue_en("observer prepared [to record]".split()) == \
        "observer prepared [to record]"


def test_clause_spans_keep_short_quoted_sentence_whole():
    """Regression (Fajr 89:24): the quoted sentence after "He will say,"
    was split at its comma, leaving `"Oh,` as a fragment on screen. A
    short quoted sentence stays one clause and both cues show it whole."""
    from backend.segmenter import _qud_cue_english
    from data.quran_text import load_ayah_texts, load_english_texts

    texts_ar, texts_en = load_ayah_texts(), load_english_texts()
    en = texts_en["89:24"].split()
    spans = _clause_spans(en, 0, len(en), min_spans=2)
    assert spans == [(0, len(en))], spans
    cues = _canon_cues("89:24", [(0, 3), (3, 4)])
    _qud_cue_english(cues, texts_ar, texts_en)
    whole = 'He will say, "Oh, I wish I had sent ahead [some good] for my life."'
    assert all(c["text_en"] == whole for c in cues), cues


def test_first_cue_of_repeat_lump_shows_its_earlier_clauses():
    """Regression (Qaf 50:45, Anbiya 21:87/21:88, Hajj 22:31 repeat lumps):
    a fast repeat read several clauses in one cue (`_assign_spans_to_cues`
    anchors on the LAST word's clause), so the first clause's translation
    vanished. The first cue of a run displays the union of every clause
    from its first Arabic word's clause through its assigned end; later
    cues keep their own clause and never step backwards."""
    from backend.segmenter import _qud_cue_english
    from data.quran_text import load_ayah_texts, load_english_texts

    texts_ar, texts_en = load_ayah_texts(), load_english_texts()

    # 50:45 repeat lump AR[1:8] crosses the first two clauses.
    cues = _canon_cues("50:45", [(0, 1), (1, 4), (4, 7), (7, 8), (1, 8),
                                 (8, 9), (9, 10), (10, 13)])
    _qud_cue_english(cues, texts_ar, texts_en)
    assert cues[4]["text_en"] == (
        "most knowing of what they say, and you are not over them a tyrant."
    ), cues[4]["text_en"]
    # non-first cues keep a single clause, never the union
    assert cues[2]["text_en"] == "and you are not over them a tyrant."
    assert cues[3]["text_en"] == "and you are not over them a tyrant."
    assert cues[5]["text_en"] == (
        "But remind by the Qur'an whoever fears My threat."
    )

    # 21:87 repeat lump AR[0:11] crosses three clauses.
    cues = _canon_cues("21:87", [(0, 5), (5, 8), (8, 10), (10, 11), (0, 11),
                                 (11, 14), (14, 17), (17, 19), (19, 22),
                                 (22, 23)])
    _qud_cue_english(cues, texts_ar, texts_en)
    assert cues[4]["text_en"] == (
        "And [mention] the man of the fish, when he went off in anger and "
        "thought that We would not decree [anything] upon him. And he called "
        "out within the darknesses,"
    ), cues[4]["text_en"]
    assert cues[5]["text_en"] == '"There is no deity except You;', cues[5]
    assert cues[7]["text_en"] == (
        'exalted are You. Indeed, I have been of the wrongdoers."'
    ), cues[7]

    # 22:31 repeat lump AR[0:12] crosses both clauses; the next cue drops
    # the first clause again instead of repeating the union.
    cues = _canon_cues("22:31", [(0, 1), (1, 4), (4, 5), (5, 6), (6, 9),
                                 (9, 11), (11, 12), (0, 12), (12, 15),
                                 (15, 18), (18, 21)])
    _qud_cue_english(cues, texts_ar, texts_en)
    assert cues[7]["text_en"] == (
        "Inclining [only] to Allah, not associating [anything] with Him. And "
        "he who associates with Allah - it is as though he had fallen from "
        "the sky and was snatched by the birds or the wind carried him down "
        "into a remote place."
    ), cues[7]["text_en"]
    assert cues[8]["text_en"].startswith("And he who associates with Allah")
    assert "Inclining" not in cues[8]["text_en"], cues[8]["text_en"]

    # 21:88 repeat lump AR[2:6] picks up the tail clause it crosses.
    cues = _canon_cues("21:88", [(0, 2), (2, 3), (3, 6), (2, 6), (6, 8)])
    _qud_cue_english(cues, texts_ar, texts_en)
    assert cues[3]["text_en"].endswith(
        "saved him from the distress. And thus do We save the believers."
    ), cues[3]["text_en"]


def test_cue_display_ranges_unions_only_first_cue_and_stays_monotone():
    from backend.segmenter import _cue_display_ranges

    spans = [(0, 4), (4, 8), (8, 12), (12, 16)]
    items = [("c0", 0, 10), ("c1", 10, 12), ("c2", 12, 14)]
    assign = [2, 2, 3]
    ar_en_pos = [1, 5, 9, 10, 11, 12, 13, 14]
    rngs = _cue_display_ranges(items, spans, assign, ar_en_pos, 0, 16)
    assert rngs == [(0, 2), (2, 2), (3, 3)], rngs
    # A later cue can never be dragged back before the previous display's
    # end, even when its assigned span is earlier.
    rngs = _cue_display_ranges(items, spans, [2, 1, 3], ar_en_pos, 0, 16)
    assert rngs == [(0, 2), (2, 2), (3, 3)], rngs
    # When the first Arabic word sits in the assigned span there is no union.
    rngs = _cue_display_ranges(items, spans, assign, [9, 10, 11, 12] * 2, 0, 16)
    assert rngs == [(2, 2), (2, 2), (3, 3)], rngs


def test_absorb_join_separates_carried_phrase_with_dash():
    """A squeezed cue's English carried into the next cue joins with an em
    dash when the carried phrase has no terminal punctuation the next
    capitalised phrase would crash into ("...poured out And fruit")."""
    from backend.segmenter import apply_sync_padding
    segs = [
        {"surah": 56, "ayah": 31, "start": 0.0, "end": 2.0,
         "text_ar": "وَمَاءٍ مَّسْكُوبٍ", "text_en": "And water poured out"},
        {"surah": 56, "ayah": 32, "start": 0.0, "end": 2.0,
         "text_ar": "وَفَاكِهَةٍ كَثِيرَةٍ", "text_en": "And fruit, abundant,"},
    ]
    out = apply_sync_padding([dict(s) for s in segs], silence_runs=[])
    assert len(out) == 1, out
    assert out[0]["text_en"] == "And water poured out \u2014 And fruit, abundant,", out
