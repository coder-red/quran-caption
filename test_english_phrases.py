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
    carries English, and each cue's English stops at the translation of
    its last recited Arabic word (exact-stop partition)."""
    from backend.segmenter import _ar_to_en_pos, segments_from_provider_times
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
    en_end = ar_cum = 0
    for cue in segs:
        shown = cue["text_en"].split()
        assert shown, cue
        en_end += len(shown)
        ar_cum += len(cue["text_ar"].split())
        if pos is not None and ar_cum:
            assert abs(en_end - (pos[ar_cum - 1] + 1)) <= 2, (
                cue["text_ar"], cue["text_en"])
        start = next((i for i in range(last, len(en_words) - len(shown) + 1)
                      if en_words[i:i + len(shown)] == shown), None)
        assert start is not None, cue["text_en"]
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
