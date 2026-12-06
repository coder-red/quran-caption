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
    # prefer a fresh phrase: after "Scripture", before "from their homes"
    assert CLAUSE_59_2[cut].lower() in {"from", "and", "who", "that", "which"} or \
        CLAUSE_59_2[cut - 1].lower() == "scripture"


def test_split_span_avoids_dangling_and_open_bracket():
    words = ("[the decree of] Allah came upon them from where they had not "
             "expected and He cast terror into their hearts").split()
    cut = _split_span(words, 0, len(words))
    assert cut is not None
    prev = words[cut - 1].strip("[]()\"'“”‘’.,;:!?-").lower()
    assert prev not in _EN_DANGLING and prev not in _EN_LIGHT
    assert sum(w.count("[") - w.count("]") for w in words[:cut]) == 0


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
