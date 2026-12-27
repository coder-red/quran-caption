from bisect import bisect_left, bisect_right
from collections import Counter

from rapidfuzz import fuzz

from data.quran_text import (
    load_ayah_texts, load_english_texts, load_word_glosses,
    _normalize, _normalize_std)


LEAD_IN = 0.02
LEAD_OUT = 0.06
MIN_GAP = 0.05
MIN_DUR = 0.5

# Reciters pause between breath phrases (waqf) mid-ayah. When a TRUE silence
# (measured from the audio via VAD — backend.vad.silence_runs_from_segments,
# NOT from Whisper word-gap math, which drifts 200-500ms) >= SILENCE_SPLIT
# sits between two words, the caption for that ayah is cut into separate
# phrases so text disappears during the pause and reappears where the reciter
# resumes. Madd (elongation) is voiced, so VAD never reports it as silence
# and it can never fake a pause; only real breath silences split (>= 0.4s —
# shorter inter-word dips are articulation, not pauses).
# PAUSE_GAP is the conservative fallback threshold used ONLY when no silence
# runs are available (tests, callers without VAD data): whisper gaps are
# unreliable evidence, so they must clear a higher bar to split.
SILENCE_SPLIT = 0.4
PAUSE_GAP = 1.0
# Minimum VAD gap that counts as a real breath when a wordless stretch is
# bridged (_close_wordless_holes). Matches silence_runs_from_segments'
# min_silence: shorter dips are articulation and may stay captioned.
BREATH_MIN = 0.25
MIN_PHRASE_WORDS = 3
MIN_PHRASE_DUR = 1.2
# Max disagreement (seconds) between a provider word edge and the VAD speech
# edge it is snapped to in _vad_clamp_bounds. Beyond this the word/segment
# association is dubious (neighbor phrase's speech) and the word stamp stands.
VAD_CLAMP_TOL = 0.6
# Wider tolerance (seconds) applied when the word edge sits INSIDE a VAD
# speech segment (containing case). Same-segment means continuous voicing
# with no silence between the VAD edge and the word, so the edge is almost
# certainly the phrase's true edge: a first word misheard by ASR (caption
# would start ~1 word late) or a madd elongation Whisper cut early (caption
# would vanish while the reciter still holds the vowel). Still bounded —
# in continuous recitation a phrase sits mid-segment with the edge far away,
# and then the stamp correctly stands (plus apply_sync_padding clamps any
# residual overlap with the next phrase).
VAD_EDGE_SNAP = 1.5
_EN_BREAK_CHARS = set(".;!?،،:,")

# Madd (elongation) tail hold — idea stolen from qurani.io's quran-timing-helper
# (--madd-fix): a reciter holding a madd vowel for seconds while the provider
# stamps the word end early leaves the caption dropping mid-vowel.
# _vad_clamp_bounds already recovers holds <= VAD_EDGE_SNAP, but ONLY when the
# VAD segment offset sits that close; in continuous recitation the speech
# segment runs on for ayahs and the early stamp stands. Madd is voiced, so the
# fix extends a madd-word phrase end into CONTINUING voicing (the same raw VAD
# segment still covers the edge), stopped by real silence, the next phrase, or
# the cap below — never into a pause, never overlapping. Mid-verse cap 1.8s,
# verse-final cap 3.5s (mujawwad holds; murattal rarely exceeds 1s).
MADD_MID_EXTEND = 1.8
MADD_FINAL_EXTEND = 3.5
# Explicit Uthmani madd marks: maddah-above U+0653, superscript alef U+0670
# (very common in Uthmani: الرحمن, الصراط, يايها...).
_MADD_MARKS = {"\u0653", "\u0670"}
# Long-vowel letters that can carry a held madd (broad check, qurani "broad"
# mode): plain + wasla/maddah/hamza alef forms, waw, ya.
_MADD_VOWELS = {"\u0627", "\u0671", "\u0622", "\u0623", "\u0625",
                "\u0648", "\u064a"}

# Uthmani orthography writes some long-a words with a superscript alif
# (U+0670, e.g. ٱلشَّيْطَٰنِ) that _normalize strips but ASR reads back as a
# real alif (الشيطان). _opener_matches @checks BOTH spellings: canon is the
# Uthmani-stripped form while the ASR form carries the extra alif — and the
# reverse also happens (ASR dropping the alif like الرحمن/الرحمان).
BISMILLAH_WORDS = _normalize("بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ").split()
TAKBIR_WORDS = _normalize("ٱللَّهُ أَكْبَرُ").split()
ISTIADHA_WORDS = _normalize("أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَٰنِ ٱلرَّجِيمِ").split()

_OPENER_RAW: dict[str, str] = {
    "bismillah": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
    "takbir": "ٱللَّهُ أَكْبَرُ",
    "istiadha": "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَٰنِ ٱلرَّجِيمِ",
}
# The "plain-alif" reading of each opener's canon words (U+0670 -> U+0627).
_STD_WORDS: dict[str, list[str]] = {
    kind: _normalize_std(raw).split() for kind, raw in _OPENER_RAW.items()
}

OPENERS: list[tuple[str, list[str], str, str]] = [
    ("bismillah", BISMILLAH_WORDS, _OPENER_RAW["bismillah"],
     "In the name of Allah, the Entirely Merciful, the Especially Merciful."),
    ("takbir", TAKBIR_WORDS, _OPENER_RAW["takbir"], "Allah is the Greatest."),
    ("istiadha", ISTIADHA_WORDS, _OPENER_RAW["istiadha"],
     "I seek refuge in Allah from the accursed Satan."),
]

BISMILLAH_AYAH = "1:1"

# Word-tracked cues. An ayah caption that sits still while the reciter reads
# through it (measured on the 8-min Al-Hashr clip: median cue 10.2s, longest
# 29.2s) is what makes a frame-accurate caption still FEEL out of sync — the
# text on screen has words in it the voice has not reached yet. Each phrase is
# therefore cut into short cues at the provider's own word timestamps: at most
# WORD_CUE_WORDS canon words, or at a WORD_CUE_GAP articulation break,
# whichever comes first. Cue text comes from the same canon span
# _phrase_split resolved for the phrase, so nothing is lost, repeated or
# reordered. No duration cap: a long madd hold must KEEP its word on screen.
WORD_CUE_WORDS = 3
WORD_CUE_GAP = 0.25


def snap_words_to_silence(
    words: list[dict], runs: list[tuple[float, float]], tol: float = 0.4
) -> list[dict]:
    """Snap Whisper word boundaries to real silence edges (stable-ts /
    whisper-sync style). Whisper's timestamp head drifts 200-500ms and bleeds
    word ends into silence — a word whose end falls right before a silence run
    is moved to the run's start, and a word whose start falls right after a
    run is moved to the run's end. Boundaries that don't touch a silence edge
    are left alone (snapping only ever pulls a bled boundary back to the
    edge, never stretches audio).

    A word whose stamped span fully CONTAINS a real breath pause (>=
    SILENCE_SPLIT of true silence strictly inside the word) is mis-stamped:
    no single word contains a breath. Its end is truncated to the pause start
    (reciters pause AFTER words, so the utterance belongs before the breath).
    Without this, the caption would ride straight through the pause and no
    phrase split could fire (both neighbors sit outside the run). Madd is
    voiced, so VAD never reports a run inside it — this only bites on
    drifted stamps.

    Finally, any word still covering a pause MIDPOINT (drifted stamp
    straddling the breath) is shrunk away from the midpoint: a word centered
    before it is truncated to the pause start, one centered after is pushed
    to the pause end (ties go before — reciters pause after words). The word
    may collapse to zero length; its text still captions via the canon slice,
    but it can no longer hold the overlay up mid-pause. Returns new word
    dicts (input untouched)."""
    if not runs:
        return words
    out = []
    for w in words:
        w = dict(w)
        s, e = float(w["start"]), float(w["end"])
        for rs, re in runs:
            if rs > e + tol or re < s - tol:
                continue
            if abs(e - rs) <= tol:
                e = min(e, rs)
            if abs(s - re) <= tol:
                s = max(s, re)
            # epsilon: float jitter (1.2-1.0 = 0.1999...) must not flip the
            # exact-boundary comparison
            if re - rs >= SILENCE_SPLIT - 1e-9 and rs - s >= 0.2 - 1e-9 and e > rs:
                e = min(e, rs)
        if e < s:
            e = s
        w["start"] = round(s, 3)
        w["end"] = round(e, 3)
        out.append(w)
    # Midpoint pass: no word may cover the middle of a real breath pause.
    big = [(rs, re) for rs, re in runs if re - rs >= SILENCE_SPLIT - 1e-9]
    for w in out:
        s, e = float(w["start"]), float(w["end"])
        for rs, re in big:
            mid = (rs + re) / 2
            if not (s < mid < e):
                continue
            if (s + e) / 2 <= mid:
                e = min(e, rs)
                if e < s:
                    e = s
            else:
                s = max(s, re)
                if s > e:
                    s = e
            w["start"] = round(s, 3)
            w["end"] = round(e, 3)
    return out


def _has_madd(raw_word: str) -> bool:
    """True when a RAW Uthmani word can carry a held elongation: an explicit
    madd mark (maddah U+0653, superscript alef U+0670) or a long-vowel letter
    (the usual verse-final madd-عارض landing spot: نستعين، الرحيم). Raw text
    only — _normalize strips every one of these marks, so this must run on
    seg["text_ar"] (which is raw Uthmani), never on normalized text."""
    if not raw_word:
        return False
    for ch in raw_word:
        if ch in _MADD_MARKS or ch in _MADD_VOWELS:
            return True
    return False


def _madd_extend(end: float, raw_word: str, verse_final: bool,
                 silence_runs: list | None,
                 raw_segs: list[tuple[float, float]],
                 cap_next: float) -> float:
    """Hold a caption over a madd elongation the provider cut early. Extends
    end into continuing VOICING only: the same raw VAD segment must still
    cover end (madd is voiced — a segment edge here means voicing stopped and
    there is nothing to hold). Stops at the first real silence, at the VAD
    segment offset, at cap_next (next phrase start - MIN_GAP), or after
    MADD_FINAL_EXTEND (verse-final phrase) / MADD_MID_EXTEND. Returns end
    unchanged when the last word carries no madd evidence. Rounded."""
    if not raw_segs or not _has_madd(raw_word):
        return end
    covers = [re for rs, re in raw_segs if rs <= end <= re]
    if not covers:
        return end
    limit = min(end + (MADD_FINAL_EXTEND if verse_final else MADD_MID_EXTEND),
                max(covers), cap_next)
    if silence_runs:
        for rs, re in silence_runs:
            if rs > end - 0.03 and rs < limit:
                limit = min(limit, rs)
    return round(max(end, limit), 3)


def _vad_clamp_bounds(
    start: float, end: float,
    first: dict, last: dict,
    raw_segs: list[tuple[float, float]],
) -> tuple[float, float]:
    """Snap a phrase's word-derived (start, end) to real speech edges: the
    overlapping raw-VAD segment's onset/offset. Provider word stamps are
    ±200-500ms noisy in both directions while Silero onsets/offsets sit
    within tens of ms of true voicing, so the VAD edge wins.

    Two tolerances: a word edge sitting INSIDE a speech segment snaps to
    that segment's edge up to VAD_EDGE_SNAP (same-segment = continuous
    voicing, no silence between — recovers a misheard first word that would
    otherwise start the caption ~1 word late, and holds a madd elongation
    Whisper cut early instead of dropping the caption mid-vowel). A word
    edge in silence falls back to the nearest neighbor edge within the
    stricter VAD_CLAMP_TOL (bigger gaps mean the word belongs to a
    neighboring phrase and the stamp is kept). Returns rounded bounds."""
    try:
        containing_start = [rs for rs, re in raw_segs
                            if rs <= first["start"] <= re]
        if containing_start:
            cand = min(containing_start)
            if abs(cand - start) <= VAD_EDGE_SNAP:
                start = cand
        else:
            upcoming = [rs for rs, re in raw_segs
                        if re >= first["start"] - VAD_CLAMP_TOL
                        and rs <= first["end"]]
            cand = min(upcoming) if upcoming else None
            if cand is not None and abs(cand - start) <= VAD_CLAMP_TOL:
                start = cand
    except (KeyError, TypeError, ValueError):
        pass
    try:
        containing_end = [re for rs, re in raw_segs
                          if rs <= last["end"] <= re]
        if containing_end:
            cand = max(containing_end)
            if abs(cand - end) <= VAD_EDGE_SNAP:
                end = cand
        else:
            preceding = [re for rs, re in raw_segs
                         if rs <= last["end"] + VAD_CLAMP_TOL
                         and re >= last["start"]]
            cand = max(preceding) if preceding else None
            if cand is not None and abs(cand - end) <= VAD_CLAMP_TOL:
                end = cand
    except (KeyError, TypeError, ValueError):
        pass
    return round(start, 3), round(end, 3)


def _trim_texts(text_ar: str, text_en: str,
                off: tuple[int, int] | None) -> tuple[str, str]:
    """Clip display texts to the recited word range (mid-ayah clip cuts).
    Canon words are never reworded — only the unrecited head/tail is cut.
    EN uses the proportional rule (EN word counts differ from AR)."""
    if not off:
        return text_ar, text_en
    ar_words = text_ar.split()
    if not ar_words:
        return text_ar, text_en
    first, last = off
    ar_total = len(ar_words)
    ar = ar_words[first:last]
    en_words = text_en.split()
    if en_words and len(en_words) != ar_total:
        f = round(first * len(en_words) / ar_total)
        l = round(last * len(en_words) / ar_total)
    else:
        f, l = first, last
    if en_words:
        # A clipped translation must not stop mid-phrase; keep the whole
        # clause (comma/period bounded) the recited range sits in.
        f, l = _en_clause_span(en_words, f, l)
        en = en_words[f:l]
    else:
        en = en_words[first:last]
    return " ".join(ar), " ".join(en)


def _silence_between(
    a: dict, b: dict, runs: list[tuple[float, float]], pad: float = 0.12
) -> float:
    """Real audio silence (seconds) separating word a from word b: overlap of
    the silence runs with the [a.end, b.start] region, padded slightly so a
    run that ends 50ms into a word's tail still counts (silence edges are
    frame-quantized)."""
    lo = float(a["end"]) - pad
    hi = float(b["start"]) + pad
    total = 0.0
    for rs, re in runs:
        if re <= lo or rs >= hi:
            continue
        total += min(re, hi) - max(rs, lo)
    return total


def _canon_forms(raw: str) -> set[str]:
    """Normalized lookup forms of one canon word. A vocative compound
    (يَـٰٓأَيُّهَا = يَا أَيُّهَا) is ONE canon word but TWO ASR tokens, so the
    split forms are registered too — otherwise the ASR's "يا"/"أيها" matches
    neither the ayah they open nor its predecessor."""
    n = _normalize(raw)
    forms = {n, _normalize_std(raw)}
    if "\u0670" in raw and n.startswith("يا") and len(n) > 3:
        forms.add("يا")
        forms.add("ا" + n[2:])
    return forms


def _map_words_to_canon(ws: list[dict], text_ar: str) -> list[int | None] | None:
    """Map ASR words to their canon words inside one ayah's text.

    Returns one entry per ASR word: the index of the canon word it recites, or
    None when the word could not be matched. Used to cut the DISPLAY text of a
    breath phrase at the exact words being recited instead of by proportional
    word counts: a reciter who REPEATS a passage makes the word count longer
    than the canon ayah, so proportional slicing shifts every later phrase's
    text ahead of the voice (measured on 59:15: caption read "ذاقوا وبال"
    while the reciter was saying "كمثل الذين من قبلهم").

    Matching is forward-preferring but allows a jump BACK (a repeat), and
    falls back to a fuzzy window around the expected position for misheard
    words. Returns None when the ayah text is empty."""
    canon = text_ar.split()
    if not canon or not ws:
        return None
    lookup: dict[str, list[int]] = {}
    for i, raw in enumerate(canon):
        for v in _canon_forms(raw):
            lookup.setdefault(v, []).append(i)
    # per-index comparable form for the fuzzy fallback
    uth = [_normalize(w) for w in canon]
    std = [_normalize_std(w) for w in canon]

    out: list[int | None] = []
    pos = 0
    for w in ws:
        t = _normalize(w.get("text") or "")
        if not t:
            out.append(None)
            continue
        cands = lookup.get(t)
        if cands:
            # nearest canon occurrence; forward wins a tie (normal recitation
            # advances word by word, a repeat jumps back).
            j = min(cands, key=lambda c: (abs(c - pos), c < pos))
            out.append(j)
            pos = j + 1
            continue
        # fuzzy window around where the next word should be
        lo = max(0, pos - 10)
        hi = min(len(canon), pos + 10)
        best, best_score = None, 0.0
        for j in range(lo, hi):
            score = max(fuzz.ratio(t, uth[j]), fuzz.ratio(t, std[j]))
            if score > best_score:
                best, best_score = j, score
        if best is not None and best_score >= 78:
            out.append(best)
            pos = best + 1
        else:
            out.append(None)
    return out


def _phrase_split(seg: dict, words: list[dict], silence_runs: list | None = None,
                  raw_segs: list[tuple[float, float]] | None = None,
                  canon_pos: list[int | None] | None = None,
                  trust_times: bool = False) -> list[dict]:
    """Split one ayah segment into breath-phrase segments at REAL pauses
    (inter-word silences >= SILENCE_SPLIT measured from the audio), so the
    caption vanishes while the reciter breathes and resumes where they resume.

    words: chronological word timestamps {"start", "end"} for this ayah
    (they may carry "text"; unused here). silence_runs: (start, end) silence
    regions from backend.vad.silence_runs — the pause ground truth. An empty
    list means the audio is truly continuous (VAD found no pause), so nothing
    splits; only None (no audio data, e.g. tests) falls back to the Whisper
    word gap as weak evidence. Canon text is re-sliced to each phrase by
    word-count proportion (recitation order == text order); English is cut
    into contiguous natural chunks (punctuation when near, otherwise before a
    function word) so a phrase never ends on a dangling "the"/"of"/"and".
    canon_pos (provider path) replaces
    the proportional cut with the exact canon span each phrase recites, so a
    REPEATED passage cannot shift the text ahead of the voice. raw_segs: raw
    (unmerged) VAD speech segments — when given (provider path), each
    phrase's word-derived bounds are VAD-clamped to real speech edges
    (provider word stamps are ±200-500ms noisy; the local forced-align path
    skips this because wav2vec2 times are already frame-accurate).

    Audio-evidenced cuts are ALWAYS kept — even a 1-word phrase before a real
    breath shows briefly then blanks, and never bridges the pause. Tiny-phrase
    merging applies to the fallback path only (fake whisper gaps must not
    shatter captions). With raw_segs, a phrase ending in a madd word is HELD
    past an early provider cut into continuing voicing (_madd_extend) so the
    caption survives long mujawwad elongations instead of vanishing mid-vowel.
    trust_times: the word stamps are already phoneme-accurate (QUD aligner) and
    include the madd — skip the VAD clamp and the madd hold, which could
    otherwise pull a cue back onto a previous held elongation.

    Returns [seg] unchanged when there is no pause to split on."""
    if len(words) < 2:
        return [seg]
    ws = sorted(words, key=lambda w: float(w["start"]))
    if silence_runs is not None:
        gaps = [
            _silence_between(ws[i], ws[i + 1], silence_runs)
            for i in range(len(ws) - 1)
        ]
        thr = SILENCE_SPLIT
    else:
        # No audio-truth data: fall back to the raw word gap, but clear a
        # HIGHER bar — whisper stamps drift and fake gaps, so only large ones
        # are trusted to split.
        gaps = [float(ws[i + 1]["start"]) - float(ws[i]["end"]) for i in range(len(ws) - 1)]
        thr = PAUSE_GAP
    # epsilon: float subtraction jitter (e.g. 1.95-1.35 = 0.5999...) must not
    # flip the exact-boundary comparison
    cuts = [i + 1 for i, g in enumerate(gaps) if g >= thr - 1e-9]
    if not cuts:
        if raw_segs:
            s, e = float(seg["start"]), float(seg["end"])
            if not trust_times:
                s, e = _vad_clamp_bounds(
                    seg["start"], seg["end"], ws[0], ws[-1], raw_segs)
                # Single-phrase ayah (the common verse-final madd case): hold a
                # madd tail the provider cut early. verse_final: one region covers
                # the whole segment, whose text is the full canon ayah here.
                raw_tail = (seg.get("text_ar") or "").split()
                e = _madd_extend(e, raw_tail[-1] if raw_tail else "",
                                 True, silence_runs, raw_segs, float("inf"))
            # _ws keeps this phrase's OWN words for the word-cue pass: a madd
            # hold can push the phrase end past the next ayah's first word, and
            # time-window membership would then pull that foreign word in.
            seg = dict(seg, start=s, end=e, _ws=ws)
        return [seg]

    # Regions between cuts.
    regions: list[list[int]] = []
    lo = 0
    for c in cuts + [len(ws)]:
        regions.append([lo, c - 1])
        lo = c

    # Merge too-small regions (few words or short) into their neighbors —
    # FALLBACK PATH ONLY. A region that fails the threshold is absorbed by
    # the previous one, or the next one when it is leading (so one-word
    # "يا أيها" whisper-gap tails don't flash a caption and nothing is
    # dropped at the start). With audio truth every measured pause is a real
    # breath, so small regions stay split and the caption blanks on time.
    def small(r: list[int]) -> bool:
        wc = r[1] - r[0] + 1
        dur = float(ws[r[1]]["end"]) - float(ws[r[0]]["start"])
        # epsilon: float subtraction jitter (e.g. 3.3-2.9 = 0.3999...) must
        # not flip the exact-boundary comparison
        return wc < MIN_PHRASE_WORDS or dur < MIN_PHRASE_DUR - 1e-6

    if silence_runs is None:
        i = 0
        while i < len(regions):
            if not small(regions[i]):
                i += 1
                continue
            if i > 0:  # absorb into previous
                regions[i - 1][1] = regions[i][1]
                del regions[i]
            elif i + 1 < len(regions):  # fold leading into next
                regions[i + 1][0] = regions[i][0]
                del regions[i]
            else:  # only region -> nothing to split
                return [seg]
    if len(regions) <= 1:
        return [seg]

    text_ar = seg.get("text_ar") or ""
    text_en = seg.get("text_en") or ""
    ar_words = text_ar.split()
    en_words = text_en.split()
    total = len(ws)
    n_ar, n_en = len(ar_words), len(en_words)

    def cut(seq_len: int, hi: int) -> int:
        k = int(seq_len * (hi + 1) / total)
        return max(0, min(seq_len, k))

    # English phrase text: contiguous natural chunks, one per phrase, sized by
    # the Arabic word count of the phrase it translates. Every translation
    # word is shown exactly once and each phrase advances through the sentence
    # (clause-complete slices repeated a long sentence over several phrases).
    en_regions: list[tuple[int, int]] | None = None
    if n_en:
        en_regions = _en_chunks(en_words, [hi - lo + 1 for lo, hi in regions])

    # Repeat-proof text spans: cut each phrase's display text at the canon
    # words it actually recites. A repeated passage makes the ASR word count
    # exceed the canon word count, so proportional cutting shifts every later
    # phrase's text ahead of the voice. Only used when EVERY phrase has at
    # least one recognised word — otherwise proportional stays the safe
    # default (a misheard phrase must never blank a language).
    n_regions = len(regions)
    spans: list[tuple[int, int]] | None = None
    if canon_pos and len(canon_pos) == total and n_ar:
        per: list[tuple[int, int]] = []
        for idx, (lo, hi) in enumerate(regions):
            got = [p for p in canon_pos[lo:hi + 1] if p is not None]
            if not got:
                per = []
                break
            m0, m1 = min(got), max(got)
            if idx == 0 and m0 <= 2:
                m0 = 0                 # recover a misheard head (not a mid-ayah clip)
            if idx == n_regions - 1 and (n_ar - 1 - m1) <= 2:
                m1 = n_ar - 1          # recover a misheard tail (not a repeated ending)
            per.append((m0, m1 + 1))
        if per:
            # A phrase must begin where its predecessor ended: a canon word
            # the ASR misheard between two phrases maps to no word, so
            # min(got) would step past it and the word would never be shown
            # (measured: 59:14 lost جُدُرِۭۚ between two breath phrases).
            fixed, prev_end = [], 0
            for a, b in per:
                fixed.append((min(a, prev_end), b))
                prev_end = b
            spans = fixed

    out = []
    prev_b_ar = 0
    for idx, (lo, hi) in enumerate(regions):
        last = idx == n_regions - 1
        if spans is not None:
            a_ar, b_ar = spans[idx]
            prev_b_ar = b_ar
        else:
            regions_left = n_regions - idx - 1
            if last:
                # Last phrase takes EVERYTHING left in Arabic, so the tail of
                # the ayah can never lose its text (this was the "English did
                # not show" bug: the final 1-2 Arabic words were emitted with
                # an empty English slice because the proportional EN cut had
                # already been consumed by the previous phrase).
                b_ar = n_ar
            else:
                b_ar = min(cut(n_ar, hi), n_ar - regions_left)
            a_ar = prev_b_ar
            # Never emit a phrase with a language it still has words for.
            if n_ar and b_ar <= a_ar:
                b_ar = min(a_ar + 1, n_ar)
            prev_b_ar = b_ar
        if en_regions:
            a_en, b_en = _chunk_at(en_regions, idx, n_regions)
        else:
            a_en = b_en = 0
        phrase = dict(seg)
        pstart = round(float(ws[lo]["start"]), 3)
        pend = round(float(ws[hi]["end"]), 3)
        if raw_segs and not trust_times:
            pstart, pend = _vad_clamp_bounds(
                pstart, pend, ws[lo], ws[hi], raw_segs)
            # Hold a madd tail the provider cut early (mid-verse cap, bigger
            # verse-final cap). Capped at the next phrase's start so regions
            # never overlap here either (apply_sync_padding re-enforces).
            cap_next = (float(ws[regions[idx + 1][0]]["start"]) - MIN_GAP
                        if not last else float("inf"))
            pend = _madd_extend(pend, ar_words[b_ar - 1] if b_ar else "",
                               last, silence_runs, raw_segs, cap_next)
        phrase.update({
            "start": pstart,
            "end": pend,
            "text_ar": " ".join(ar_words[a_ar:b_ar]).strip(),
            "text_en": " ".join(en_words[a_en:b_en]).strip(),
        })
        if raw_segs:
            phrase["_ws"] = [ws[i] for i in range(lo, hi + 1)]
        out.append(phrase)
    return out


def _ends_clause(word: str) -> bool:
    w = (word or "").rstrip("\"'”’)]")
    if not w:
        return False
    if w[-1] in _EN_BREAK_CHARS:
        return True
    # A standalone dash separates clauses in this translation (701 ayahs:
    # "... from the people of the towns - it is for Allah ...").
    return set(w) <= {"-", "\u2013", "\u2014"}


# Words a caption must never END on: the screen would read as cut off
# ("It is He who expelled the", "but [the decree of]", "Allah came and").
_EN_DANGLING = set(
    "a an the of to in on at by for from with into onto upon among between "
    "through during without within about against over under above below as "
    "except besides regarding concerning despite toward towards along across "
    "beyond throughout unless "
    "than and or nor but so yet who whom whose which that what when where "
    "while because if though although since until its his her their our your "
    "my this these those there here he she it they we you i him them us me "
    "one every each any some such no".split()
)
# Copulas/auxiliaries: weak endings, used only when nothing better is near.
_EN_LIGHT = set(
    "is are was were be been being am has have had will would shall should "
    "can could may might must do does did not".split()
)
# Words that read naturally at the START of a caption chunk.
_EN_OPENERS = set(
    "and but so then because when while who which that for from among at in "
    "with on to of by as if".split()
)


def _en_chunk_cost(en_words: list[str], b: int, raw: float,
                   start: int = 0) -> float:
    """Cost of ending an English chunk after word b-1 (0 < b < n)."""
    prev = (en_words[b - 1] or "").strip("[]()\"'“”‘’").lower()
    cost = abs(b - raw) * 6.0
    if _ends_clause(en_words[b - 1]):
        cost -= 9.0
    if prev in _EN_DANGLING:
        cost += 100.0
    elif prev in _EN_LIGHT:
        cost += 6.0
    nxt = (en_words[b] or "").strip("[]()\"'“”‘’").lower()
    if nxt in _EN_OPENERS:
        cost -= 3.0
    if b - start < 2:      # a one-word chunk ("came") reads as a glitch
        cost += 7.0
    if len(en_words) - b < 2:
        cost += 4.0
    depth = sum(w.count("[") - w.count("]") for w in en_words[:b])
    if depth:      # "[the decree of]" is one unit — never cut inside it
        cost += 1000.0
    return cost


def _en_chunks(en_words: list[str],
               weights: list[int]) -> list[tuple[int, int]]:
    """Split English words into contiguous chunks, one per weight.

    weights are the Arabic word counts of the cues/phrases the chunks are
    shown by, so the translation advances with the recitation instead of
    holding one long clause over several cues. Each cut lands at a natural
    boundary: punctuation when one is near, otherwise right before a function
    word, so no chunk ends on a dangling "the"/"of"/"and". Chunks are
    contiguous and complete (the last one takes the tail), so every English
    word is shown exactly once. len(weights) > len(en_words) (a one-word
    translation over several cues) returns one chunk per word; the caller
    repeats the nearest chunk."""
    n = len(en_words)
    k = len(weights)
    if not n or not k:
        return []
    if k > n:
        return [(i, i + 1) for i in range(n)]
    ws = [max(1, int(w)) for w in weights]
    total = sum(ws)
    bounds = [0]
    accum = 0
    window = max(3, n // k)
    for i, w in enumerate(ws[:-1]):
        accum += w
        raw = accum * n / total
        lo = max(bounds[-1] + 1, int(raw) - window)
        hi = min(n - (k - 1 - i), int(raw) + window)
        best = None
        for b in range(lo, hi + 1):
            c = _en_chunk_cost(en_words, b, raw, bounds[-1])
            if best is None or c < best[0]:
                best = (c, b)
        if best is None:
            b = max(bounds[-1] + 1, min(int(round(raw)), n - (k - 1 - i)))
        else:
            b = best[1]
        bounds.append(b)
    bounds.append(n)
    chunks = list(zip(bounds, bounds[1:]))
    # A one-word chunk ("came") reads as a glitch on screen: that cue holds the
    # phrase just said instead (the voice is still finishing it). The chunk
    # count stays equal to the cue count so every other cue keeps its slice.
    for i in range(1, len(chunks)):
        a, b = chunks[i]
        if b - a == 1 and chunks[i - 1][1] - chunks[i - 1][0] <= 10:
            chunks[i] = chunks[i - 1]
    return chunks


def _chunk_at(chunks: list[tuple[int, int]],
              i: int, k: int) -> tuple[int, int]:
    """The chunk shown by item i of k when there are fewer chunks than items
    (a short translation over several cues repeats the nearest chunk)."""
    if not chunks:
        return 0, 0
    if len(chunks) == k:
        return chunks[i]
    return chunks[min(len(chunks) - 1, int(i * len(chunks) / k))]


def _en_clause_span(en_words: list[str], a: int, b: int) -> tuple[int, int]:
    """Expand a clipped English range to the whole clause(s) it touches.

    Used when the display text is clipped to a mid-ayah recitation range: an
    English sentence cannot start or stop mid-clause, so a clip edge is pulled
    to the nearest punctuation (comma / semicolon / colon / period / dash)."""
    n = len(en_words)
    if not n:
        return 0, 0
    a = max(0, min(int(a), n - 1))
    b = max(a + 1, min(int(b), n))
    s = a
    while s > 0 and not _ends_clause(en_words[s - 1]):
        s -= 1
    e = b
    while e < n and not _ends_clause(en_words[e - 1]):
        e += 1
    return s, e


def split_segments_at_pauses(
    segments: list[dict], words_by_ayah: dict, silence_runs: list | None = None
) -> list[dict]:
    """Apply phrase splitting to every segment. words_by_ayah: seg key ->
    chronological word timestamps for that ayah. silence_runs: audio-truth
    silence regions (backend.vad.silence_runs); when given, pause evidence
    comes from measured silence instead of Whisper word gaps. Segments
    without entries are kept as-is (e.g. openers with no word times
    available)."""
    out = []
    for seg in segments:
        key = seg.get("surah"), seg.get("ayah")
        words = words_by_ayah.get(key)
        out.extend(_phrase_split(seg, words, silence_runs) if words else [seg])
    return out


def apply_sync_padding(
    segments: list[dict], silence_runs: list | None = None
) -> list[dict]:
    """Final caption timing polish: a tiny lead-in (~30ms) so text is visible
    a hair before the first word, and a short lead-out (~120ms) so the caption
    lingers over the reciter's held final syllable. Enforces non-overlap +
    min duration.

    silence_runs: audio-truth pauses — padding NEVER bleeds into them. A
    caption whose lead-out would spill into a pause is pulled back to the
    pause edge, and one that would pop in mid-pause is pushed to the pause
    end, so text is strictly blank while the reciter breathes. MIN_DUR and
    the raw word end never cover the NEXT caption's onset either: every end
    is capped at the next caption's start − MIN_GAP first, so a forced
    minimum duration can delay nothing — it only fills silence-free room
    that is actually free. Without the cap, a 0.5s minimum on a crowded
    phrase punched past the next onset and the next caption was pushed late
    (appears after the voice) and squeezed to a flash/zero-length cue the
    live player can never display (`t < end` is never true).

    Every emitted cue is guaranteed DISPLAYABLE (start < end): the live player
    matches on `t >= start && t < end`, so a zero-length cue is never shown at
    all. When an upstream phrase has no free room (its start was pushed onto or
    past its own end because the previous caption's end ran into it), its text
    is CARRIED FORWARD into the next caption that does show, instead of being
    emitted as an invisible stub — no recited moment is ever left uncaptioned.
    Real speech alignment is the job of the ASR path upstream; this function
    only nudges *display* timing."""
    segs = sorted(segments, key=lambda s: s["start"])
    runs = sorted(silence_runs) if silence_runs else []

    def pull_end(t: float) -> float:
        for rs, re in runs:
            if rs - 0.03 <= t < re:
                return min(t, rs)
        return t

    def push_start(t: float) -> float:
        for rs, re in runs:
            if rs < t <= re + 0.03:
                return max(t, re)
        return t

    raw_end = [seg["end"] for seg in segs]
    pushed_start = [
        push_start(max(0.0, round(seg["start"] - LEAD_IN, 3))) for seg in segs
    ]

    out: list[dict] = []
    prev_end = 0.0
    # Text of phrases that had no displayable room, carried forward into the
    # next cue that does show. Order-preserving: no recited text is lost.
    carry_ar: list[str] = []
    carry_en: list[str] = []

    def absorb_lists(target: dict, carry_ar: list[str],
                     carry_en: list[str]) -> dict:
        """Prepend carried (squeezed-cue) texts, deduplicated per piece.

        Two squeezed cues can carry the SAME held phrase (both showed span 0
        while reciting inside it): joining them first ("X X") defeated the
        substring dedup and the merged cue read the phrase twice in a row
        (measured on 41:31: "…in the Hereafter. …in the Hereafter. And you
        will have therein…"). Skip any piece already in the target text or
        already prepended."""
        merged = dict(target)
        for key, carried in (("text_ar", carry_ar), ("text_en", carry_en)):
            a = (merged.get(key) or "").strip()
            parts: list[str] = []
            for piece in carried:
                p = (piece or "").strip()
                if not p or p in a:
                    continue
                if any(p == q or p in q or q in p for q in parts):
                    continue
                parts.append(p)
            pieces = parts + ([a] if a else [])
            if key == "text_en" and len(pieces) > 1:
                # A carried phrase with no terminal punctuation run into a
                # capitalised next phrase read as one garbled sentence
                # ("And water poured out And fruit..." 56:31→32): separate
                # them with a dash instead of a bare space.
                joined = pieces[0]
                for p in pieces[1:]:
                    last = joined.rstrip()[-1:] if joined.strip() else ""
                    sep = " " if last in ".,;:!?" or joined.rstrip().endswith("-") \
                        else (" \u2014 " if p[:1].isupper() else " ")
                    joined += sep + p
                merged[key] = joined.strip()
            else:
                merged[key] = " ".join(pieces).strip()
        return merged

    for i, seg in enumerate(segs):
        start = max(round(prev_end + MIN_GAP, 3), pushed_start[i])
        # Next caption's onset is sacred: nothing here may cover it. The next
        # pushed start only ever moves forward (prev_end clamp above), so
        # capping at it can leave a wider gap but never an overlap.
        ncap = (round(pushed_start[i + 1] - MIN_GAP, 3)
                if i + 1 < len(segs) else float("inf"))
        end = pull_end(min(round(raw_end[i] + LEAD_OUT, 3), ncap))
        end = max(end,
                  pull_end(min(round(raw_end[i], 3), ncap)),
                  pull_end(min(round(start + MIN_DUR, 3), ncap)))
        if end <= start and i + 1 < len(segs):
            # No displayable room: this cue would be zero-length and thus
            # invisible forever (`t < end` never true). Carry its text into
            # the NEXT cue that shows instead of emitting a stub.
            carry_ar.append(seg.get("text_ar") or "")
            carry_en.append(seg.get("text_en") or "")
            continue
        if end <= start:
            # Last phrase with no room: keep a minimal displayable span so the
            # final words still appear (nothing follows to absorb them).
            end = round(start + max(MIN_DUR, 0.12), 3)
        if carry_ar or carry_en:
            seg = absorb_lists(seg, carry_ar, carry_en)
            carry_ar, carry_en = [], []
        seg["start"] = start
        seg["end"] = end
        out.append(seg)
        prev_end = end
    return out


def build_segments(
    surah: int,
    start_ayah: int,
    end_ayah: int,
    chunks: list[dict],
) -> list[dict]:
    """Map ASR chunks to ayahs (greedy sequential matching against canonical
    Quran text) and return ayah-level segments with start/end times."""
    texts_ar = load_ayah_texts()
    texts_en = load_english_texts()

    canon: list[tuple[int, str]] = []
    for ayah in range(start_ayah, end_ayah + 1):
        text = texts_ar.get(f"{surah}:{ayah}", "")
        for word in _normalize(text).split():
            canon.append((ayah, word))

    if not canon:
        return []

    assigned: list[tuple[float, float, int, int]] = []
    cursor = 0
    for chunk in chunks:
        text = _normalize(chunk["text"])
        words = text.split()
        if not words:
            continue

        best_pos, best_score = None, 0.0
        max_window = min(len(canon), cursor + max(len(words) + 2, 8))
        for pos in range(cursor, max_window):
            end_pos = min(pos + len(words), len(canon))
            slice_text = " ".join(canon[i][1] for i in range(pos, end_pos))
            score = fuzz.ratio(text, slice_text)
            if score > best_score:
                best_score, best_pos = score, pos

        if best_pos is not None and best_score >= 55:
            end_pos = min(best_pos + len(words), len(canon))
            assigned.append((chunk["start"], chunk["end"], best_pos, end_pos))
            cursor = max(cursor, end_pos)

    ayah_times: dict[int, list[float]] = {}
    for cs, ce, bp, ep in assigned:
        ayah = Counter(canon[i][0] for i in range(bp, ep)).most_common(1)[0][0]
        if ayah not in ayah_times:
            ayah_times[ayah] = [cs, ce]
        else:
            ayah_times[ayah][1] = ce

    segments = []
    for ayah in sorted(ayah_times):
        start, end = ayah_times[ayah]
        segments.append({
            "surah": surah,
            "ayah": ayah,
            "start": round(start, 3),
            "end": round(end, 3),
            "text_ar": texts_ar.get(f"{surah}:{ayah}", ""),
            "text_en": texts_en.get(f"{surah}:{ayah}", ""),
        })
    return segments


def _opener_word_matches(word: str, canon: str, std: str) -> bool:
    """Tolerant single-word match: ASR may spell a superscript-alif word with a
    plain alif (الشيطان vs canon الشيطن), or drop an alif (الرحمان vs
    الرحمن). Accept the strict form or the plain-alif (_normalize_std) form."""
    if not word or not canon:
        return False
    n = _normalize(word)
    return n == canon or n == std or n == _normalize(std)


def _leading_opener(words: list[dict]) -> tuple[str, str, str, float, float] | None:
    """If the word list opens with a reciter opener (takbir / isti'adha /
    Bismillah) that detector.py strips from matching, return its display
    texts + times so it can still be captioned. Leading-only for takbir and
    isti'adha (they are legitimate canon mid-clip); Bismillah everywhere
    (detector strips every occurrence)."""
    for kind, canon, text_ar, text_en in OPENERS:
        if len(words) < len(canon):
            continue
        std = _STD_WORDS[kind]
        if all(
            _opener_word_matches(words[i]["text"], canon[i], std[i])
            for i in range(len(canon))
        ):
            return kind, text_ar, text_en, words[0]["start"], words[len(canon) - 1]["end"]
    return None


def match_leading_openers(tokens: list[str]) -> list[str]:
    """Which opener phrases LEAD a decoded token list, in recitation order
    (takbir -> isti'adha -> Bismillah). Tolerant of ASR spelling variants;
    returns [] when the text does not start with any opener. Pure function —
    no models, unit-testable."""
    canon_by_kind = {kind: canon for kind, canon, *_rest in OPENERS}
    found: list[str] = []
    idx = 0
    for kind in ("takbir", "istiadha", "bismillah"):
        canon = canon_by_kind[kind]
        std = _STD_WORDS[kind]
        if idx + len(canon) > len(tokens):
            continue
        if all(
            _opener_word_matches(tokens[idx + i], canon[i], std[i])
            for i in range(len(canon))
        ):
            found.append(kind)
            idx += len(canon)
    return found


def inject_opener_segments(
    matches: list, words: list[dict], segments: list[dict],
    silence_runs: list | None = None,
    raw_segs: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Caption reciter openers (leading takbir / isti'adha, every Bismillah)
    that are otherwise stripped from matching: they ARE audible recitation and
    viewers expect a caption from the first word. Opener segments reuse the
    canon Fatihah 1:1 text for Bismillah (it IS that text); takbir/isti'adha
    use plain display text. Tagged surah = the match the opener precedes."""
    if not words or not segments:
        return segments
    texts_ar = load_ayah_texts()
    texts_en = load_english_texts()
    bi_ar = texts_ar.get(BISMILLAH_AYAH, "") or OPENERS[0][2]
    bi_en = texts_en.get(BISMILLAH_AYAH, "") or OPENERS[0][3]

    added = []
    n = len(words)
    i = 0
    lead_run = 0  # words consumed by contiguous leading openers
    while i < n:
        opener = _leading_opener(words[i:])
        if opener is None:
            i += 1
            continue
        kind, text_ar, text_en, start, end = opener
        # Takbir / isti'adha only caption as a leading run — mid-clip they are
        # legitimate canon (9:72, 29:45, ...) and detector keeps them there;
        # captioning them again would double-caption real ayahs. Bismillah is
        # everywhere (detector strips it everywhere, so it must be re-injected
        # at every occurrence).
        if kind != "bismillah" and i != lead_run:
            i += 1
            continue
        kind_idx = next(k for k, (k2, *_rest) in enumerate(OPENERS) if k2 == kind)
        if kind == "bismillah":
            text_ar, text_en = bi_ar, bi_en
            ayah = 1
        else:
            ayah = 0
        opener_len = len(OPENERS[kind_idx][1])
        added.append((i, ayah, float(start), float(end), text_ar, text_en,
                      words[i:i + opener_len]))
        i += opener_len
        if kind != "bismillah":
            lead_run = i
    if not added:
        return segments

    ordered = sorted(
        matches, key=lambda m: (m.chain[0][0] if getattr(m, "chain", None) else 0)
    )
    first_surah = ordered[0].surah if ordered else 1

    def surah_after(idx: int) -> int:
        for m in ordered:
            chain = getattr(m, "chain", None) or []
            if chain and chain[0][0] > idx:
                return m.surah
        return first_surah

    for idx, ayah, start, end, text_ar, text_en, opener_words in added:
        seg = {
            "surah": surah_after(idx),
            "ayah": ayah,
            "start": round(start, 3),
            "end": round(end, 3),
            "text_ar": text_ar,
            "text_en": text_en,
        }
        # Openers get phrase-split on their own word times too (a Bismillah
        # recited in two breaths becomes two captions).
        segments.extend(_phrase_split(seg, opener_words, silence_runs, raw_segs))
    return segments


def segments_from_word_times(
    surah: int,
    start_ayah: int,
    end_ayah: int,
    word_times: list[dict],
    word_off: dict[int, tuple[int, int]] | None = None,
    silence_runs: list | None = None,
) -> list[dict]:
    """Group forced-aligned word times into ayah segments. Opener tags from
    the local forced-align path: ayah -1 = takbir, -2 = isti'adha, 0 =
    Bismillah — each becomes its own captioned segment (with EN) so reciter
    openers are never dropped from the captions.

    word_off: ayah -> (first_canon_word, last_canon_word+1) actually recited
    (mid-ayah clip cuts). Display text is trimmed to that range so captions
    never show unrecited words."""
    texts_ar = load_ayah_texts()
    texts_en = load_english_texts()

    word_off = word_off or {}
    opener_texts = {kind: (ar, en) for kind, _c, ar, en in OPENERS}

    def seg_key(ayah: int) -> tuple[int, int]:
        if ayah <= 0:  # takbir -1, isti'adha -2, opening Bismillah 0
            return 1, ayah
        return surah, ayah

    def seg_display(key: tuple[int, int]) -> tuple[int, int]:
        # -2 isti'adha / -1 takbir -> 1:0; 0 Bismillah -> 1:1 (canon Fatihah)
        if key[1] == 0:
            return 1, 1
        if key[1] < 0:
            return 1, 0
        return key

    words_by_ayah: dict[tuple[int, int], list[dict]] = {}
    for w in word_times:
        ayah = int(w["ayah"])
        words_by_ayah.setdefault(seg_key(ayah), []).append(w)

    segments = []
    for key, ws in words_by_ayah.items():
        start = min(float(w["start"]) for w in ws)
        end = max(float(w["end"]) for w in ws)
        seg_surah, seg_ayah = seg_display(key)
        if seg_ayah <= 0 or (seg_surah, seg_ayah) == (1, 1) and key[1] == 0:
            opener_kind = {0: "bismillah", -1: "takbir", -2: "istiadha"}.get(key[1], "bismillah")
            text_ar, text_en = opener_texts[opener_kind]
        else:
            text_ar = texts_ar.get(f"{seg_surah}:{seg_ayah}", "")
            text_en = texts_en.get(f"{seg_surah}:{seg_ayah}", "")
        off = word_off.get(seg_ayah)
        if off:
            first, last = off
            # a mid-word clip cut drops the final aligned word(s) — never
            # display text beyond what actually has audio
            last = min(last, first + len(ws))
            off = (first, last)
        text_ar, text_en = _trim_texts(text_ar, text_en, off)
        seg = {
            "surah": seg_surah,
            "ayah": seg_ayah,
            "start": round(start, 3),
            "end": round(end, 3),
            "text_ar": text_ar,
            "text_en": text_en,
        }
        # Key must stay the TAG (1,-2)/(1,-1)/(1,0) — the display ayah (1,0)
        # is shared by takbir and isti'adha and would merge their words.
        segments.extend(_phrase_split(seg, ws, silence_runs))
    # Same final-cue English assignment as the provider/QUD paths (above).
    _qud_cue_english(segments, texts_ar, texts_en)
    # Same false-silence guard as the provider path (above).
    breaths = _qud_breath_runs(silence_runs, word_times)
    return apply_sync_padding(segments, breaths)


def _cue_groups(ws: list[dict], cpos: list[int | None]) -> list[list[int]]:
    """Group one phrase's words into display cues: at most WORD_CUE_WORDS
    canon words, or up to a WORD_CUE_GAP articulation break. A repeat (canon
    index jumping back) always starts a new cue so its text cannot be folded
    into the passage before it."""
    groups: list[list[int]] = [[0]]
    first = cpos[0]
    for i in range(1, len(ws)):
        cur = groups[-1]
        canon = cpos[i]
        gap = float(ws[i]["start"]) - float(ws[i - 1]["end"])
        repeat = canon is not None and first is not None and canon < first
        wide = (canon is not None and first is not None
                and canon - first + 1 > WORD_CUE_WORDS)
        if gap >= WORD_CUE_GAP or repeat or wide:
            groups.append([i])
            first = canon
        else:
            cur.append(i)
    return groups


def _word_cues(seg: dict, ws: list[dict], silence_runs: list | None = None,
               raw_segs: list | None = None,
               trust_times: bool = False) -> list[dict]:
    """Cut one phrase caption into word-tracked cues (see WORD_CUE_*).

    Text stays canon and complete: each cue takes the span of canon words its
    own word stamps recite (via _map_words_to_canon, so a REPEAT cuts at the
    repeated words instead of by word count), every cue keeps at least one
    word, and the last cue takes the remainder. Timing: the first cue keeps
    the phrase onset (VAD-clamped head recovery) and the last keeps the phrase
    end (madd hold); interior cues use their own word stamps, with a madd
    word held into continuing voicing up to the next cue's onset."""
    if len(ws) < 2:
        return [seg]
    ar_words = (seg.get("text_ar") or "").split()
    en_words = (seg.get("text_en") or "").split()
    n_ar, n_en = len(ar_words), len(en_words)
    if not n_ar:
        return [seg]
    cpos = _map_words_to_canon(ws, seg.get("text_ar") or "")
    if cpos is None:
        return [seg]
    groups = _cue_groups(ws, cpos)
    while len(groups) > n_ar:  # more cues than words: fold the tail cues
        groups[-2].extend(groups.pop())

    # Canon span per cue. A cue starts at its first recognised word, but never
    # before the previous cue's end and always leaving a word for every later
    # cue; the last cue takes everything left.
    bounds = [0]
    for gi in range(1, len(groups)):
        got = [cpos[i] for i in groups[gi] if cpos[i] is not None]
        a = min(got) if got else bounds[-1] + 1
        a = max(a, bounds[-1] + 1)
        a = min(a, n_ar - (len(groups) - gi))
        bounds.append(min(n_ar, max(bounds[-1] + 1, a)))
    bounds.append(n_ar)

    cues: list[dict] = []
    last_gi = len(groups) - 1
    # English: one contiguous natural chunk per cue, sized by the cue's own
    # Arabic words, so the translation advances with the recitation and still
    # never stops on a dangling "the"/"of"/"and".
    en_chunks = (_en_chunks(en_words, [bounds[i + 1] - bounds[i]
                                       for i in range(len(groups))])
                 if n_en else [])
    for gi, g in enumerate(groups):
        a_ar, b_ar = bounds[gi], bounds[gi + 1]
        a_en, b_en = _chunk_at(en_chunks, gi, len(groups))
        start = float(ws[g[0]]["start"])
        if gi == 0:
            start = min(start, float(seg["start"]))
        end = float(ws[g[-1]]["end"])
        if gi == last_gi:
            end = float(seg["end"])
        elif raw_segs and not trust_times:
            cap_next = float(ws[groups[gi + 1][0]]["start"]) - MIN_GAP
            end = _madd_extend(end, ar_words[b_ar - 1], False,
                               silence_runs, raw_segs, cap_next)
        cue = dict(seg)
        cue.update({
            "start": round(start, 3),
            "end": round(end, 3),
            "text_ar": " ".join(ar_words[a_ar:b_ar]).strip(),
            "text_en": " ".join(en_words[a_en:b_en]).strip(),
        })
        cues.append(cue)
    return cues


def subdivide_word_cues(segments: list[dict], words: list[dict],
                        silence_runs: list | None = None,
                        raw_segs: list | None = None,
                        trust_times: bool = False) -> list[dict]:
    """Re-cut every phrase caption into word-tracked cues. Segments without
    word stamps (openers, wordless bridges) are kept as they are.

    A segment that carries "_ws" (provider path: the phrase's own recited
    words) is cut from exactly those words — a window by time would also pick
    up a neighbouring ayah's word whenever a madd hold stretches the phrase
    end past it. Legacy callers fall back to midpoint membership."""
    if not words:
        return segments
    ws_all = sorted(words, key=lambda w: float(w.get("start", 0.0)))
    mids = [(float(w.get("start", 0.0)) + float(w.get("end", 0.0))) / 2
            for w in ws_all]
    out: list[dict] = []
    for seg in segments:
        own = seg.get("_ws")
        if own is None:
            lo = bisect_left(mids, float(seg["start"]) - 0.02)
            hi = bisect_right(mids, float(seg["end"]) + 0.02)
            own = ws_all[lo:hi]
        out.extend(_word_cues(seg, own, silence_runs, raw_segs, trust_times))
    return out


def segments_from_provider_times(
    matches: list, words: list[dict], silence_runs: list | None = None,
    raw_segs: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Build ayah segments straight from hosted-ASR word timestamps.
    Each AyahMatch carries chain=[(word_idx, surah, ayah)]; words[idx] gives
    {text, start, end}. One segment per ayah, times clamped to the recited
    words — no forced alignment needed. silence_runs: audio-truth pause
    evidence for phrase splitting (provider word times drift into silence).
    raw_segs: raw (unmerged) VAD speech segments — phrase bounds are
    VAD-clamped to real speech edges (provider word stamps are noisy).
    Display text is the full canon ayah text (as before): the detector
    chain routinely skips misheard words mid-ayah, so it cannot reliably
    tell unrecited words apart from misheard-but-recited ones — trimming to
    it would hide recited words (measured: 20/24 ayahs gutted on a full
    recitation). Times still come only from the recited words."""
    texts_ar = load_ayah_texts()
    texts_en = load_english_texts()

    segments: list[dict] = []
    all_word_groups: list[tuple[dict, list[dict]]] = []
    for m in matches:
        chain = getattr(m, "chain", None) or []
        if not chain:
            continue
        words_by_ayah: dict[tuple[int, int], list[dict]] = {}
        used_idx: set[int] = set()
        for word_idx, surah, ayah in chain:
            if not (0 <= word_idx < len(words)):
                continue
            words_by_ayah.setdefault((surah, ayah), []).append(words[word_idx])
            used_idx.add(word_idx)

        ordered = sorted(
            words_by_ayah.items(), key=lambda kv: float(kv[1][0]["start"])
        )
        _close_chain_holes(ordered, words, used_idx, texts_ar)

        for (surah, ayah), ws in ordered:
            start = min(float(w.get("start", 0.0)) for w in ws)
            end = max(float(w.get("end", start)) for w in ws)
            seg = {
                "surah": surah,
                "ayah": ayah,
                "start": round(start, 3),
                "end": round(end, 3),
                "text_ar": texts_ar.get(f"{surah}:{ayah}", ""),
                "text_en": texts_en.get(f"{surah}:{ayah}", ""),
            }
            segments.append(seg)
            all_word_groups.append((seg, sorted(ws, key=lambda w: float(w["start"]))))

    segments = []
    for seg, ws in all_word_groups:
        cpos = _map_words_to_canon(ws, seg.get("text_ar") or "")
        segments.extend(_phrase_split(seg, ws, silence_runs, raw_segs, cpos))
    segments.sort(key=lambda s: s["start"])
    # Openers first: a Bismillah's words are stripped from the detector chain,
    # so before injection the gap they occupy looks wordless and
    # _close_wordless_holes paints the PREVIOUS ayah's text over the reciter's
    # opener (measured: Kawthar's Bismillah announced 112:4). Injecting them
    # here also submits them to subdivide_word_cues like any other phrase.
    segments = inject_opener_segments(matches, words, segments, silence_runs, raw_segs)
    segments.sort(key=lambda s: s["start"])
    _close_wordless_holes(segments, raw_segs, silence_runs)
    segments = subdivide_word_cues(segments, words, silence_runs, raw_segs)
    # English is (re)assigned once, at the final cue granularity, from each
    # cue's recited Arabic range — the same logic the QUD path uses. The
    # phrase/cue-level proportional chunks built above are only a fallback
    # for cues this pass cannot place (openers, wordless bridges); without
    # this, a Groq fallback after a QUD outage showed the old chopped-up
    # English while QUD showed complete phrases.
    _qud_cue_english(segments, texts_ar, texts_en)
    # Padding must not trust a "silence" the word stamps sound through:
    # the VAD can miss whole quiet passages (24 s measured), and push_start
    # would then squeeze-carry every cue inside it into one lump.
    breaths = _qud_breath_runs(silence_runs, words)
    segments = apply_sync_padding(segments, breaths)
    for s in segments:
        s.pop("_ws", None)
    return segments


def _close_chain_holes(ordered, words, used_idx: set[int], texts_ar) -> None:
    """Give every recited word a caption by closing the detector's holes.

    The detector's chain is sparse: a word the ASR misheard, or a passage
    the reciter REPEATED, is left out of it. Those words are still in the
    transcript with correct timestamps, but no segment covered them — so
    the screen went blank for those seconds while the reciter was plainly
    still reciting (measured: 19 s of an 8-minute recitation).

    For every hole between two consecutive ayah groups, the unmatched words
    are assigned to the ayah whose canon text they match best — a repeated
    passage belongs to the repeated ayah, so its caption simply extends
    over the repeat. When nothing matches (a genuinely misheard tail) they
    go to the preceding ayah, whose caption then covers its own tail. Either
    way no recited second is left uncaptioned.

    Words are also filled INSIDE a group's own time span: the chain skips a
    word mid-ayah (misheard) while its neighbours on both sides are chained,
    so it is not in any "hole between groups" yet its seconds are voiced.
    Measured on 59:2: "يحتسموا" (49.887-51.347) was skipped this way and left
    1.42 s of blank screen — the old wordless-gap bridge hid it by accident.
    """
    n = len(words)
    if not n:
        return

    # (a) chain-skipped words that sit INSIDE a group's span belong to it
    for _key, ws in ordered:
        if not ws:
            continue
        lo = min(float(w.get("start", 0.0)) for w in ws)
        hi = max(float(w.get("end", 0.0)) for w in ws)
        for j in range(n):
            if j in used_idx:
                continue
            w = words[j]
            if (lo - 0.05 <= float(w.get("start", 0.0))
                    and float(w.get("end", 0.0)) <= hi + 0.05):
                used_idx.add(j)
                ws.append(w)
        ws.sort(key=lambda w: float(w.get("start", 0.0)))

    if len(ordered) < 2:
        return

    def canon_words(surah: int, ayah: int) -> set[str]:
        txt = texts_ar.get(f"{surah}:{ayah}", "")
        forms: set[str] = set()
        for w in txt.split():
            if w:
                forms |= _canon_forms(w)
        return forms

    for i in range(len(ordered) - 1):
        (key_a, ws_a), (key_b, ws_b) = ordered[i], ordered[i + 1]
        end_a = max(float(w.get("end", 0.0)) for w in ws_a)
        start_b = min(float(w.get("start", 0.0)) for w in ws_b)
        if start_b - end_a <= 0.05:
            continue
        # the unmatched transcript words inside the hole
        hole = []
        for j in range(n):
            if j in used_idx:
                continue
            w = words[j]
            if end_a - 0.05 <= float(w.get("start", 0.0)) < start_b + 0.05:
                hole.append((j, w))
        if not hole:
            continue
        hole_norms = [_normalize(w["text"]) for _, w in hole if w.get("text")]
        if not hole_norms:
            continue
        # best-matching neighbour ayah
        best_key, best_score = None, 0.0
        for key in (key_b, key_a):
            cw = canon_words(*key)
            if not cw:
                continue
            hit = sum(1 for h in hole_norms if h in cw)
            score = hit / len(hole_norms)
            if score > best_score:
                best_key, best_score = key, score
        if best_key is None or best_score < 0.5:
            best_key = key_a  # unmatched tail -> the preceding ayah
        ordered_group = ws_a if best_key == key_a else ws_b
        for j, w in hole:
            used_idx.add(j)
            ordered_group.append(w)
        ordered_group.sort(key=lambda w: float(w.get("start", 0.0)))


def _close_wordless_holes(segments: list[dict], raw_segs,
                          silence_runs: list | None = None) -> None:
    """Keep the caption on across a stretch the ASR gave no words for.

    Some stretches produce no provider word at all (the ASR swallowed them
    into a neighbouring word's time range). If the VAD says the reciter was
    SPEAKING there, the caption must not go blank in the middle of his
    recitation — the gap is bridged. Where the VAD says silence, the gap is
    a real breath and the caption correctly disappears.

    A gap can contain BOTH: a breath, then voiced-but-wordless recitation
    (madd-held phrase, repeated passage the ASR dropped). Bridging the whole
    gap used to paint the caption straight across the breath (measured: two
    >=0.4s pauses held on the 8-min Al-Hashr clip). Now each VOICED island
    inside the gap gets a caption of its own — same text as the phrase before
    it, which is what the reciter is still saying — and the breath stays
    blank.

    silence_runs: audio-truth pauses (backend.vad.silence_runs). When omitted
    they are derived from raw_segs, keeping the legacy call shape.
    """
    if not raw_segs or len(segments) < 2:
        return
    if silence_runs is None:
        silence_runs = []
        for (_, e1), (s2, _) in zip(raw_segs, raw_segs[1:]):
            if s2 - e1 >= BREATH_MIN:
                silence_runs.append((e1, s2))
    silences = sorted((float(s), float(e)) for s, e in silence_runs
                      if float(e) - float(s) >= BREATH_MIN)
    out: list[dict] = []
    for idx, a in enumerate(segments):
        out.append(a)
        if idx + 1 >= len(segments):
            break
        b = segments[idx + 1]
        if b["start"] - a["end"] <= 0.10:
            continue
        # breaths that touch this gap (start sorted)
        inner = [(s, e) for s, e in silences
                 if s < b["start"] - 0.02 and e > a["end"] + 0.02]
        if not inner:
            # continuous voicing: nothing to blank, hold the caption through
            a["end"] = round(b["start"] - 0.001, 3)
            continue
        # stop the caption at the first breath it runs into — and hold it
        # through any voiced-but-wordless stretch before that breath ...
        first_start = inner[0][0]
        if first_start > a["start"] + 0.02:
            a["end"] = round(first_start, 3)
        # ... then re-show it over every voiced island after a breath
        for k, (_, re) in enumerate(inner):
            island_start = max(re, a["end"])
            island_end = (inner[k + 1][0] if k + 1 < len(inner)
                          else b["start"])
            if island_end - island_start <= 0.10:
                continue
            out.append(dict(a, start=round(island_start, 3),
                            end=round(island_end - 0.001, 3), _ws=[]))
    segments[:] = out


def build_srt(segments: list[dict], language: str = "ar") -> str:
    """Build SRT from ayah segments. language: 'ar' | 'en' | 'both'."""
    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(f"{_fmt_ts(seg['start'])} --> {_fmt_ts(seg['end'])}")
        if language == "en":
            lines.append(seg.get("text_en") or seg.get("text_ar") or "")
        elif language == "both":
            if seg.get("text_ar"):
                lines.append(seg["text_ar"])
            if seg.get("text_en"):
                lines.append(seg["text_en"])
        else:
            lines.append(seg.get("text_ar") or "")
        lines.append("")
    return "\n".join(lines)


def _fmt_ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ----------------------------------------------------------------- QUD aligner

def _qud_location(location: str) -> tuple[int, int, int]:
    parts = (location or "").split(":")
    if len(parts) != 3:
        raise ValueError(f"bad word location: {location!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _qud_word(location: str, rel_start, rel_end, t0: float,
              text: str = "", cpos: int | None = None) -> dict:
    try:
        start = t0 + float(rel_start)
        end = t0 + float(rel_end)
    except (TypeError, ValueError):
        raise ValueError(f"bad word timing at {location!r}")
    if end < start:
        end = start
    word = {"text": text, "start": round(start, 3), "end": round(end, 3)}
    if cpos is not None:
        word["_cpos"] = cpos
    return word


def _qud_ayah_pieces(words: list[dict], t0: float, texts_ar: dict):
    """Split one QUD quran segment into consecutive ayah pieces.

    A new piece starts whenever the ayah changes, so a repeat inside a single
    segment keeps recitation order instead of being merged into the earlier
    piece. Word text is OUR canon token at the QUD location (verified to have
    the same numbering); a location past the ayah's word count means the two
    tokenizations disagree and the result cannot be trusted."""
    pieces: list[tuple[int, int, list[dict]]] = []
    for raw in sorted(words, key=lambda w: float(w.get("start") or 0.0)):
        surah, ayah, wpos = _qud_location(raw.get("location"))
        if surah < 1:
            raise ValueError(f"unexpected non-Quran location {raw.get('location')!r}")
        canon = (texts_ar.get(f"{surah}:{ayah}") or "").split()
        if wpos < 1 or wpos > len(canon):
            raise ValueError(
                f"QUD word numbering does not match the Quran text at "
                f"{raw.get('location')} ({len(canon)} words)")
        if not pieces or (pieces[-1][0], pieces[-1][1]) != (surah, ayah):
            pieces.append((surah, ayah, []))
        pieces[-1][2].append(_qud_word(
            raw.get("location"), raw.get("start"), raw.get("end"),
            t0, canon[wpos - 1], wpos - 1))
    return pieces


def _qud_special_pieces(qs: dict, words: list[dict], t0: float,
                        texts_ar: dict, texts_en: dict):
    """Turn a `kind=special` segment (Basmala / Isti'adha) into display
    segments. QUD returns openers as specials instead of mushaf refs, so this
    replaces the old ASR-spelling opener scanner for the QUD path."""
    stype = (qs.get("special_type") or "").strip().lower()
    has_isti = "isti" in stype
    has_basmala = "basmala" in stype
    by_prefix: dict[str, list[dict]] = {}
    for raw in words:
        prefix = ":".join(str(raw.get("location") or "").split(":")[:2])
        by_prefix.setdefault(prefix, []).append(raw)
    if not has_isti and "0:1" in by_prefix:
        has_isti = True
    if not has_basmala and ("0:0" in by_prefix or "0:2" in by_prefix):
        has_basmala = True
    if not has_isti and not has_basmala:
        raise ValueError(f"unsupported QUD special {qs.get('special_type')!r}")

    groups: list[tuple[str, list[dict]]] = []
    if has_isti and has_basmala:
        isti, rest = [], []
        for w in words:
            prefix = ":".join(str(w.get("location") or "").split(":")[:2])
            (isti if prefix == "0:1" else rest).append(w)
        if isti and rest:
            groups = [("istiadha", isti), ("basmala", rest)]
        else:
            cut = 5 if len(words) >= 9 else 0
            groups = [("istiadha", list(words[:cut])),
                      ("basmala", list(words[cut:]))]
    elif has_isti:
        groups = [("istiadha", list(words))]
    else:
        groups = [("basmala", list(words))]

    en_openers = {op[0]: op[3] for op in OPENERS}
    out = []
    for kind, ws in groups:
        if not ws:
            continue
        if kind == "basmala":
            surah, ayah = 1, 1
            disp_ar = texts_ar.get(BISMILLAH_AYAH) or _OPENER_RAW["bismillah"]
            disp_en = texts_en.get(BISMILLAH_AYAH) or en_openers["bismillah"]
        else:
            surah, ayah = 1, 0
            disp_ar = _OPENER_RAW["istiadha"]
            disp_en = en_openers["istiadha"]
        display = disp_ar.split()
        row_words = []
        for i, raw in enumerate(sorted(ws, key=lambda w: float(w.get("start") or 0.0))):
            row_words.append(_qud_word(
                raw.get("location"), raw.get("start"), raw.get("end"), t0,
                display[i] if i < len(display) else "", i))
        out.append((
            {
                "surah": surah,
                "ayah": ayah,
                "start": round(float(row_words[0]["start"]), 3),
                "end": round(max(float(w["end"]) for w in row_words), 3),
                "text_ar": disp_ar,
                "text_en": disp_en,
            },
            row_words,
        ))
    if not out:
        raise ValueError(f"QUD special {qs.get('special_type')!r} had no words")
    return out


def _qud_retag_leading_opener(base: list[tuple[dict, list[dict]]]) -> None:
    """QUD has no takbir special, so a recording that opens with takbir can be
    aligned to a canon ayah that merely contains those words. Retag ONLY the
    first piece when its words are exactly the takbir/isti'adha — the same
    lead-run rule the old opener injection used (mid-clip they are legit)."""
    if not base:
        return
    first = min(range(len(base)), key=lambda i: float(base[i][0]["start"]))
    seg, ws = base[first]
    if seg.get("surah", 0) < 1 or seg.get("ayah", 0) < 1:
        return
    forms = [_normalize(w.get("text") or "") for w in ws]
    for kind, canon_words, raw_ar, raw_en in OPENERS:
        if kind == "bismillah" or forms != list(canon_words):
            continue
        display = raw_ar.split()
        for i, w in enumerate(ws):
            w["text"] = display[i] if i < len(display) else ""
            w["_cpos"] = i
        base[first] = (
            dict(seg, surah=1, ayah=0, text_ar=raw_ar, text_en=raw_en),
            ws,
        )
        return


def _find_canon_seq(canon: list[str], words: list[str]) -> int | None:
    """First index where `words` occur in `canon` (a repeat restarts there)."""
    n = len(words)
    if not n:
        return None
    for i in range(len(canon) - n + 1):
        if canon[i:i + n] == words:
            return i
    return None


_WBW_PUNCT = "[]()\"'“”‘’.,;:!?-\u2013\u2014"
_WBW_STOP = set(
    "a an the of to in on at by for from with and or nor but is are was were "
    "be been will would shall he she it they we you i his her its their our "
    "your this that these those not there as than so yet".split())

def _wbw_norm(text: str) -> list[str]:
    s = (text or "").lower()
    for ch in _WBW_PUNCT:
        s = s.replace(ch, " ")
    return s.split()


def _wbw_stem(token: str) -> str:
    t = (token or "").lower().strip("[]()\"'“”‘’.,;:!?-\u2013\u2014")
    if t.endswith("'s"):
        t = t[:-2]
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > 4 and t.endswith(suf):
            t = t[: -len(suf)]
            # "spurred" -> "spur" (not "spurre"), "stopped" -> "stop": a doubled
            # final consonant is part of the suffix, not the stem. Without this
            # the gloss form and the translation form of the same word never
            # matched, so gloss evidence silently vanished for such verbs.
            if len(t) > 3 and t[-1] == t[-2] and t[-1] not in "aeiou":
                t = t[:-1]
            break
    return t


def _en_stems(token: str) -> set[str]:
    """Stems of one translation token, splitting hyphenated compounds.

    Glosses write compounds as separate words ("All-Mighty" in Sahih is
    glossed "the All-Mighty" -> stems {all, mighty} after _wbw_norm splits
    on the hyphen), so a hyphenated translation token must match on ANY
    part — otherwise it never matches and the gloss alignment lands early
    (measured: "Self-Sufficient"/"All-Mighty" cues stopping at "Allah")."""
    t = (token or "").lower().strip("[]()\"'“”‘’.,;:!?-\u2013\u2014")
    return {_wbw_stem(p) for p in t.split("-") if p}


def _run_english_edges(en_words: list[str], glosses: list[str], n_ar: int,
                       first: int, last: int) -> tuple[int, int]:
    """English slice of the ayah that belongs to the recited word range.

    A run that starts (or ends) mid-ayah cannot be placed proportionally alone:
    the word itself is the evidence. The glosses of the run's first/last words
    are matched against the translation, and the nearest match to the
    proportional position wins (a repeated ayah has the same words twice, so
    proximity disambiguates)."""
    n = len(en_words)
    if first <= 0 and last >= n_ar:
        return 0, n
    stems = [_en_stems(t) for t in en_words]
    prop_f = first * n / n_ar
    prop_l = last * n / n_ar

    def _content_of(i: int) -> set[str]:
        return {_wbw_stem(t) for t in _wbw_norm(glosses[i])} - _WBW_STOP

    def _nearest(hits: list[int], target: float) -> int | None:
        # A hit far from the proportional position is a coincidence, not
        # evidence: 59:23's tail matched "Sovereign" (word 7's translation)
        # 9 words from where the run's last word (word 10) belongs, cropping
        # the slice at word 12 and stranding the names after it. Beyond
        # 6 words the proportional estimate is the better evidence.
        if not hits:
            return None
        j = min(hits, key=lambda x: abs(x - target))
        return j if abs(j - target) <= 6 else None

    head: list[int] = []
    for i in range(first, min(last, first + 3)):
        cs = _content_of(i)
        head.extend(j for j, s in enumerate(stems) if s & cs)
    tail: list[int] = []
    for i in range(max(first, last - 3), last):
        cs = _content_of(i)
        tail.extend(j for j, s in enumerate(stems) if s & cs)

    hit_f = _nearest(head, prop_f) if first > 0 else 0
    hit_l = _nearest(tail, prop_l) if last < n_ar else n - 1
    f = hit_f if hit_f is not None else round(prop_f)
    l = (hit_l + 1) if hit_l is not None else round(prop_l)
    f = max(0, min(f, n - 1))
    l = max(f + 1, min(n, l))
    # A run that stops on a preposition ("...disbelieved from") still shows
    # that preposition's translation: extend one word past it.
    if 0 < last < n_ar and l < n:
        last_gloss = {_wbw_stem(t) for t in _wbw_norm(glosses[last - 1])}
        if last_gloss and last_gloss <= _WBW_STOP:
            l += 1
    # Never start the translation on a bare helper ("not", "do", "you"): the
    # reciter began mid-phrase, but the English sentence can still read off
    # its first word.
    helper = _EN_DANGLING | _EN_LIGHT
    back = 0
    while f > 0 and back < 3 and (
            en_words[f - 1].strip("[]()\"'“”‘’.,;:!?-\u2013\u2014").lower()
            in helper):
        f -= 1
        back += 1
    # Expand a cropped edge to its phrase boundary (within 14 words). The
    # nearest-gloss estimate lands mid-phrase whenever the gloss word order
    # differs from the translation's ("you made expedition" -> "you did not
    # spur for it [in an expedition]"), and a repeat run then showed
    # "it [in an expedition] any horses..." / "of Allah and so He..." —
    # captions starting on a stranded pronoun/preposition, missing the head
    # of the phrase being recited (measured on 59:5/59:6 repeats). Walking
    # back to the previous clause break (comma/dash/period) recovers the
    # whole phrase; the cap keeps a far-off estimate from swallowing the
    # ayah's earlier sentences. When NO clause break exists within the walk
    # and a gloss hit exists, stop at the proportional estimate instead of
    # sinking to the ayah's first word: in a punctuation-free sentence a
    # tail repeat ("and fall the mountains", 19:90) would otherwise show
    # the whole sentence. With no gloss hit the estimate IS the
    # proportional position, and walking to the ayah start is safe (the
    # span assignment caps the first cue to span 1).
    s = f
    while s > 0 and f - s < 14 and not _ends_clause(en_words[s - 1]):
        s -= 1
    if s > 0 and _ends_clause(en_words[s - 1]):
        f = s
    elif hit_f is not None:
        f = min(f, round(prop_f))
    else:
        f = s
    e = l
    while e < n and e - l < 14 and not _ends_clause(en_words[e - 1]):
        e += 1
    if e >= n or _ends_clause(en_words[e - 1]):
        l = e
    return f, l


def _gloss_cue_chunks(en_words: list[str], glosses: list[str],
                      ranges: list[tuple[int, int]], lo: int, hi: int
                      ) -> list[tuple[int, int]] | None:
    """Partition en_words[lo:hi] into one contiguous chunk per cue.

    The word glosses say which English words translate which Arabic word, so,
    for each cue, its Arabic words' glosses are the evidence of where its
    translation sits. The best partition trades that coverage against a length
    penalty (a cue must not swallow the next cue's words) and distance from
    the proportional position; being global, no cue can starve because an
    earlier one over- or under-consumed. Returns absolute (a, b) slices, or
    None when the ayah cannot be split this way (no gloss data, fewer English
    words than cues, or no word matches at all)."""
    k = len(ranges)
    n = hi - lo
    if k <= 0 or n < k:
        return None
    stems = [_en_stems(t) for t in en_words[lo:hi]]
    cue_sets: list[tuple[set[str], set[str]]] = []
    evidence = 0
    for a, b in ranges:
        toks: set[str] = set()
        for i in range(a, min(b, len(glosses))):
            toks.update(_wbw_stem(t) for t in _wbw_norm(glosses[i]))
        content = toks - _WBW_STOP
        evidence += len(content)
        cue_sets.append((content, toks))
    if not evidence:
        return None
    total_ar = sum(b - a for a, b in ranges) or 1
    expected: list[float] = []
    cum = 0
    for a, b in ranges:
        expected.append((cum + (b - a) / 2) / total_ar * n)
        cum += b - a

    # A caption ending on "the...", "...from", "...is" reads as cut off.
    # The old cut penalty covered only a handful of articles, so 38 of 178
    # live cues ended on a dangling word. Prefer a clause break, punish every
    # incomplete ending, and never cut inside a bracketed gloss.
    depth = [0] * (n + 1)
    for j in range(1, n + 1):
        tok = en_words[lo + j - 1]
        depth[j] = depth[j - 1] + tok.count("[") - tok.count("]")

    def cut_bonus(j: int) -> float:
        if j >= n:
            return 0.0
        word = en_words[lo + j - 1]
        stem = _word_core(word)
        bonus = 2.5 if _ends_clause(word) else 0.0
        if stem in _EN_DANGLING:
            bonus -= 9.0
        elif stem in _EN_LIGHT:
            # "Whatever is" beats a one-word "Whatever" caption.
            bonus -= 4.0
        if depth[j] != 0:
            bonus -= 25.0
        return bonus

    neg = float("-inf")
    dp = [[neg] * (n + 1) for _ in range(k + 1)]
    back = [[0] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    for c in range(k):
        content, toks = cue_sets[c]
        light = toks & _WBW_STOP
        max_j = n - (k - c - 1)
        for i in range(0, n - (k - c - 1)):
            base = dp[c][i]
            if base == neg:
                continue
            got_c: set[str] = set()
            got_l: set[str] = set()
            for j in range(i + 1, max_j + 1):
                t = stems[j - 1]
                got_c.update(t & content)
                got_l.update(t & light)
                score = (3.0 * len(got_c) + 0.8 * len(got_l)
                         - 0.55 * (j - i))
                if content and len(got_c) == len(content):
                    score += 1.5
                score += cut_bonus(j)
                if j - i == 1:      # a one-word caption flashes by
                    score -= 4.0
                elif j - i == 2:
                    score -= 1.0
                score -= 0.35 * abs((i + j) / 2.0 - expected[c])
                if base + score > dp[c + 1][j]:
                    dp[c + 1][j] = base + score
                    back[c + 1][j] = i
    if dp[k][n] == neg:
        return None
    bounds = [n]
    j = n
    for c in range(k, 0, -1):
        j = back[c][j]
        bounds.append(j)
    bounds.reverse()
    # Keep the partition contiguous: concatenating the cues must reproduce the
    # translation word for word (a repeated phrase would break that invariant,
    # even if it looked nicer on one crowded cue).
    return [(lo + bounds[c], lo + bounds[c + 1]) for c in range(k)]


# When cutting inside a clause, prefer a boundary that starts a fresh phrase
# (a conjunction opening a coordinated phrase) and never separate a word from
# the complement it governs ("the People" | "of the Scripture", "the ones" |
# "who disbelieved" — measured live: a cut before the relative pronoun left
# "It is He who expelled the ones" on screen while the reciter was already
# two words past it).
_CLAUSE_INTERNAL_BREAK = set(
    "and but or nor yet so then because if unless although though since "
    "whenever before after whenever wherever "
    "from to in on at by for with into onto upon among between through during "
    "without within about against over under toward towards than as".split())
# Relative pronouns attach to the noun before them: cutting just before one
# strands its antecedent in the previous caption.
_RELATIVE_PRONOUNS = set("who whom whose which that when where".split())
# Object pronouns belong to the verb/preposition before them ("spur for" |
# "it"); a caption must not START on one mid-clause.
_OBJECT_PRONOUNS = set("him her them it us me".split())
# Prepositions that continue the PRECEDING phrase; cutting just before one can
# strand it ("emigrated | to them" tied with the good "given | but" cut until
# "to" was included here), but cutting after it when it opens a new phrase
# is fine.
_COMPLEMENT_PREPS = set(
    "of to in on at by for from with into onto upon among between through "
    "during without within about against over under toward towards".split())


def _word_core(w: str) -> str:
    return (w or "").strip("[]()\"'“”‘’.,;:!?-–—").lower()


def _split_span(en_words: list[str], a: int, b: int) -> int | None:
    """Best internal cut of an over-long English clause, or None if too short.

    A 16-word clause is still one thought ("...decree [anything] upon him.").
    When a cut is unavoidable, prefer (1) a boundary right before a conjunction
    / new prepositional phrase, (2) not ending on a dangling word, (3) not
    splitting a noun from its "of"-complement, and balance length last."""
    # 18, not 16: a 17-word sentence split for span-count reasons produced
    # "Then if we only had a return [to the world]" | "and could be of the
    # believers..." (26:102 vs the reference's one clean sentence).
    if b - a < 18:
        return None
    best = None
    for j in range(a + 4, b - 3):
        prev = _word_core(en_words[j - 1])
        nxt = _word_core(en_words[j]) if j < b else ""
        # never cut inside a bracketed gloss
        if sum(w.count("[") - w.count("]") for w in en_words[a:j]):
            continue
        cost = abs(j - (a + b) // 2) * 0.25
        if prev in _EN_DANGLING or prev in _EN_LIGHT:
            cost += 10.0
        prev_breaks = _ends_clause(en_words[j - 1])
        if prev_breaks:
            cost -= 4.0   # a comma/semicolon inside a long clause is a real boundary
        if nxt in _RELATIVE_PRONOUNS and not prev_breaks:
            cost += 10.0  # "the ones | who disbelieved" strands the antecedent
        if nxt in _OBJECT_PRONOUNS and not prev_breaks:
            cost += 8.0   # "spur for | it [in an expedition]..."
        if nxt == "of" and not prev_breaks:
            cost += 10.0  # "the People | of the Scripture"
        elif nxt in _COMPLEMENT_PREPS and not prev_breaks:
            # often a complement of `prev`, sometimes a fresh phrase; the
            # internal-break bonus below keeps it available as a last resort
            cost += 3.0
        if nxt in _CLAUSE_INTERNAL_BREAK:
            cost -= 5.0
        elif nxt in _EN_OPENERS:
            cost -= 2.0
        if best is None or cost < best[0]:
            best = (cost, j)
    return best[1] if best else None


def _clause_spans(en_words: list[str], lo: int, hi: int,
                  min_spans: int = 1) -> list[tuple[int, int]]:
    """Complete-phrase slices of en_words[lo:hi] for on-screen captions.

    The QUD aligner gives exact word times, so the temptation is to give every
    cue a proportional slice of the translation. That is what made captions
    read "There is no deity" / "except You;" / "are You. Indeed," on 21:87,
    where the reference clip shows one whole clause. Here the translation is
    partitioned into complete clauses first; cues that recite inside the same
    clause share it, and long clauses are split at a natural internal boundary
    only when needed for the English to keep advancing with the voice."""
    if hi <= lo:
        return []
    bounds = [lo]
    for j in range(lo + 1, hi):
        if _ends_clause(en_words[j - 1]):
            bounds.append(j)
    bounds.append(hi)

    # Sahih International punctuates mid-thought: a quoted sentence carries a
    # comma every few words ("...we will not obey, in regard to you, anyone -
    # ever; and if you are fought, we will surely aid you."). Treating every
    # comma as a caption gave fragments like "in regard to you," alone on
    # screen (59:11, measured live). Instead, clause fragments ACCUMULATE
    # forward until the phrase is readable (>= 6 words) or reaches a strong
    # break (. ; : ? !) of at least 4 words. A final tail under 4 words
    # ("the Wise.", "upon him.") folds BACKWARD into the phrase it completes.
    def _strong_end(word: str) -> bool:
        w = (word or "").rstrip("\"'”’)]")
        return bool(w) and w[-1] in ".;:!?"

    # A comma after a pure continuation adverb ("...opposes Allah - then
    # indeed, Allah is severe...") is not a phrase end either.
    continues = {"indeed", "also", "moreover", "however", "therefore",
                 "thus", "hence"}
    # An indefinite/object pronoun opening the next fragment belongs to a
    # verb earlier in the sentence ("...we will not obey, in regard to you,
    # anyone - ever;..."): emitting at that comma strands it ("anyone -
    # ever; and if you are fought," on screen alone). Accumulate past it.
    stranded_openers = {
        "anyone", "someone", "everyone", "nobody", "somebody", "everybody",
        "anybody", "something", "anything", "nothing", "everything",
        "him", "her", "them", "us", "me"}
    spans: list[tuple[int, int]] = []
    start = lo
    for bi, b in enumerate(bounds[1:], start=1):
        length = b - start
        last_core = _word_core(en_words[b - 1])
        next_core = _word_core(en_words[b]) if b < hi else ""
        # A dash after a 1-3 word fragment is inside the phrase ("anyone -
        # ever;"), not Sahih's clause-separating dash ("...towns - it is
        # for Allah..."): never emit a span ending there (except at the
        # slice end, where the tail-fold below owns the fragment).
        dash_fragment = (b < hi
                         and set(en_words[b - 1]) <= {"-", "\u2013", "\u2014"}
                         and b - bounds[bi - 1] < 4)
        if dash_fragment:
            continue
        # A caption must never END on Sahih's standalone dash either
        # ("And the companions of the left -" measured on 56:41, 6 words):
        # when the words before the dash are a short fragment (<= 6), the
        # dash separates clauses INSIDE one displayed phrase — accumulate
        # past it. A longer complete clause before the dash ("...from
        # them - you did not spur..." 59:6, 10 words) still emits there;
        # the display cleaner drops the trailing dash token itself.
        if b < hi and set(en_words[b - 1]) <= {"-", "\u2013", "\u2014"} \
                and (b - 1 - start) <= 6:
            continue
        # A fresh noun phrase (article / capitalised word) after a comma is
        # a phrase worth showing on its own even at 4-5 words: "They will
        # say, \"Yes,\" | a warner had come to us" — accumulating to 6 words
        # swallowed the warner phrase into the first cue (67:9). A pronoun
        # subject after a subordinate clause ("If you are expelled, | we
        # will surely leave...") is NOT: that comma is mid-sentence. Nor is
        # the capitalised pronoun "I" inside a quotation ("He will say,
        # \"Oh, I wish I had sent..." 89:24 emitted `He will say, "Oh,`
        # alone on screen because `I` looked like a fresh noun phrase).
        fresh_np = (b < hi
                    and (next_core in {"a", "an", "the"}
                         or (en_words[b][:1].isupper() and next_core != "i"
                             and not _strong_end(en_words[b - 1]))))
        if b == hi or (length >= 6 and last_core not in continues
                       and next_core not in stranded_openers) or (
                _strong_end(en_words[b - 1]) and length >= 4) or (
                length >= 4 and fresh_np and last_core not in continues
                and next_core not in stranded_openers):
            spans.append((start, b))
            start = b
    # Fold a short FINAL tail back only when the slice reaches the ayah's
    # end: in a cropped run slice (a repeat, a mid-ayah clip) the last
    # fragment belongs to the NEXT run, and folding it here collapsed the
    # whole slice into one span that never advanced (59:23 run 1).
    if (len(spans) > 1 and spans[-1][1] - spans[-1][0] < 4
            and hi >= len(en_words)):
        spans[-2:] = [(spans[-2][0], spans[-1][1])]

    # Split the longest span until there are enough phrases to advance every
    # ~2 cues. Never cut near a function word or inside a bracketed gloss.
    while len(spans) < min_spans:
        longest = max(spans, key=lambda s: s[1] - s[0])
        cut = _split_span(en_words, *longest)
        if cut is None:
            break
        spans.remove(longest)
        spans.extend([(longest[0], cut), (cut, longest[1])])
        spans.sort()

    # A cut can still land on a pronoun/helper ("... Indeed, I"). Shift that
    # boundary back so neither caption ends on a half phrase — but only when
    # the word before it is a real ending. Shifting back through a run of
    # weak words ("...best of what they did" -> did -> they -> what -> of)
    # walks the boundary INTO the clause and strands the caption on "of"
    # (measured on 24:38); there, merge the spans instead — the clause
    # simply does not split cleanly at that point.
    for _ in range(len(spans) * 2):
        fixed = False
        for i in range(len(spans) - 1):
            a, b = spans[i]
            if _ends_clause(en_words[b - 1]):
                continue  # a sentence/clause break is a complete ending
            word = en_words[b - 1].strip("[]()\"'“”‘’.,;:!?-").lower()
            if word in _EN_DANGLING or word in _EN_LIGHT:
                prev_word = (en_words[b - 2].strip("[]()\"'“”‘’.,;:!?-").lower()
                             if b - a > 1 else "")
                if b - a > 4 and prev_word not in _EN_DANGLING \
                        and prev_word not in _EN_LIGHT:
                    spans[i] = (a, b - 1)
                    spans[i + 1] = (b - 1, spans[i + 1][1])
                else:
                    spans[i:i + 2] = [(a, spans[i + 1][1])]
                fixed = True
                break
        if not fixed:
            break
    return spans


def _exact_partition(en_words: list[str], lo: int, hi: int,
                     items: list[tuple[dict, int, int]],
                     ar_en_pos: list[int] | None, first: int,
                     last: int, n_ar: int) -> list[tuple[int, int]] | None:
    """Partition en_words[lo:hi] so each cue's English STOPS at the
    translation of its last recited Arabic word.

    This is the QuranCaption trim model (subtitle translation trimmed to
    exactly the Arabic words in the subtitle): boundaries target
    `ar_en_pos[last_word] + 1` per cue, chosen by a small DP that trades
    exact-stop alignment (3.0/word off target) against cut quality
    (dangling/light endings +6/+3, clause punctuation -2, inside a
    bracketed gloss +25, one-word chunks +1.5). The DP may shift a
    boundary 1-2 words to avoid ending on "the/of" when the Arabic stops
    at a function word, but alignment dominates: the English never trails
    or spoils by more than a word or two. Without gloss data the targets
    fall back to proportional positions. Returns one (a, b) per cue, or
    None when the slice cannot cover every cue (caller falls back to
    held clause spans)."""
    k = len(items)
    n_en = len(en_words)
    width = hi - lo
    if k <= 0 or width < k or n_en == 0:
        return None
    if ar_en_pos is not None and len(ar_en_pos) == n_ar:
        def target(b: int) -> int:
            return min(max(ar_en_pos[b - 1] + 1, lo + 1), hi)
    else:
        span_ar = max(1, last - first)
        def target(b: int) -> int:
            return min(max(lo + round((b - first) * width / span_ar), lo + 1), hi)
    targets = [target(b) for (_c, _a, b) in items]
    targets[-1] = hi

    # Bracket depth at every position (never cut inside "[...]" if avoidable).
    depth = [0] * (n_en + 1)
    for j in range(1, n_en + 1):
        depth[j] = depth[j - 1] + en_words[j - 1].count("[") - en_words[j - 1].count("]")

    def cut_cost(j: int) -> float:
        if j >= hi:
            return 0.0
        w = en_words[j - 1]
        c = -2.0 if _ends_clause(w) else 0.0
        core = _word_core(w)
        if core in _EN_DANGLING:
            c += 6.0
        elif core in _EN_LIGHT:
            c += 3.0
        if depth[j] != depth[lo]:
            c += 25.0
        return c

    INF = float("inf")
    # dp over cues; window transitions around the previous target.
    prev_dp: dict[int, float] = {lo: 0.0}
    parents: list[dict[int, int]] = []
    for i in range(k):
        t = targets[i]
        lo_j = lo + i + 1 if i else lo + 1
        hi_j = hi - (k - 1 - i)
        if i == k - 1:
            lo_j = hi_j = hi
        cur: dict[int, float] = {}
        par: dict[int, int] = {}
        pt = targets[i - 1] if i else lo
        for j in range(lo_j, hi_j + 1):
            best = INF
            best_p = None
            for pj, pc in prev_dp.items():
                if pj >= j:
                    continue
                if abs(pj - pt) > 8 and i:
                    continue
                c = pc + cut_cost(j) + (1.5 if j - pj == 1 else 0.0)
                if i < k - 1:
                    c += 3.0 * abs(j - t)
                if c < best:
                    best = c
                    best_p = pj
            if best_p is not None:
                cur[j] = best
                par[j] = best_p
        if not cur:
            return None
        parents.append(par)
        prev_dp = cur
    if hi not in prev_dp:
        return None
    bounds = [hi]
    j = hi
    for i in range(k - 1, -1, -1):
        j = parents[i][j]
        bounds.append(j)
    bounds.reverse()
    return [(bounds[i], bounds[i + 1]) for i in range(k)]


def _clean_cue_en(words: list[str]) -> str:
    """Drop trailing display debris from one cue's English slice.

    Measured on fresh clips (2026-12-11): a slice ending in stray quote
    tokens (68:28 `'Why do you not exalt [Allah]?' "`), a trailing
    standalone dash, or a bracketed helper gloss with no terminal
    punctuation ("For the companions of the right [who are]" — Sahih's
    sentence continues into the next ayah, so the bracket reads cut off)
    all look broken on screen even though the slice boundaries are right.
    Only trailing debris is removed; a bracket group carrying content
    words ("[to record].") or closing punctuation is kept."""
    out = list(words)
    while len(out) > 1 and set(out[-1]) <= set("\"'‘’“”"):
        out.pop()
    while len(out) > 1 and set(out[-1]) <= {"-", "\u2013", "\u2014"}:
        out.pop()
    while len(out) > 1 and out[-1].endswith("]"):
        j = len(out) - 1
        while j >= 0 and "[" not in out[j]:
            j -= 1
        if j < 0:
            break
        group = [_word_core(w) for w in out[j:]]
        if group and all(w in _EN_DANGLING or w in _EN_LIGHT for w in group):
            del out[j:]
        else:
            break
    return " ".join(out)


def _qud_cue_english(segments: list[dict], texts_ar: dict,
                     texts_en: dict) -> None:
    """Assign each cue its own slice of the ayah translation, once, at the
    final cue granularity. Shared by the QUD, provider (Groq/Gemini) and
    local paths so every engine shows the same English for the same cues.

    Each cue's canon Arabic words locate it in the ayah (a repeat restarts
    at its own words). Primary model (2026-12-10, user-approved reversal of
    exact-stop): the English TRANSLATES THE ARABIC TEXT ON SCREEN. The
    run's translation is partitioned into complete clauses
    (`_clause_spans`) and each cue shows the whole clause its Arabic words
    belong to (`_assign_spans_to_cues`, anchored on the gloss-mapped
    position of the cue's last Arabic word) — cues inside one clause share
    it, held for ~2 cues, then the English advances. The superseded
    exact-stop model (`_exact_partition`) cut every cue's English at the
    translation of its last recited word, i.e. it translated the VOICE
    timing: whenever a breath phrase ended mid-sentence the caption ended
    mid-sentence ("Who feared the Most" / "Merciful...", "and on the",
    "to him, and" — 13/114 dangling endings measured on a fresh Qaf clip
    against the reference's complete-clause captions). Exact-stop survives
    only as the fallback for a slice the clause model cannot cover.
    Doing this at the cue level (not per phrase, then again per cue) is
    what keeps a breath-split piece from ending the translation on a bare
    "He"/"the" — the clause assignment can move across the whole sentence
    instead of within one phrase slice. Runs of cues that do NOT continue
    in canon (a repeat) start their translation over, which is what the
    reciter is doing. Openers at ayah 0 carry their complete opener
    translation; wordless bridges keep whatever English earlier stages
    gave them."""
    runs: list[tuple[tuple[int, int], list[tuple[dict, int, int]]]] = []
    key = None
    canon: list[str] = []
    cursor = 0
    for cue in segments:
        words = (cue.get("text_ar") or "").split()
        surah, ayah = int(cue.get("surah") or 0), int(cue.get("ayah") or 0)
        if words and surah >= 1 and ayah in (0, 1):
            # Openers (takbir / isti'adha at ayah 0, the Bismillah shown as
            # ayah 1 of the following surah — 50:1 on the Qaf test clip,
            # 1:1 on the QUD path) are not placed by the run machinery
            # below — the Bismillah cues' Arabic spelling often differs
            # from canon 1:1 by a mark (_find_canon_seq misses, cue keeps
            # stale/empty English), and leaving their phrase-level English
            # in place chopped them mid-sentence ("I seek refuge" / "in
            # Allah from the accursed Satan." on the Qaf test clip). The
            # English translates the Arabic opener, so every cue reciting
            # part of it carries the opener's COMPLETE translation, held
            # like a clause span. Matching is on the Arabic words: only
            # the Bismillah itself has بِسْمِ ٱللَّهِ… as an ayah-1 text.
            norm = [_normalize(w) for w in words]
            matched_en = None
            for kind, canon_words, _raw_ar, raw_en in OPENERS:
                if (kind == "bismillah") != (ayah == 1):
                    continue
                if any(canon_words[s:s + len(norm)] == norm
                       for s in range(len(canon_words) - len(norm) + 1)):
                    matched_en = (texts_en.get("1:1") or raw_en) \
                        if kind == "bismillah" else raw_en
                    break
            if matched_en is not None:
                cue["text_en"] = matched_en
                key = None
                continue
            if ayah == 0:
                key = None
                continue
            # Ayah-1 cue whose words are not the Bismillah: fall through to
            # the run machinery like any other ayah.
        if not words or surah < 1 or ayah < 1:
            key = None
            continue
        k = (surah, ayah)
        if k != key:
            canon = (texts_ar.get(f"{surah}:{ayah}") or "").split()
            cursor = 0
            key = k
        a = cursor
        if canon[a:a + len(words)] != words:
            a = _find_canon_seq(canon, words)
            if a is None:      # opener text living outside the ayah's canon
                key = None
                continue
        b = a + len(words)
        if runs and runs[-1][0] == k and runs[-1][1][-1][2] == a:
            runs[-1][1].append((cue, a, b))
        else:
            runs.append((k, [(cue, a, b)]))
        cursor = b

    glosses = load_word_glosses()
    for (surah, ayah), items in runs:
        en_words = (texts_en.get(f"{surah}:{ayah}") or "").split()
        n_ar = len((texts_ar.get(f"{surah}:{ayah}") or "").split())
        if not en_words or not n_ar:
            continue
        first, last = items[0][1], items[-1][2]
        gl = glosses.get(f"{surah}:{ayah}")
        ar_en_pos = None
        if gl and len(gl) == n_ar:
            lo, hi = _run_english_edges(en_words, gl, n_ar, first, last)
            ar_en_pos = _ar_to_en_pos(gl, en_words, n_ar)
        else:
            f = min(round(first * len(en_words) / n_ar), len(en_words) - 1)
            l = max(f + 1, round(last * len(en_words) / n_ar))
            # Outer edges keep whole clauses: a clip starting mid-ayah must
            # not begin its translation mid-sentence.
            f = min(_en_clause_span(en_words, f, f + 1)[0], l - 1)
            l = _en_clause_span(en_words, max(f, l - 1), l)[1]
            lo, hi = f, l

        k = len(items)
        # Primary model: complete clauses translating the Arabic on screen,
        # advancing about every two cues. Cues reciting inside one clause
        # share its whole translation instead of each getting a slice cut
        # at its last word ("There is no deity" / "except You;" / "the
        # Most" under exact-stop). The assignment is anchored on each
        # cue's canon Arabic range via the gloss map, so the English a cue
        # shows is the translation OF ITS ARABIC WORDS' clause — narration
        # timing no longer decides where the English sentence may end.
        spans = _clause_spans(en_words, lo, hi, min_spans=max(2, (k + 1) // 2))
        while len(spans) > k:  # every phrase must be shown at least once
            i = min(range(len(spans) - 1),
                    key=lambda j: spans[j + 1][0] - spans[j][0])
            spans[i:i + 2] = [(spans[i][0], spans[i + 1][1])]
        if spans:
            assign = _assign_spans_to_cues(
                items, spans, lo, hi, last - first, ar_en_pos, first,
                reaches_end=last >= n_ar)
            rngs = _cue_display_ranges(items, spans, assign, ar_en_pos, lo, hi)
            for i, (cue, _a, _b) in enumerate(items):
                s0, s1 = rngs[i]
                cue["text_en"] = _clean_cue_en(
                    en_words[spans[s0][0]:spans[s1][1]])
            continue

        # Fallback (a slice the clause model cannot cover): exact-stop
        # partition — each cue's English ends at the translation of its
        # last recited Arabic word. Slice edges come from the gloss map
        # (pos of first/last recited word), bounded by the phrase-expanded
        # edges above; full-ayah runs span 0..n.
        exact = None
        if ar_en_pos is not None:
            elo = 0 if first == 0 else ar_en_pos[first]
            # The gloss map points at the first CONTENT word of the run's
            # first word; its function words (conjunction/auxiliary/
            # pronoun/preposition/article — "you did not spur", "it was by
            # permission") belong to the same phrase and come first.
            _head_funcs = {
                "and", "but", "so", "or", "nor", "then", "not", "never",
                "did", "do", "does", "was", "is", "are", "were", "be",
                "been", "has", "have", "had", "will", "would", "shall",
                "should", "can", "could", "may", "might", "must",
                "you", "he", "she", "it", "they", "we", "i",
                "by", "from", "to", "of", "for", "with", "in", "on", "at",
                "upon", "into", "over", "under", "among", "between",
                "through", "about", "against", "without", "within",
                "during", "before", "after", "the", "a", "an"}
            steps = 0
            while (elo > lo and steps < 4
                   and _word_core(en_words[elo - 1]) in _head_funcs):
                elo -= 1
                steps += 1
            elo = max(lo, min(elo, hi - 1))
            ehi = len(en_words) if last >= n_ar else min(
                hi, max(elo + 1, ar_en_pos[last - 1] + 1))
            exact = _exact_partition(en_words, elo, ehi, items, ar_en_pos, first, last, n_ar)
            if exact is not None:
                for (cue, _a, _b), (ca, cb) in zip(items, exact):
                    cue["text_en"] = _clean_cue_en(en_words[ca:cb])


def _ar_to_en_pos(gloss: list[str], en_words: list[str],
                  n_ar: int) -> list[int]:
    """Monotone map: canon Arabic word index -> English word index (word-level
    gloss evidence). Unmatched words interpolate; result non-decreasing. This is
    the pivot Quran Caption calls 'trim translation to match recited Arabic'.
    It cannot fix translations that reorder words; callers keep monotone +
    gap-free ordering as a safety net."""
    n_en = len(en_words)
    if n_ar <= 0 or n_en <= 0:
        return [0] * max(0, n_ar)
    gstems = [set(_wbw_stem(t) for t in _wbw_norm(g)) for g in gloss]
    estems = [_en_stems(w) for w in en_words]
    NEG = float("-inf")
    dp = [[NEG] * (n_en + 1) for _ in range(n_ar + 1)]; dp[0][0] = 0.0
    bt = [[None] * (n_en + 1) for _ in range(n_ar + 1)]
    for i in range(n_ar + 1):
        for j in range(n_en + 1):
            if i == 0 and j == 0:
                continue
            best = NEG; back = None
            if i > 0 and j > 0:
                sc = 1.0 if estems[j - 1] & gstems[i - 1] else -0.35
                if dp[i - 1][j - 1] + sc > best:
                    best = dp[i - 1][j - 1] + sc; back = (i - 1, j - 1)
            if i > 0 and dp[i - 1][j] - 0.12 > best:
                best = dp[i - 1][j] - 0.12; back = (i - 1, j)
            if j > 0 and dp[i][j - 1] - 0.12 > best:
                best = dp[i][j - 1] - 0.12; back = (i, j - 1)
            dp[i][j] = best; bt[i][j] = back
    assigned: list[int | None] = [None] * n_ar
    i, j = n_ar, n_en
    while i > 0 or j > 0:
        prev = bt[i][j]
        if prev is None:
            break
        pi, pj = prev
        if pi == i - 1 and pj == j - 1:
            assigned[i - 1] = j - 1
        i, j = pi, pj
    known = [(k, a) for k, a in enumerate(assigned) if a is not None]
    for i in range(n_ar):
        if assigned[i] is None:
            left = max([k for k, _ in known if k < i], default=-1)
            right = min([k for k, _ in known if k > i], default=n_ar)
            lj = assigned[left] if left >= 0 else 0
            rj = assigned[right] if right < n_ar else n_en - 1
            assigned[i] = (round(lj + (rj - lj) * (i - left) / (right - left))
                           if right > left + 1 else lj)
    out: list[int] = []; last = 0
    for a in assigned:
        a = max(last, min(int(a or 0), n_en - 1)); out.append(a); last = a
    return out


def _cue_display_ranges(items: list[tuple[dict, int, int]],
                        spans: list[tuple[int, int]],
                        assign: list[int],
                        ar_en_pos: list[int] | None,
                        lo: int, hi: int) -> list[tuple[int, int]]:
    """Inclusive span-index range each cue must display.

    `_assign_spans_to_cues` ends a cue's English at the clause containing its
    LAST recited word, which is right for a cue inside one clause but loses
    the translation of the words before it when the first cue of a run recites
    across clauses — a fast repeat lump (50:45 words 1-8: "most knowing of
    what they say, and you are not over them a tyrant.") showed only the
    second clause, and 21:87's repeated passage hid its whole first sentence.
    When the run's first cue's first word sits in an earlier span, that cue
    displays the union of every span from there through its assigned end
    (the spans partition the run's English contiguously, so the union is one
    clean slice). Later cues in the run need no union: the assignment's
    +1-per-cue staircase already guarantees the earlier span was shown.
    The assigned end span is NOT extended by the last word's gloss: reordered
    words ("قد" = "had", after "a warner") land mid-span and the span-0 guard
    intentionally keeps a first cue from swallowing them. A rolling floor
    keeps the displayed start from ever moving backwards on screen."""
    if not items or not spans:
        return []

    def span_of(pos: int) -> int | None:
        pos = min(max(int(pos), lo), hi - 1)
        for s, (sa, sb) in enumerate(spans):
            if sa <= pos < sb:
                return s
        return None

    out: list[tuple[int, int]] = []
    floor = 0
    for i, (_cue, a, b) in enumerate(items):
        idx = assign[i] if i < len(assign) else len(spans) - 1
        s0 = s1 = idx
        if (i == 0 and ar_en_pos is not None and b > a
                and 0 <= a < len(ar_en_pos)):
            p = span_of(ar_en_pos[a])
            if p is not None:
                s0 = min(s0, p)
        s0 = max(0, min(s0, len(spans) - 1), floor)
        s1 = max(s0, min(s1, len(spans) - 1))
        out.append((s0, s1))
        floor = s1
    return out


def _assign_spans_to_cues(items: list[tuple[dict, int, int]],
                          spans: list[tuple[int, int]],
                          lo: int, hi: int, n_ar_span: int,
                          ar_en_pos: list[int] | None = None,
                          first: int = 0,
                          reaches_end: bool = True) -> list[int]:
    """Which English span each Arabic cue shows. Cue-count order alone misplaces
    English when a short Arabic cue ends a clause (41:31: `...الأخرةۖ` would jump
    to the next clause). Use the recited Arabic range `_a`,`_b` per cue: anchor
    on the gloss-mapped position of its last word, pick the containing span,
    and keep the result monotone with every span shown at least once.
    `n_ar_span` = canon words in this run (recitation order); `lo`,`hi` =
    English slice for the run."""
    k = len(items)
    m = len(spans)
    if k <= 0 or m <= 0:
        return []
    baseline = [(i * m) // k for i in range(k)]
    if m == 1:
        return [0] * k
    n_ar_span = max(1, n_ar_span)
    width = max(1, hi - lo)
    raw: list[int] = []
    for i, (_cue, a, b) in enumerate(items):
        if b <= a:
            raw.append(baseline[i])
            continue
        # Anchor on the cue's LAST recited word, not its centre. The centre
        # lagged the voice by a full phrase whenever a clause boundary fell
        # inside the cue (measured on 59:23/59:24: the screen still showed
        # "the Sovereign," while the reciter finished the names, and the
        # next phrase appeared a cue late). By the end of the cue the
        # translation of its last word has been on screen — the English
        # never trails the Arabic it describes.
        if (ar_en_pos is not None and 0 <= a < len(ar_en_pos)
                and 0 < b <= len(ar_en_pos)):
            anchor = float(min(max(ar_en_pos[b - 1], lo), hi - 1))
        else:
            centre_ar = (a + b) / 2.0 - items[0][1]
            anchor = lo + (centre_ar / n_ar_span) * width
        idx = m - 1
        for s, (sa, sb) in enumerate(spans):
            if sa <= anchor < sb:
                idx = s
                break
        else:
            idx = min(m - 1, max(0, int((anchor - lo) / width * m)))
        raw.append(idx)
    # Repair to a monotone, gap-free cover of 0..m-1 (same invariants the
    # previous (i*m)//k satisfied; concatenating cues still reproduces the
    # translation slice in order, with short phrases held across cues).
    # The evidence is trusted in BOTH directions: the old baseline cap
    # (`min(raw, baseline)`) only ever held English back, so a run whose
    # first clause was recited in few cues lagged a whole clause behind the
    # voice. Monotonicity + the +1-per-cue step + the final-span repair
    # below still guarantee no span is skipped. The first cue may start one
    # span in (a slice whose head expanded past the run's first phrase);
    # more than that means the anchor evidence is not to be trusted here.
    # A run reciting the ayah from its first word always opens on span 0:
    # gloss-map noise at the head ("the One Who" -> EN word 10 on 59:23)
    # must not skip the ayah's opening phrase. Exceptions for long grouped
    # cues (a repeat lump covering >6 canon words, or >4 whose anchor
    # evidence lands two spans in): forcing span 0 there shows the ayah's
    # first phrase over a whole repeated passage while the voice is
    # already a clause ahead (measured: 2:62 groq lump, 21:87 repeat cue,
    # 22:31 repeat cue whose evidence lands on span 2 — capping it at
    # span 1 still lagged the voice by a clause).
    if first == 0:
        if items[0][2] > 6:
            pass  # long first cue: the anchor evidence stands
        elif items[0][2] > 4 and raw[0] >= 2:
            raw[0] = 1
        else:
            raw[0] = 0
    else:
        raw[0] = min(raw[0], 1)
    for i in range(1, k):
        raw[i] = max(raw[i - 1], min(raw[i], raw[i - 1] + 1, m - 1))
    # Force the final span only when the run actually recites to the ayah's
    # end. A partial run whose slice was expanded to the ayah end (19:90
    # run 1: words 0-5 of 9, slice walked to word 16) must NOT jump to the
    # last span on its final cue — that showed "and the mountains collapse"
    # while the reciter was still on "and the earth splits open".
    if k >= m and reaches_end:
        raw[k - 1] = m - 1
    # Backward clamp: each cue must sit within [next-1, next]. The previous
    # repair (backward min, then forward max) re-broke the step limit and
    # SKIPPED a span whenever the evidence jumped two spans at the last cue
    # (59:8: "[there is also a share]." was never shown). Clamping from the
    # end raises earlier cues into a staircase instead of skipping.
    for i in range(k - 2, -1, -1):
        raw[i] = min(max(raw[i], raw[i + 1] - 1), raw[i + 1])
    return raw


def _qud_breath_runs(silence_runs, words) -> list[tuple[float, float]]:
    """Silence runs that are real breaths (word-timestamp evidence wins).

    Used by every path's final padding: the VAD can miss whole passages of
    quiet/fast recitation (measured: 24.3 s of detected "silence" over
    recited words on the Alkhalaf Muddaththir clip — padding then pushed
    every cue start to the far edge of the gap and squeeze-carried seven
    ayahs into one cue). Provider/local paths pass their ASR word stamps.

    QUD's word times are phoneme-accurate, so a VAD dip while one of its words
    is already sounding is NOT a breath — the reciter is holding a vowel or
    articulating through a short energy dip. The live host feeds the extracted
    Opus soundtrack to the VAD, which measures a 0.42 s dip at 39.646 that
    overlaps the word أَنَّهُم (QUD 40.09-41.52); the original MP3 does not.
    Trimming at that dip threw away the whole word and left 1.8 s of voiced
    recitation with no caption on screen. Only runs that are long enough AND
    not covered by a sounding QUD word are safe to treat as pauses."""
    runs = sorted(silence_runs or [])
    if not runs:
        return []
    spans = [(float(w.get("start", 0.0)), float(w.get("end", 0.0)))
             for w in (words or []) if "start" in w and "end" in w]
    out: list[tuple[float, float]] = []
    for s, e in runs:
        if e - s < SILENCE_SPLIT:
            continue
        length = e - s
        # A word sounding across most of the dip (or through it) proves the
        # reciter is still voicing — the energy gate misread a held vowel. A
        # word that merely clips the onset (< half the dip) does NOT: a real
        # breath often starts inside an over-long word stamp.
        if any(ws <= s + 0.05 and
               (we >= e - 0.05 or
                min(we, e) - max(ws, s) >= 0.5 * length)
               for ws, we in spans):
            continue
        # Union coverage: several QUD words sounding through most of the dip
        # also prove voicing, even when none of them starts before it. The
        # VAD can miss quiet onsets entirely (measured on the
        # qurancaptions.com demo clip: a "silence" 2.9-4.35 s spans the
        # recited words علّم (3.3-4.1) and القرآن (4.1-6.3) — treating it as
        # a breath pushed the 55:2 cue's start mid-word and squeezed the
        # whole 55:4 cue out of existence, absorbing it into 55:5). A real
        # breath has near-zero word coverage: at most an over-long stamp
        # clipping its onset.
        covered = 0.0
        cur_s = cur_e = None
        for ws, we in sorted(spans):
            lo_i, hi_i = max(ws, s), min(we, e)
            if hi_i <= lo_i:
                continue
            if cur_s is None:
                cur_s, cur_e = lo_i, hi_i
            elif lo_i <= cur_e:
                cur_e = max(cur_e, hi_i)
            else:
                covered += cur_e - cur_s
                cur_s, cur_e = lo_i, hi_i
        if cur_s is not None:
            covered += cur_e - cur_s
        if covered > 0.6 * length + 0.02:
            continue
        out.append((s, e))
    return out


def _qud_trim_silence_overhang(segments: list[dict], silence_runs) -> list[dict]:
    """Cut a cue back to the silence onset when its end reaches past a measured
    breath. QUD's word durations can absorb the trailing pause into the last
    word (measured: a 0.49 s breath at 44.25 sat inside a cue ending 44.77,
    i.e. the previous words stayed on screen while the reciter breathed).
    Only cues that STRADDLE the run are touched — a cue already ending before
    it is left alone, and a start inside a run is handled by padding.

    Callers MUST pass only real breaths (`_qud_breath_runs`): a dip inside a
    QUD word is articulation, and trimming there would blank voiced text."""
    if not silence_runs:
        return segments
    runs = sorted(silence_runs)
    for seg in segments:
        a, b = seg["start"], seg["end"]
        for rs, _re in runs:
            if b <= rs:
                break
            if a < rs < b:
                seg["end"] = round(rs, 3)
                break
    return segments


def segments_from_qud_alignment(
    qud_segments: list[dict],
    silence_runs: list | None = None,
    raw_segs: list[tuple[float, float]] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build caption segments straight from a QUD aligner response.

    QUD already tells us WHICH words were recited and WHEN (ayah + word refs
    and phoneme-accurate word times), so there is no detector, no chain-hole
    filling and no VAD snapping: the display text is our canon text sliced to
    exactly the recited words, repeats become their own captions, and a held
    madd is already inside its word's duration (trust_times).

    Returns (segments, words) where words are absolute-time {text,start,end}
    entries in recitation order (repeats included)."""
    from backend.providers.qud import QudUnavailable

    texts_ar = load_ayah_texts()
    texts_en = load_english_texts()

    base: list[tuple[dict, list[dict]]] = []
    words_out: list[dict] = []

    try:
        for qs in qud_segments or []:
            if not isinstance(qs, dict):
                continue
            seg_words = qs.get("words") or []
            if not seg_words:
                continue
            try:
                t0 = float(qs.get("time_from") or 0.0)
            except (TypeError, ValueError):
                t0 = 0.0
            kind = str(qs.get("kind") or "quran").strip().lower()
            if kind == "special":
                base.extend(_qud_special_pieces(
                    qs, seg_words, t0, texts_ar, texts_en))
                continue
            for surah, ayah, ws in _qud_ayah_pieces(seg_words, t0, texts_ar):
                ws.sort(key=lambda w: float(w["start"]))
                cpos = [w["_cpos"] for w in ws]
                text_ar, text_en = _trim_texts(
                    texts_ar.get(f"{surah}:{ayah}") or "",
                    texts_en.get(f"{surah}:{ayah}") or "",
                    (min(cpos), max(cpos) + 1))
                seg = {
                    "surah": surah,
                    "ayah": ayah,
                    "start": round(float(ws[0]["start"]), 3),
                    "end": round(max(float(w["end"]) for w in ws), 3),
                    "text_ar": text_ar,
                    "text_en": text_en,
                }
                words_out.extend(ws)
                base.append((seg, ws))
    except ValueError as exc:
        raise QudUnavailable(str(exc)) from exc

    if not base:
        raise QudUnavailable("QUD returned no usable segments")

    _qud_retag_leading_opener(base)

    segments: list[dict] = []
    for seg, ws in base:
        cpos = [w.get("_cpos") for w in ws]
        segments.extend(_phrase_split(
            seg, ws, silence_runs, raw_segs, cpos, trust_times=True))
    segments.sort(key=lambda s: s["start"])
    segments = subdivide_word_cues(
        segments, words_out, silence_runs, raw_segs, trust_times=True)
    _qud_cue_english(segments, texts_ar, texts_en)
    # A caption blanks for a BREATH, not for a VAD dip inside a QUD word. The
    # phoneme-accurate word stamps are the stronger evidence: on the live host
    # the Opus soundtrack's dips at 39.65 / 160.38 / 298.17 / 306.17 overlap
    # recited words, and trimming there blanked up to 2.1 s of voiced audio.
    breaths = _qud_breath_runs(silence_runs, words_out)
    segments = _qud_trim_silence_overhang(segments, breaths)
    segments = apply_sync_padding(segments, breaths)
    for s in segments:
        s.pop("_ws", None)
    words_out.sort(key=lambda w: float(w["start"]))
    for w in words_out:
        w.pop("_cpos", None)
    return segments, words_out
