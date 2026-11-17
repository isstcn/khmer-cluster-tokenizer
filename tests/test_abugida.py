"""Unit tests for the cross-script orthography layer (``khmertok.abugida``).

The audit in Experiment 2b is only meaningful if the generalised predicate
agrees with the Khmer one on Khmer text, so that is tested here against the
real corpus rather than asserted in prose.

Run directly (``python tests/test_abugida.py``) or under pytest.
"""
from __future__ import annotations

import json
import os
import sys

import regex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import abugida as A, orthography as O      # noqa: E402
from khmertok.data import normalize                      # noqa: E402

# one real word per script, each containing at least one combining mark
SAMPLES = {
    "th": ["กรุงเทพมหานคร", "น้ำ", "ผู้"],
    "lo": ["ກິນ", "ນ້ຳ", "ສະບາຍດີ"],
    "my": ["မြန်မာစာ", "ကျောင်း"],
    "hi": ["हिन्दी", "क्षत्रिय"],
    "bo": ["བོད་སྐད", "ཀྲུང་གོ"],
    "km": ["អក្សរខ្មែរ", "កម្ពុជា"],
}

#: script -> (fragment ending in a linker, fragment with a linker before a
#: non-base).  Only scripts that have a forward linker can produce these.
LINKER_CASES = {
    "km": ("\u1780\u17d2", "\u1780\u17d2\u17b6"),
    "my": ("\u1000\u1039", "\u1000\u1039\u102d"),
    "hi": ("\u0915\u094d", "\u0915\u094d\u093f"),
}


def test_profiles_have_coherent_inventories():
    for lang, p in A.PROFILES.items():
        assert p.bases and p.marks, lang
        assert p.linkers <= p.marks, lang
        assert not (p.bases & p.marks), lang
        assert p.script == A.SCRIPT_OF[lang]


def test_linkers_exist_only_where_the_script_has_one():
    assert A.LINKERS["Khmr"] == {0x17D2}
    assert A.LINKERS["Mymr"] == {0x1039}
    assert A.LINKERS["Deva"] == {0x094D}
    # Thai PHINTHU and Lao PALI VIRAMA cancel the preceding consonant, so they
    # are marks and not forward linkers; Tibetan has no virama at all.
    assert A.LINKERS["Thai"] == frozenset()
    assert A.LINKERS["Laoo"] == frozenset()
    assert A.LINKERS["Tibt"] == frozenset()
    assert 0x0E3A in A.PROFILES["th"].marks
    assert 0x0EBA in A.PROFILES["lo"].marks


def test_whole_words_are_legal_and_tile_exactly():
    for lang, words in SAMPLES.items():
        p = A.PROFILES[lang]
        for w in words:
            assert p.contains_script(w), (lang, w)
            spans = p.atom_spans(w)
            assert "".join(w[a:b] for a, b in spans) == w, (lang, w)
            assert spans[0][0] == 0 and spans[-1][1] == len(w)
            assert all(b == nxt for (_, b), (nxt, _) in zip(spans, spans[1:]))
            assert p.is_legal_fragment(w), (lang, w)


def test_every_atom_is_legal():
    """An atom is a renderable unit in every script, by definition.

    The atom is what CA-BPE uses as its base unit, so its legality is what makes
    IFR = 0 achievable by construction rather than by search.
    """
    for lang, words in SAMPLES.items():
        p = A.PROFILES[lang]
        for w in words:
            for a, b in p.atom_spans(w):
                frag = w[a:b]
                assert p.is_legal_fragment(frag), (lang, w, frag,
                                                   p.violation_codes(frag))


def test_repaired_atoms_are_legal_and_still_tile():
    """The unit CA-BPE merges over is legal even where UAX #29 is not.

    Khmer web text contains misplaced coeng, and #29 faithfully emits the
    unrenderable cluster that produces -- ``ខែ្`` for ``ខែ្មរ`` -- so the raw
    atom is illegal on real corpus text.  Repair merges that cluster forward
    with its neighbours; because merging never reorders or drops characters,
    the repaired atoms must still tile the input exactly.
    """
    dangling = "\u1781\u17c2\u17d2\u1798\u179a"          # ខែ្មរ -> ខែ្ + មរ
    p = A.PROFILES["km"]
    raw = p.atom_spans(dangling)
    assert any(frag.endswith("\u17d2") for frag in
               (dangling[a:b] for a, b in raw)), raw
    rep = p.repaired_atom_spans(dangling)
    assert len(rep) < len(raw)
    assert "".join(dangling[a:b] for a, b in rep) == dangling
    for a, b in rep:
        assert p.is_legal_fragment(dangling[a:b]), dangling[a:b]

    sentences = []
    path = os.path.join(ROOT, "data", "articles.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                # misplaced coeng is rare -- roughly one instance per 650
                # sentences in this snapshot -- so the sample has to be large
                # enough for the non-vacuity assertion below to mean anything
                if i >= 4000:
                    break
                rec = json.loads(line)
                if rec.get("split") == "test":
                    sentences.extend(rec["sentences"][:4])
    assert sentences
    n_repaired = 0
    for s in sentences:
        s = normalize(s)
        raw, rep = p.atom_spans(s), p.repaired_atom_spans(s)
        assert "".join(s[a:b] for a, b in rep) == s
        assert rep[0][0] == 0 and rep[-1][1] == len(s)
        assert all(b == nxt for (_, b), (nxt, _) in zip(rep, rep[1:]))
        n_repaired += len(raw) - len(rep)
        for a, b in rep:
            frag = s[a:b]
            if frag.strip():
                assert p.is_legal_fragment(frag), (s, frag,
                                                   p.violation_codes(frag))
    # the corpus does contain misplaced coeng, so the repair is not vacuous
    assert n_repaired > 0, n_repaired


def test_uax29_alone_undergroups_myanmar():
    """Raw UAX #29 is *not* a valid atom definition for Myanmar.

    Unicode gives U+102B, U+102C and U+1038 the grapheme-break property
    ``Other`` rather than ``SpacingMark``, so ``\\X`` breaks *before* these
    spacing signs even though they need a base.  21.7 % of the clusters in the
    Myanmar evaluation corpus are illegal for that reason alone, before any
    tokenizer is involved; :class:`ScriptProfile` rejoins them to their base.
    This is the same relation the Khmer coeng repair has to ``\\X``, which is
    why the repair is a general requirement and not a Khmer quirk.
    """
    undergrouped = {0x102B, 0x102C, 0x1038}
    p = A.PROFILES["my"]
    for w in ("\u1000\u102b", "\u1000\u102c", "\u1000\u1038"):
        raw = [(m.start(), m.end()) for m in regex.compile(r"\X").finditer(w)]
        assert len(raw) == 2, (w, raw)
        assert ord(w[raw[1][0]]) in undergrouped, w
        assert not p.is_legal_fragment(w[raw[1][0]:raw[1][1]]), w
        assert p.atom_spans(w) == [(0, len(w))], (w, p.atom_spans(w))
        assert p.is_legal_fragment(w), w
    # the other scripts need no rejoining: their clusters are already legal
    for lang in ("th", "lo", "hi", "bo"):
        q = A.PROFILES[lang]
        for word in SAMPLES[lang]:
            raw = [(m.start(), m.end()) for m in regex.compile(r"\X").finditer(word)]
            assert raw == q.atom_spans(word), (lang, word)


def test_orphan_marks_are_illegal_in_every_script():
    for lang, words in SAMPLES.items():
        p = A.PROFILES[lang]
        for w in words:
            cut = next((i for i, c in enumerate(w) if ord(c) in p.marks), None)
            assert cut is not None, f"{lang}: {w} has no combining mark"
            codes = p.violation_codes(w[cut:])
            assert codes and set(codes) & A.ORPHAN_CODES, (lang, w, codes)
            # the prefix keeps its base, so it can only be faulted for ending
            # on a linker whose base was just cut away
            assert not set(p.violation_codes(w[:cut + 1])) & A.ORPHAN_CODES


def test_dangling_and_misused_linkers():
    for lang, (dangling, misused) in LINKER_CASES.items():
        p = A.PROFILES[lang]
        assert "DANGLING_LINKER" in p.violation_codes(dangling) or \
               "DANGLING_COENG" in p.violation_codes(dangling), dangling
        codes = p.violation_codes(misused)
        assert "LINKER_NON_BASE" in codes or "COENG_NON_BASE" in codes, misused
    # scripts without a linker cannot produce these codes
    for lang in ("th", "lo", "bo"):
        p = A.PROFILES[lang]
        for w in SAMPLES[lang]:
            for i in range(1, len(w)):
                codes = set(p.violation_codes(w[:i]))
                assert not (codes & {"DANGLING_LINKER", "LINKER_NON_BASE",
                                     "DOUBLE_LINKER"}), (lang, w, i, codes)


def test_clusters_respect_the_scripts_own_units():
    # Devanagari conjunct, Myanmar stack and Tibetan subjoined letter each stay
    # inside one UAX #29 cluster rather than being split base/linker/base.
    assert len(A.PROFILES["hi"].atom_spans("\u0915\u094d\u0924")) == 1
    assert len(A.PROFILES["my"].atom_spans("\u1000\u1039\u1000")) == 1
    assert len(A.PROFILES["bo"].atom_spans("\u0f66\u0f90")) == 1
    # Thai and Lao keep a base with its vowel and tone marks
    assert len(A.PROFILES["th"].atom_spans("\u0e01\u0e34\u0e48")) == 1
    assert len(A.PROFILES["lo"].atom_spans("\u0e81\u0eb4\u0ec8")) == 1


def test_khmer_profile_delegates_to_the_khmer_module():
    p = A.PROFILES["km"]
    sentences = []
    path = os.path.join(ROOT, "data", "articles.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= 200:
                    break
                rec = json.loads(line)
                if rec.get("split") == "test":
                    sentences.extend(rec["sentences"][:5])
    sentences += SAMPLES["km"]
    assert sentences
    n_frag = 0
    for s in sentences[:200]:
        s = normalize(s)
        assert p.atom_spans(s) == O.atom_spans(s), s
        # every prefix of every atom, i.e. exactly the fragments a tokenizer
        # can produce by cutting inside a cluster
        for a, b in O.atom_spans(s):
            for k in range(a + 1, b + 1):
                frag = s[a:k]
                # the profile defaults to tier-1 only, the Khmer module to both
                # tiers, so compare them at each tier explicitly
                assert p.violations(frag) == O.violations(frag, tier2=False), frag
                assert (p.violations(frag, tier2=True)
                        == O.violations(frag, tier2=True)), frag
                n_frag += 1
            assert p.violations(s[a:b]) == O.violations(s[a:b], tier2=False)
    assert n_frag > 50, n_frag


def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:                       # pragma: no cover
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
