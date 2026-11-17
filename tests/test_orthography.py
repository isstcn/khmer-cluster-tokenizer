"""Unit tests for the Khmer orthography module.

Run with ``pytest tests/test_orthography.py`` or directly as a script.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from khmertok import orthography as O  # noqa: E402

# text, expected grapheme atoms, expected syllable atoms
ATOM_CASES = [
    ("ខ្មែរ", ["ខ្មែ", "រ"], ["ខ្មែរ"]),
    ("ន្លោះ", ["ន្លោះ"], ["ន្លោះ"]),
    ("ស្ត្រី", ["ស្ត្រី"], ["ស្ត្រី"]),
    ("ចន្លោះ", ["ច", "ន្លោះ"], ["ច", "ន្លោះ"]),
    ("ត្រី", ["ត្រី"], ["ត្រី"]),
    ("គ្រួសារ", ["គ្រួ", "សា", "រ"], ["គ្រួ", "សារ"]),
    ("កម្ពុជា", ["ក", "ម្ពុ", "ជា"], ["ក", "ម្ពុ", "ជា"]),
    ("អក្សរ", ["អ", "ក្ស", "រ"], ["អ", "ក្សរ"]),
    ("ក្រោយ", ["ក្រោ", "យ"], ["ក្រោយ"]),
]

# UAX #29 leaves a dangling coeng when the coeng follows a dependent vowel.
# (raw, UAX#29-conformant atoms, repaired atoms, coeng-fixed text)
MALFORMED_CASES = [
    ("ខែ្មរ", ["ខែ្", "ម", "រ"], ["ខែ្ម", "រ"], "ខ្មែរ"),
    ("ផៃ្ទ", ["ផៃ្", "ទ"], ["ផៃ្ទ"], "ផ្ទៃ"),
]

# A coeng that follows a *subscripted* base is spurious noise, not a misplaced
# coeng; the repair must leave it alone rather than invent a double subscript.
SPURIOUS_COENG_CASES = [
    ("ឆ្នាំ្ក", ["ឆ្នាំ្", "ក"], ["ឆ្នាំ្ក"], "ឆ្នាំ្ក"),
]

ILLEGAL_FRAGMENTS = ["្", "្ល", "ោះ", "ំ", "់រ", "្្", "្ញ", "ខែ្"]
LEGAL_FRAGMENTS = ["ខ្មែ", "ន្លោះ", "រ", "ក", "ជា", "ស្ត្រី", "ខ្មែរ", "០", "។"]


def test_grapheme_atoms() -> None:
    for text, exp_g, _ in ATOM_CASES:
        got = O.segment_atoms(text, "grapheme")
        assert got == exp_g, f"{text}: {got} != {exp_g}"
        assert "".join(got) == text, f"tiling failed for {text}"


def test_syllable_atoms() -> None:
    for text, _, exp_s in ATOM_CASES:
        got = O.segment_atoms(text, "syllable")
        assert got == exp_s, f"{text}: {got} != {exp_s}"
        assert "".join(got) == text, f"tiling failed for {text}"


def test_syllable_atoms_are_coarser() -> None:
    for text, _, _ in ATOM_CASES:
        g = len(O.segment_atoms(text, "grapheme"))
        s = len(O.segment_atoms(text, "syllable"))
        assert s <= g, f"{text}: syllable atoms ({s}) finer than grapheme ({g})"


def test_malformed_uax29_conformance() -> None:
    """Our G-atoms must reproduce UAX #29 even on malformed input."""
    for raw, exp_uax, _, _ in MALFORMED_CASES + SPURIOUS_COENG_CASES:
        assert O.segment_atoms(raw, "grapheme") == exp_uax, raw


def test_repair_makes_atoms_legal() -> None:
    for raw, _, exp_repair, _ in MALFORMED_CASES + SPURIOUS_COENG_CASES:
        got = O.repair_segment(raw, "grapheme")
        assert got == exp_repair, f"{raw}: {got} != {exp_repair}"
        for frag in got:
            assert O.is_legal_fragment(frag, tier2=False), f"{raw}: illegal {frag!r}"


def test_fix_misplaced_coeng() -> None:
    for raw, _, _, exp_fixed in MALFORMED_CASES:
        fixed, k = O.fix_misplaced_coeng(raw)
        assert fixed == exp_fixed, f"{raw}: {fixed} != {exp_fixed}"
        assert k == 1, f"{raw}: expected 1 repair, got {k}"
        # after repair the text segments cleanly with no dangling coeng
        for frag in O.segment_atoms(fixed, "grapheme"):
            assert O.is_legal_fragment(frag, tier2=False), f"{fixed}: illegal {frag!r}"


def test_spurious_coeng_is_not_repaired() -> None:
    for raw, _, _, exp_fixed in SPURIOUS_COENG_CASES:
        fixed, k = O.fix_misplaced_coeng(raw)
        assert fixed == exp_fixed, f"{raw}: {fixed} != {exp_fixed}"
        assert k == 0, f"{raw}: spurious coeng must not be 'repaired', got {k}"


def test_fix_misplaced_coeng_is_noop_on_wellformed() -> None:
    for text, _, _ in ATOM_CASES:
        fixed, k = O.fix_misplaced_coeng(text)
        assert fixed == text and k == 0, f"{text} changed to {fixed}"


def test_illegal_fragments_detected() -> None:
    for frag in ILLEGAL_FRAGMENTS:
        v = O.violations(frag, tier2=False)
        assert v, f"{frag!r} should be illegal"
        assert all(x.tier == O.Tier.HARD for x in v)


def test_legal_fragments_accepted() -> None:
    for frag in LEGAL_FRAGMENTS:
        v = O.violations(frag, tier2=False)
        assert not v, f"{frag!r} should be legal, got {[x.code for x in v]}"


def test_canonicalize_strips_invisible() -> None:
    raw = "ខ្មែ\u200bរ\u200c"
    out = O.canonicalize(raw)
    assert "\u200b" not in out and "\u200c" not in out


def test_double_coeng_and_non_base() -> None:
    codes = {v.code for v in O.violations("ក្្ខ", tier2=False)}
    assert "DOUBLE_COENG" in codes
    codes = {v.code for v in O.violations("ក្ា", tier2=False)}
    assert "COENG_NON_BASE" in codes


def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
