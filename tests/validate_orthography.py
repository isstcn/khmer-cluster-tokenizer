"""Validate the Khmer atom segmenter against Unicode UAX #29 grapheme clusters.

UAX #29 is the reference definition of a grapheme cluster, implemented here by
the ``regex`` module's ``\\X``.  Our G-atom segmentation must agree with it on
Khmer text; disagreement indicates a bug in the hand-written FSM.
"""
import json
import os
import sys

import regex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from khmertok import orthography as O  # noqa: E402

ARTICLES = os.path.join(ROOT, "data", "articles.jsonl")


def uax29(text: str) -> list[str]:
    return regex.findall(r"\X", text)


def check_hardcoded() -> None:
    cases = [
        # (text, expected G-atoms, expected S-atoms)
        ("ខ្មែរ", ["ខ្មែ", "រ"], ["ខ្មែរ"]),
        ("ន្លោះ", ["ន្លោះ"], ["ន្លោះ"]),
        ("ស្ត្រី", ["ស្ត្រី"], ["ស្ត្រី"]),
        ("ចន្លោះ", ["ច", "ន្លោះ"], ["ច", "ន្លោះ"]),
        ("ត្រី", ["ត្រី"], ["ត្រី"]),
        ("គ្រួសារ", ["គ្រួ", "សា", "រ"], ["គ្រួ", "សារ"]),
        ("កម្ពុជា", ["ក", "ម្ពុ", "ជា"], ["ក", "ម្ពុ", "ជា"]),
        ("អក្សរ", ["អ", "ក្ស", "រ"], ["អ", "ក្សរ"]),
    ]
    print("=== hardcoded cases ===")
    bad = 0
    for text, exp_g, exp_s in cases:
        got_g = O.segment_atoms(text, "grapheme")
        got_s = O.segment_atoms(text, "syllable")
        ok_g = got_g == exp_g
        ok_s = got_s == exp_s
        if not (ok_g and ok_s):
            bad += 1
        print(f"{text:10s} G={got_g} {'OK' if ok_g else 'FAIL exp=' + str(exp_g)}"
              f"   S={got_s} {'OK' if ok_s else 'FAIL exp=' + str(exp_s)}")
    print(f"hardcoded failures: {bad}")
    return bad


def corpus_agreement(n_sentences: int = 20000) -> None:
    print("\n=== UAX#29 agreement on real corpus ===")
    sent_count = 0
    total_atoms = 0
    mismatch_sents = 0
    mismatch_examples = []
    tiling_failures = 0
    with open(ARTICLES, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            for s in rec.get("sentences", []):
                s = O.canonicalize(s).strip()
                if not O.contains_khmer(s) or len(s) < 4:
                    continue
                mine = O.segment_atoms(s, "grapheme")
                ref = uax29(s)
                # our segmentation must tile the string exactly
                if "".join(mine) != s:
                    tiling_failures += 1
                total_atoms += len(mine)
                sent_count += 1
                if mine != ref:
                    mismatch_sents += 1
                    if len(mismatch_examples) < 6:
                        # locate first differing atom
                        diffs = [(a, b) for a, b in zip(mine, ref) if a != b]
                        mismatch_examples.append(
                            (s[:70], len(mine), len(ref), diffs[:3])
                        )
                if sent_count >= n_sentences:
                    break
            if sent_count >= n_sentences:
                break

    print(f"sentences checked      : {sent_count}")
    print(f"total G-atoms          : {total_atoms}")
    print(f"tiling failures        : {tiling_failures}")
    print(f"sentences disagreeing  : {mismatch_sents} "
          f"({100 * mismatch_sents / max(sent_count,1):.4f}%)")
    print(f"exact agreement rate   : "
          f"{100 * (1 - mismatch_sents / max(sent_count,1)):.4f}%")
    for s, nm, nr, diffs in mismatch_examples:
        print(f"\n  text: {s}")
        print(f"    ours={nm} uax29={nr}  first diffs={diffs}")


def legality_smoke() -> None:
    print("\n=== legality smoke tests ===")
    illegal = ["្", "្ល", "ោះ", "ំ", "់រ", "្្", "្ញ"]
    legal = ["ខ្មែ", "ន្លោះ", "រ", "ក", "ជា"]
    bad = 0
    for f in illegal:
        v = O.violations(f, tier2=False)
        ok = bool(v)
        if not ok:
            bad += 1
        print(f"  illegal? {f!r:12s} -> {[x.code for x in v] or 'NONE'} "
              f"{'OK' if ok else 'FAIL'}")
    for f in legal:
        v = O.violations(f, tier2=False)
        ok = not v
        if not ok:
            bad += 1
        print(f"  legal?   {f!r:12s} -> {[x.code for x in v] or 'NONE'} "
              f"{'OK' if ok else 'FAIL'}")
    print(f"legality failures: {bad}")
    return bad


if __name__ == "__main__":
    b1 = check_hardcoded()
    b2 = legality_smoke()
    corpus_agreement()
    print("\n=== SUMMARY ===")
    print("hardcoded failures:", b1, " legality failures:", b2)
