"""Collect the qualitative examples quoted in the paper.

Produces ``results/examples.json`` containing, for a fixed set of Khmer strings:

* the grapheme-atom and syllable-atom decompositions with Unicode code points,
* how each reference tokenizer splits them, flagging every piece that is not
  renderable on its own,
* the UAX #29 dangling-coeng artefacts that the repair layer removes.

Everything the manuscript quotes is generated here, so no example is hand-typed.

Usage
-----
    python scripts/06_examples.py
"""
from __future__ import annotations

import json
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import data, orthography as O  # noqa: E402
from khmertok.adapters import (BPEAdapter, HFAdapter,  # noqa: E402
                               SentencePieceAdapter)
from khmertok.bpe import METASPACE, load_encoder  # noqa: E402
from khmertok.constrained import AtomConstrainedDecoder, VanillaSentencePiece  # noqa: E402

PRETRAINED = os.environ.get("PRETRAINED_DIR", os.path.join(ROOT, "_models"))
WIKI = os.environ.get("WIKI_JSONL", os.path.join(ROOT, "data", "articles.jsonl"))
MODEL_DIR = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "results", "examples.json")

# Words chosen because they contain the two structures that break subword
# tokenizers: a subscript stack (coeng) and a dependent vowel.
WORDS = [
    "ចន្លោះ",        # chanloh, "gap"      -- coeng + dependent vowel
    "អក្សរ",           # aksar, "letter"   -- coeng stack
    "ខ្មែរ",            # khmer             -- coeng + two dependent vowels
    "ស្ដីការ",          # sdey ka, "office" -- double subscript
    "ប្រវត្តិសាស្ត្រ",  # pravattisas       -- three subscript stacks
    "ឧត្តមគតិ",        # uttam katey       -- independent vowel + coeng
]

RAW_TYPOS = [
    "ខែ្មរ",      # intended ខ្មែរ; UAX #29 emits a dangling-coeng cluster
    "ផៃ្ទ",       # intended ផ្ទៃ
    "ឆ្នាំ្កក្រោយមក",   # spurious coeng: must NOT be "repaired"
]


def codepoints(s: str) -> list[str]:
    return [f"U+{ord(c):04X}" for c in s]


def annotate(frag: str) -> dict:
    return {
        "text": frag,
        "codepoints": codepoints(frag),
        "length": len(frag),
        "legal": not O.violations(frag, tier2=False),
        "violations": [v.code for v in O.violations(frag, tier2=False)],
    }


def build_adapters() -> list[tuple[str, object]]:
    adapters: list[tuple[str, object]] = []
    sp_model = os.path.join(PRETRAINED, "xlm-roberta-base", "sentencepiece.bpe.model")
    tj = os.path.join(PRETRAINED, "xlm-roberta-base", "tokenizer.json")
    if os.path.exists(tj):
        adapters.append(("xlmr-base (HF)", HFAdapter.from_file(tj, "xlmr-base")))
    if os.path.exists(sp_model):
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.Load(sp_model)
        adapters.append(("xlmr SentencePiece",
                         SentencePieceAdapter(VanillaSentencePiece(sp), sp_model)))
        adapters.append(("+ atom-constrained decoding",
                         SentencePieceAdapter(
                             AtomConstrainedDecoder(sp, "grapheme", True), sp_model)))
    for cfg in ("ws-char", "atom-g"):
        paths = sorted(glob.glob(os.path.join(MODEL_DIR, cfg + "__v*.json")))
        pref = [p for p in paths if p.endswith("__v32000.json")]
        p = (pref or paths)[-1] if paths else None
        if p:
            enc = load_encoder(p)
            adapters.append((f"{cfg} v{enc.meta['vocab_size_actual']} (trained here)",
                             BPEAdapter(enc, vocab_key=p)))
    return adapters


def pieces_of(ad, s: str) -> dict:
    pieces = [x.piece for x in ad.encode(s).spans]
    bodies = [p.replace(METASPACE, "") for p in pieces]
    return {
        "pieces": pieces,
        "illegal": [annotate(b) for b in bodies
                    if O.contains_khmer(b) and O.violations(b, tier2=False)],
        "n_tokens": len(pieces),
    }


def main() -> int:
    out: dict = {"words": [], "raw_typos": [], "sentences": []}
    adapters = build_adapters()
    print("adapters: " + ", ".join(n for n, _ in adapters), flush=True)

    for w in WORDS:
        rec = {"text": w, "codepoints": codepoints(w)}
        for gran in ("grapheme", "syllable"):
            rec[f"atoms_{gran}"] = [annotate(a) for a in O.segment_atoms(w, gran)]
            rec[f"repaired_{gran}"] = [annotate(a) for a in O.repair_segment(w, gran)]
        rec["tokenizers"] = {name: pieces_of(ad, w) for name, ad in adapters}
        out["words"].append(rec)

    for w in RAW_TYPOS:
        repaired, n = O.fix_misplaced_coeng(w)
        rec = {
            "raw": w,
            "raw_codepoints": codepoints(w),
            "uax29_grapheme_clusters": [annotate(c) for c in O.segment_atoms(w, "grapheme")],
            "repaired": repaired,
            "repairs_applied": n,
            "repaired_atoms": [annotate(c) for c in O.repair_segment(repaired, "grapheme")],
        }
        rec["uax29_dangling_coeng"] = sum(
            1 for c in rec["uax29_grapheme_clusters"] if "DANGLING_COENG" in c["violations"])
        rec["repaired_dangling_coeng"] = sum(
            1 for c in rec["repaired_atoms"] if "DANGLING_COENG" in c["violations"])
        out["raw_typos"].append(rec)

    # ---- how the real tokenizers split whole sentences -------------------
    split = data.load_khmer_wiki(WIKI)
    # deterministic sample: the first test sentences that contain a coeng
    picked = [s for s in split.test if chr(O.COENG) in s][:8]
    for s in picked:
        rec = {"sentence": s, "grapheme_atoms": O.segment_atoms(s, "grapheme"),
               "tokenizers": {name: pieces_of(ad, s) for name, ad in adapters}}
        out["sentences"].append(rec)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"wrote {OUT}")

    for rec in out["words"]:
        g = [a["text"] for a in rec["atoms_grapheme"]]
        s = [a["text"] for a in rec["atoms_syllable"]]
        print(f"{rec['text']:14s} grapheme={'|'.join(g):20s} syllable={'|'.join(s)}")
    print()
    for rec in out["raw_typos"]:
        print(f"{rec['raw']:12s} UAX#29 -> "
              f"{'|'.join(c['text'] for c in rec['uax29_grapheme_clusters']):16s} "
              f"dangling={rec['uax29_dangling_coeng']}   repair -> {rec['repaired']} "
              f"(n={rec['repairs_applied']}, dangling={rec['repaired_dangling_coeng']})")
    print()
    for rec in out["sentences"][:3]:
        print(rec["sentence"][:70])
        for name, t in rec["tokenizers"].items():
            print(f"   {name:30s} n={t['n_tokens']:3d} illegal={len(t['illegal'])} "
                  f"{' | '.join(t['pieces'][:14])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
