"""Experiment 2 -- train matched-vocabulary tokenizers with different base units.

Everything is held constant except the base unit:

    ws-char    single characters      (reproduces what SentencePiece does for
                                      Khmer inside XLM-R)
    atom-g     grapheme atoms         (the proposed CA-BPE unit)
    atom-s     syllable atoms         (coarser variant, absorbs coda consonants)

Each configuration is trained on the same corpus and cut to the same target
vocabulary size, so differences in the measurements are attributable to the base
unit alone.  Models are written to ``models/<config>__v<size>.json``.

Usage
-----
    python scripts/02_train_tokenizers.py --vocab-sizes 8000,32000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import data  # noqa: E402
from khmertok.bpe import (AtomPretokenizer, SPECIAL_TOKENS,  # noqa: E402
                          WhitespaceCharPretokenizer, build_vocab, train_bpe)

WIKI = os.environ.get("WIKI_JSONL", os.path.join(ROOT, "data", "articles.jsonl"))
MODEL_DIR = os.path.join(ROOT, "models")

PRETOKENIZERS = {
    "ws-char": lambda: WhitespaceCharPretokenizer(),
    "atom-g": lambda: AtomPretokenizer("grapheme", True),
    "atom-s": lambda: AtomPretokenizer("syllable", True),
}


def collect_sequences(sentences, pretokenizer) -> list[tuple[str, ...]]:
    """Distinct whitespace-run unit sequences, weighted by multiplicity later."""
    out: list[tuple[str, ...]] = []
    for s in sentences:
        for p in pretokenizer(s):
            out.append(tuple(p.units))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-sizes", default="8000,32000")
    ap.add_argument("--configs", default="ws-char,atom-g,atom-s")
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--max-train-sentences", type=int, default=0,
                    help="0 = use the whole training split")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    print("loading corpus ...", flush=True)
    split = data.load_khmer_wiki(WIKI)
    train = split.train[:args.max_train_sentences] if args.max_train_sentences \
        else split.train
    print(f"  training sentences: {len(train)}  chars: {sum(map(len, train))}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    sizes = [int(x) for x in args.vocab_sizes.split(",") if x.strip()]
    summary = []

    for cfg in [c.strip() for c in args.configs.split(",") if c.strip()]:
        pt = PRETOKENIZERS[cfg]()
        t0 = time.time()
        seqs = collect_sequences(train, pt)
        base_units = {u for s in seqs for u in s}
        t_pre = time.time() - t0
        print(f"\n[{cfg}] distinct runs={len(seqs)} base units={len(base_units)} "
              f"({t_pre:.1f}s)", flush=True)

        for vs in sizes:
            path = os.path.join(MODEL_DIR, f"{cfg}__v{vs}.json")
            if os.path.exists(path) and not args.force:
                print(f"  [skip] {path} exists", flush=True)
                continue
            budget = vs - len(SPECIAL_TOKENS) - len(base_units)
            if budget <= 0:
                print(f"  [skip] v{vs}: {len(base_units)} base units + "
                      f"{len(SPECIAL_TOKENS)} specials exceed the budget",
                      flush=True)
                summary.append({"config": cfg, "vocab_size": vs, "status": "skipped",
                                "base_units": len(base_units)})
                continue
            t0 = time.time()
            merges = train_bpe(seqs, vs, min_freq=args.min_freq)
            t_merge = time.time() - t0
            vocab = build_vocab(set(seqs), merges)
            rec = {
                "config": cfg,
                "pretokenizer": pt.name,
                "vocab_size_target": vs,
                "vocab_size_actual": len(vocab),
                "base_units": len(base_units),
                "merges": len(merges),
                "train_sentences": len(train),
                "min_freq": args.min_freq,
                "seconds_pretokenize": round(t_pre, 2),
                "seconds_merge": round(t_merge, 2),
                "vocab": vocab,
                "merge_list": [list(m) for m in merges],
            }
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(rec, fh, ensure_ascii=False)
            print(f"  v{vs}: merges={len(merges)} vocab={len(vocab)} "
                  f"({t_merge:.1f}s) -> {os.path.relpath(path, ROOT)}", flush=True)
            summary.append({"config": cfg, "vocab_size": vs, "status": "trained",
                            "base_units": len(base_units), "merges": len(merges),
                            "vocab_size_actual": len(vocab),
                            "seconds_merge": round(t_merge, 2),
                            "path": os.path.relpath(path, ROOT)})

    with open(os.path.join(ROOT, "results", "training_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    print("\nwrote results/training_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
