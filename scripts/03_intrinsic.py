"""Experiment 3 -- intrinsic comparison at matched vocabulary size.

Answers three questions about the tokenizers trained in Experiment 2:

1. Legality.  Does the atom-atomic base unit actually eliminate illegal
   fragments, as claimed by construction?  Verified empirically, together with
   an exhaustive round-trip check that no character is lost.
2. Efficiency.  What does legality cost in compression, at a fixed vocabulary
   size?
3. Search vs inventory.  Is the illegal-fragment problem a property of the
   segmentation *search* or of the vocabulary *inventory*?  Tested by applying
   atom-constrained decoding to a vocabulary learned from single characters:
   if the inventory is rich enough, constraining only the search recovers most
   of the benefit.

Usage
-----
    python scripts/03_intrinsic.py --sentences 3000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import data, metrics as M  # noqa: E402
from khmertok.adapters import BPEAdapter, CharTokenizer  # noqa: E402
from khmertok.bpe import load_encoder  # noqa: E402

WIKI = os.environ.get("WIKI_JSONL", os.path.join(ROOT, "data", "articles.jsonl"))
MODEL_DIR = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "results", "intrinsic.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", type=int, default=3000)
    ap.add_argument("--granularity", default="grapheme")
    args = ap.parse_args()

    split = data.load_khmer_wiki(WIKI)
    test = split.test[:args.sentences]
    print(f"evaluating on {len(test)} held-out test sentences", flush=True)

    paths = sorted(glob.glob(os.path.join(MODEL_DIR, "*__v*.json")))
    if not paths:
        print("no models found -- run scripts/02_train_tokenizers.py first",
              file=sys.stderr)
        return 1

    results: dict = {}
    for p in paths:
        name = os.path.basename(p)[:-len(".json")]
        enc = load_encoder(p)
        ad = BPEAdapter(enc, vocab_key=p)
        t0 = time.time()
        acc = M.MetricAccumulator()
        for s in test:
            r = ad.encode(s)
            acc.add(s, r.spans, granularity=args.granularity,
                    n_unk=r.n_unk, n_forced=r.n_forced)
        res = acc.result()
        res["seconds"] = round(time.time() - t0, 2)
        res["model"] = {k: v for k, v in enc.meta.items()
                        if k not in ("vocab", "merge_list")}
        vs = M.vocab_khmer_share(ad.vocab())
        res["vocab_illegal_examples"] = vs.pop("illegal_examples")[:20]
        res["vocab"] = vs
        results[name] = res
        print(f"{name:22s} IFR={res['IFR']:.4f} SAR={res['SAR']:.4f} "
              f"CBA={res['CBA']:.4f} tok/sent={res['tokens_per_sentence']:.2f} "
              f"B/tok={res['bytes_per_token']:.2f} "
              f"tiling_bad={res['tiling_failures']} ({res['seconds']}s)",
              flush=True)

    # tokenization-free references
    for name, ad in [("char-level", CharTokenizer())]:
        acc = M.MetricAccumulator()
        for s in test:
            r = ad.encode(s)
            acc.add(s, r.spans, granularity=args.granularity)
        results[name] = acc.result()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "models": results}, fh,
                  indent=1, ensure_ascii=False)
    print(f"\nwrote {OUT}")

    print("\n" + "=" * 122)
    print(f"{'model':22s} {'vocab':>7s} {'merges':>7s} {'IFR':>7s} {'SAR':>7s} "
          f"{'CBA':>7s} {'tok/snt':>8s} {'B/tok':>7s} {'atm/tok':>8s} {'rt':>4s}")
    print("-" * 122)
    for name, r in results.items():
        m = r.get("model") or {}
        v = f"{m.get('vocab_size_actual', 0):7d}" if m else "      -"
        mg = f"{m.get('merges', 0):7d}" if m else "      -"
        rt = "ok" if r.get("tiling_failures", -1) == 0 else "BAD"
        print(f"{name:22s} {v} {mg} {r['IFR']:7.4f} {r['SAR']:7.4f} {r['CBA']:7.4f} "
              f"{r['tokens_per_sentence']:8.2f} {r['bytes_per_token']:7.2f} "
              f"{r['atoms_per_token']:8.3f} {rt:>4s}")
    print("=" * 122)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
