"""Seed-to-seed training variance of the translation probe (Experiment 3).

Every interval in ``results/downstream.json`` resamples the held-out pairs; none
of them sees the training draw, because each condition is trained once.  This
script closes that gap from the outside: given the primary artefact plus one
file per extra seed (``results/downstream_seed<N>.json``, produced with
``11_translation.py --seed N --out ...``), it reports the mean and the
standard deviation across seeds of every quantity the paper quotes, so the
manuscript can say how large the training noise is next to the effects it
claims.

Only conditions present in *every* file enter, and only seeds whose
configuration fingerprint matches the primary one -- a seed repeat that changed
anything but the seed would not be a repeat.

Usage
-----
    python scripts/12_seed_variance.py
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIMARY = os.path.join(ROOT, "results", "downstream.json")
OUT = os.path.join(ROOT, "results", "seed_variance.json")

#: (label, path into a condition record, scale) for every quoted quantity
METRICS = [
    ("chrF", ("output", "chrF", "score"), 100.0),
    ("atom_bleu", ("output", "atom_bleu", "bleu"), 100.0),
    ("target_IFR", ("target_piece_IFR", "IFR"), 100.0),
    ("emitted_IFR", ("output", "emitted_piece_IFR"), 100.0),
    ("tokens_per_output", ("output", "tokens_per_output"), 1.0),
    ("dev_chrF", ("dev_chrF",), 100.0),
]


def dig(rec: dict, path: tuple[str, ...]):
    for k in path:
        if not isinstance(rec, dict) or k not in rec:
            return None
        rec = rec[k]
    return rec


def load_runs() -> list[tuple[int, dict]]:
    """(seed, conditions) per file, primary first, fingerprint-checked."""
    runs = []
    paths = [PRIMARY] + sorted(glob.glob(
        os.path.join(ROOT, "results", "downstream_seed*.json")))
    primary_fp = None
    primary_conds: set[str] | None = None
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        fp = d.get("fingerprint", {})
        seed = fp.get("seed")
        if seed is None:
            print(f"[skip] {os.path.basename(p)}: no seed in fingerprint",
                  flush=True)
            continue
        #: the seed is the one thing a repeat is allowed to change
        cfg = {k: v for k, v in fp.items() if k != "seed"}
        conds = d.get("conditions", {})
        if primary_fp is None:
            primary_fp, primary_conds = cfg, set(conds)
        elif cfg != primary_fp:
            print(f"[skip] {os.path.basename(p)}: configuration differs from "
                  f"the primary run: "
                  f"{ {k: (primary_fp.get(k), v) for k, v in cfg.items() if primary_fp.get(k) != v} }",
                  flush=True)
            continue
        elif set(conds) != primary_conds:
            #: a file written mid-run would silently shrink the table to the
            #: conditions finished so far, and the manuscript quotes the largest
            #: SD across it -- an incomplete repeat must not enter
            print(f"[skip] {os.path.basename(p)}: covers "
                  f"{len(conds)}/{len(primary_conds)} conditions "
                  f"(missing {sorted(primary_conds - set(conds))}); "
                  f"still running?", flush=True)
            continue
        runs.append((seed, conds))
    return runs


def main() -> int:
    runs = load_runs()
    if len(runs) < 2:
        print(f"need the primary artefact plus at least one seed repeat; "
              f"found {len(runs)}. Run, for example:\n"
              f"  python scripts/11_translation.py --seed 20261030 "
              f"--out results/downstream_seed20261030.json")
        return 0
    seeds = [s for s, _ in runs]
    common = set(runs[0][1])
    for _, cond in runs[1:]:
        common &= set(cond)
    common = sorted(common)

    out: dict = {"seeds": seeds, "n_seeds": len(seeds), "conditions": {}}
    for name in common:
        rec: dict = {}
        for label, path, scale in METRICS:
            vals = [dig(cond[name], path) for _, cond in runs]
            if any(v is None for v in vals):
                continue
            vals = [scale * v for v in vals]
            rec[label] = {"mean": st.mean(vals),
                          "sd": st.stdev(vals) if len(vals) > 1 else 0.0,
                          "values": vals}
        out["conditions"][name] = rec

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)

    print(f"seeds: {seeds}")
    head = f"{'condition':15s}" + "".join(f"{m[0]:>22s}" for m in METRICS)
    print(head)
    print("-" * len(head))
    for name in common:
        row = f"{name:15s}"
        for label, _p, _s in METRICS:
            r = out["conditions"][name].get(label)
            row += f"{r['mean']:13.4f}+-{r['sd']:7.4f}" if r else " " * 22
        print(row)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
