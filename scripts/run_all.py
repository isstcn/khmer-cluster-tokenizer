"""One-command reproduction of every number, table and figure in the paper.

Runs the experiment scripts in dependency order with the settings used for
the submission.  Each step is idempotent: results are overwritten in place,
trained tokenizers are skipped when the model file already exists.

Usage
-----
    python scripts/run_all.py                 # everything (~5 h with a GPU)
    python scripts/run_all.py --skip lm       # skip the language-model probe
    python scripts/run_all.py --only diagnose,intrinsic
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")

STEPS = [
    ("diagnose", "01_diagnose.py", ["--sentences", "3000"]),
    ("train", "02_train_tokenizers.py",
     ["--vocab-sizes", "8000,16000,32000,64000",
      "--configs", "ws-char,atom-g,atom-s"]),
    ("intrinsic", "03_intrinsic.py", ["--sentences", "3000"]),
    ("lm", "04_lm.py", ["--vocab-size", "32000", "--epochs", "6"]),
    ("tax", "05_token_tax.py", ["--sentences", "20000", "--ctx", "512"]),
    ("examples", "06_examples.py", []),
    # Tibetan is too small on Tatoeba to audit, so its primary corpus is its
    # Wikipedia dump; the 50-sentence Tatoeba sample is kept beside it as the
    # genre guard's control and must not overwrite the primary file.
    ("multiscript", "09_prepare_multiscript.py",
     ["--langs", "km,th,lo,my,hi"]),
    ("multiscript-bo", "09_prepare_multiscript.py",
     ["--source", "wikipedia", "--langs", "bo"]),
    ("multiscript-bo-tatoeba", "09_prepare_multiscript.py",
     ["--source", "tatoeba", "--langs", "bo", "--out-stem", "bo_tatoeba"]),
    ("cross-script", "10_cross_script.py", []),
    ("translation", "11_translation.py", []),
    # reports the seed-to-seed SD whenever extra-seed artefacts are present and
    # prints how to make them when they are not; a no-op either way
    ("seed-variance", "12_seed_variance.py", []),
    ("figures", "07_figures.py", []),
    # the bilingual file is for revision; the English one is what gets submitted
    ("manuscript", "08_manuscript.py", []),
    ("manuscript-en", "08_manuscript.py", ["--lang", "en"]),
    ("manuscript-zh", "08_manuscript.py", ["--lang", "zh"]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="",
                    help="comma-separated step names to skip")
    ap.add_argument("--only", default="",
                    help="comma-separated step names to run (overrides --skip)")
    args = ap.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    # None of these inputs is required to run the pipeline, but a missing one
    # silently drops a column or a condition from the paper, so report it
    # before the multi-hour steps start rather than at build time.
    optional = (("PRETRAINED_DIR", os.path.join(ROOT, "_models"),
                 "the XLM-R / mBERT / mE5 reference rows"),
                ("NLLB_ZIP", os.path.join(ROOT, "data", "en-km.txt.zip"),
                 "the English side of the token tax"),
                ("NLLB_DIR", os.path.join(ROOT, "data", "nllb"),
                 "the parallel data of the translation probe"))
    for var, default, what in optional:
        path = env.get(var, default)
        if not os.path.exists(path):
            print(f"[warn] {var} -> {path} not found: {what} will be missing",
                  flush=True)

    t_all = time.time()
    for name, script, argv in STEPS:
        if only and name not in only:
            continue
        if not only and name in skip:
            print(f"\n=== skip {name} ===", flush=True)
            continue
        print(f"\n=== {name}: python {script} {' '.join(argv)} ===",
              flush=True)
        t0 = time.time()
        rc = subprocess.call([sys.executable, os.path.join(SCRIPTS, script)]
                             + argv, cwd=ROOT, env=env)
        print(f"=== {name} finished rc={rc} in {time.time() - t0:.0f}s ===",
              flush=True)
        if rc != 0:
            print(f"step {name} failed; aborting", file=sys.stderr)
            return rc
    print(f"\nall steps done in {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
