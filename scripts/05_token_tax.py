"""Experiment 5 -- the token tax and its practical cost.

Multilingual vocabularies spend far fewer entries on Khmer than on English, so
the same amount of text consumes more tokens.  Every deployed budget -- context
window, inference latency, per-token API price -- is denominated in tokens, so
this asymmetry is a direct cost.

This script measures the asymmetry for the reference tokenizers and for the
tokenizers trained here, and converts it into two quantities a practitioner can
act on:

* ``fertility_ratio``  bytes of Khmer vs bytes of English carried by one token.
* ``context_capacity`` characters of each language that fit in a fixed
  token budget.

English text is streamed from the OPUS NLLB en-km release, which is the parallel
side of the same release the Khmer comes from.  (Only the English side is used;
the Khmer side of that release is pre-segmented with roughly twice the space
density of natural Khmer text and is therefore unsuitable for studying
tokenization of a spaceless script -- see the paper's data section.)

Usage
-----
    python scripts/05_token_tax.py --sentences 20000 --ctx 512
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import data, metrics as M  # noqa: E402
from khmertok.adapters import BPEAdapter, CharTokenizer, HFAdapter  # noqa: E402
from khmertok.bpe import load_encoder  # noqa: E402

WIKI = os.environ.get("WIKI_JSONL", os.path.join(ROOT, "data", "articles.jsonl"))
NLLB_ZIP = os.environ.get("NLLB_ZIP", os.path.join(ROOT, "data", "en-km.txt.zip"))
MODEL_DIR = os.path.join(ROOT, "models")
PRETRAINED = os.environ.get("PRETRAINED_DIR", os.path.join(ROOT, "_models"))
OUT = os.path.join(ROOT, "results", "token_tax.json")


def sample_english(zip_path: str, n: int, min_len: int = 20,
                   max_len: int = 400) -> list[str]:
    out: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        member = next(x for x in zf.namelist() if x.lower().endswith(".en"))
        with io.TextIOWrapper(zf.open(member), encoding="utf-8") as fh:
            for line in fh:
                s = " ".join(line.split())
                if min_len <= len(s) <= max_len:
                    out.append(s)
                    if len(out) >= n:
                        break
    return out


def profile(adapter, sentences) -> dict:
    n_chars = sum(len(s) for s in sentences)
    n_bytes = sum(len(s.encode("utf-8")) for s in sentences)
    n_toks = sum(len(adapter.encode(s).tokens) for s in sentences)
    return {
        "sentences": len(sentences),
        "chars": n_chars,
        "bytes": n_bytes,
        "tokens": n_toks,
        "chars_per_token": n_chars / max(n_toks, 1),
        "bytes_per_token": n_bytes / max(n_toks, 1),
        "tokens_per_1k_chars": 1000.0 * n_toks / max(n_chars, 1),
        "tokens_per_1k_bytes": 1000.0 * n_toks / max(n_bytes, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", type=int, default=20000)
    ap.add_argument("--ctx", type=int, default=512,
                    help="token budget used for the context-capacity figures")
    args = ap.parse_args()

    split = data.load_khmer_wiki(WIKI)
    km = split.test[:args.sentences]
    if len(km) < args.sentences:
        km = km + split.dev[:args.sentences - len(km)]
    print(f"Khmer sentences: {len(km)}", flush=True)

    if os.path.exists(NLLB_ZIP):
        en = sample_english(NLLB_ZIP, args.sentences)
        print(f"English sentences: {len(en)}", flush=True)
    else:
        en = []
        print("[warn] NLLB zip not found; English side skipped", flush=True)

    adapters: list[tuple[str, object]] = []
    p = os.path.join(PRETRAINED, "xlm-roberta-base", "tokenizer.json")
    if os.path.exists(p):
        adapters.append(("xlmr-base", HFAdapter.from_file(p, "xlmr-base")))
    p = os.path.join(PRETRAINED, "multilingual-e5-base", "tokenizer.json")
    if os.path.exists(p):
        adapters.append(("me5-base", HFAdapter.from_file(p, "me5-base")))
    for path in sorted(glob.glob(os.path.join(MODEL_DIR, "*__v*.json"))):
        enc = load_encoder(path)
        adapters.append((os.path.basename(path)[:-len(".json")],
                         BPEAdapter(enc, vocab_key=path)))
    adapters.append(("char-level", CharTokenizer()))

    results: dict = {"args": vars(args), "tokenizers": {}}
    for name, ad in adapters:
        rec = {"km": profile(ad, km)}
        if en:
            rec["en"] = profile(ad, en)
            rec["fertility_ratio_bytes"] = (rec["km"]["bytes_per_token"]
                                            / rec["en"]["bytes_per_token"])
            rec["fertility_ratio_chars"] = (rec["km"]["chars_per_token"]
                                            / rec["en"]["chars_per_token"])
            rec["tax_multiple"] = (rec["en"]["tokens_per_1k_bytes"]
                                   / rec["km"]["tokens_per_1k_bytes"])
        rec["ctx_capacity_km_chars"] = args.ctx * rec["km"]["chars_per_token"]
        if en:
            rec["ctx_capacity_en_chars"] = args.ctx * rec["en"]["chars_per_token"]
        results["tokenizers"][name] = rec
        tax = rec.get("tax_multiple")
        print(f"  {name:22s} km B/tok={rec['km']['bytes_per_token']:6.2f} "
              f"en B/tok={rec.get('en', {}).get('bytes_per_token', float('nan')):6.2f} "
              f"tax={'%.2fx' % tax if tax else '  -  '} "
              f"ctx{args.ctx}={rec['ctx_capacity_km_chars']:.0f} km chars",
              flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, ensure_ascii=False)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
