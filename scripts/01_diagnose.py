"""Experiment 1 -- orthographic diagnosis of existing tokenizers on Khmer.

Scores every tokenizer with CBA / SAR / IFR plus the efficiency and coverage
metrics, and writes ``results/diagnosis.json`` together with a console table.

Corpus-level orthographic statistics (misplaced-coeng prevalence, atom counts)
are computed on the *raw* test sentences, before any repair, because they
describe the data rather than any tokenizer.

Usage
-----
    python scripts/01_diagnose.py --sentences 3000 --acd-sentences 1200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import data, metrics as M, orthography as O  # noqa: E402
from khmertok.adapters import CharTokenizer, HFAdapter, SentencePieceAdapter  # noqa: E402
from khmertok.constrained import AtomConstrainedDecoder, VanillaSentencePiece  # noqa: E402

PRETRAINED = os.environ.get("PRETRAINED_DIR", os.path.join(ROOT, "_models"))
WIKI = os.environ.get("WIKI_JSONL", os.path.join(ROOT, "data", "articles.jsonl"))
OUT = os.path.join(ROOT, "results", "diagnosis.json")


def build_tokenizers(acd: bool = True, granularity: str = "grapheme"):
    """Return a list of (name, adapter) pairs."""
    out = []
    for sub, name in [
        ("xlm-roberta-base", "xlmr-base"),
        ("xlm-roberta-large", "xlmr-large"),
        ("bert-base-multilingual-cased", "mbert-cased"),
        ("multilingual-e5-base", "me5-base"),
    ]:
        p = os.path.join(PRETRAINED, sub, "tokenizer.json")
        if os.path.exists(p):
            out.append((name, HFAdapter.from_file(p, name)))
        else:
            print(f"  [skip] {name}: {p} missing", file=sys.stderr)

    out.append(("char-level", CharTokenizer()))

    sp_model = os.path.join(PRETRAINED, "xlm-roberta-base", "sentencepiece.bpe.model")
    if os.path.exists(sp_model):
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.Load(sp_model)
        out.append(("xlmr-sp-vanilla",
                    SentencePieceAdapter(VanillaSentencePiece(sp), sp_model)))
        if acd:
            out.append((f"acd-{granularity[:1]}-repair",
                        SentencePieceAdapter(
                            AtomConstrainedDecoder(sp, granularity, True), sp_model)))
            out.append((f"acd-{granularity[:1]}-norepair",
                        SentencePieceAdapter(
                            AtomConstrainedDecoder(sp, granularity, False), sp_model)))
    return out


def score(adapter, sentences, granularity="grapheme"):
    acc = M.MetricAccumulator()
    t0 = time.time()
    for s in sentences:
        r = adapter.encode(s)
        acc.add(s, r.spans, granularity=granularity,
                n_unk=r.n_unk, n_forced=r.n_forced)
    res = acc.result()
    res["seconds"] = round(time.time() - t0, 2)
    return res


_COV_CACHE: dict[str, dict] = {}


def vocab_diagnostics(adapter, name, sentences, granularity="grapheme"):
    if not hasattr(adapter, "vocab"):
        return None
    try:
        v = adapter.vocab()
    except Exception as exc:                       # pragma: no cover
        return {"error": str(exc)}
    d = M.vocab_khmer_share(v)
    d["tokenizer"] = name
    key = f"{getattr(adapter, 'vocab_key', name)}|{granularity}|{len(sentences)}"
    if key not in _COV_CACHE:
        _COV_CACHE[key] = M.atom_piece_rate(v, sentences, granularity)
    d["atom_piece_rate"] = _COV_CACHE[key]
    return d


def corpus_statistics(raw_test: list[str]) -> dict:
    """Orthographic properties of the raw corpus, independent of any tokenizer."""
    n = len(raw_test)
    n_chars = sum(len(s) for s in raw_test)
    coeng_counts = [O.count_misplaced_coeng(s) for s in raw_test]
    atoms_g = sum(len(O.segment_atoms(s, "grapheme")) for s in raw_test)
    atoms_s = sum(len(O.segment_atoms(s, "syllable")) for s in raw_test)

    # dangling-coeng atoms produced by plain UAX #29 that disappear after repair
    uax_dangling = 0
    for s in raw_test:
        for a, b in O.g_atoms(s):
            frag = s[a:b]
            if any(v.code == "DANGLING_COENG" for v in O.violations(frag, tier2=False)):
                uax_dangling += 1

    return {
        "eval_sentences": n,
        "eval_chars": n_chars,
        "eval_khmer_chars": sum(O.khmer_char_count(s) for s in raw_test),
        "misplaced_coeng_sentences": sum(1 for c in coeng_counts if c > 0),
        "misplaced_coeng_sentence_rate": sum(1 for c in coeng_counts if c > 0) / max(n, 1),
        "misplaced_coeng_total": sum(coeng_counts),
        "misplaced_coeng_per_1k_sents": 1000.0 * sum(coeng_counts) / max(n, 1),
        "uax29_dangling_coeng_atoms": uax_dangling,
        "atoms_grapheme": atoms_g,
        "atoms_syllable": atoms_s,
        "atoms_per_sentence": atoms_g / max(n, 1),
        "avg_atom_len": n_chars / max(atoms_g, 1),
        "syllables_per_grapheme_atom_ratio": atoms_s / max(atoms_g, 1),
    }


def print_table(results: dict, title: str) -> None:
    print("\n" + "=" * 134)
    print(title)
    print(f"{'tokenizer':24s} {'CBA':>7s} {'SAR':>7s} {'IFR':>7s} {'UNK':>7s} "
          f"{'ch/tok':>7s} {'B/tok':>7s} {'tok/sent':>9s} {'atomPc%':>8s} {'kmV%':>7s}")
    print("-" * 134)
    for name, r in results.items():
        vs = r.get("vocab") or {}
        share = vs.get("khmer_share")
        share_s = f"{100 * share:7.3f}" if share is not None else "      -"
        rate = (vs.get("atom_piece_rate") or {}).get("atom_token_rate")
        rate_s = f"{100 * rate:8.2f}" if rate is not None else "       -"
        # A tokenizer that maps most of the script to <unk> has no meaningful
        # per-token efficiency; printing one would invite misreading.
        cpt = r["chars_per_token"] if r["unk_rate"] <= 0.05 else None
        cpt_s = f"{cpt:7.2f}" if cpt is not None else "      -"
        print(f"{name:24s} {r['CBA']:7.4f} {r['SAR']:7.4f} {r['IFR']:7.4f} "
              f"{r['unk_rate']:7.4f} {cpt_s} "
              f"{r['bytes_per_token']:7.2f} {r['tokens_per_sentence']:9.2f} "
              f"{rate_s} {share_s}")
    print("=" * 134)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", type=int, default=3000)
    ap.add_argument("--granularities", default="grapheme,syllable")
    ap.add_argument("--cov-sentences", type=int, default=800,
                    help="sentences used to estimate the atom piece rate of each vocab")
    ap.add_argument("--no-acd", action="store_true")
    args = ap.parse_args()

    print("loading corpus ...", flush=True)
    split = data.load_khmer_wiki(WIKI)
    print(f"  train={len(split.train)} dev={len(split.dev)} test={len(split.test)}")

    corpus_stats = corpus_statistics(split.raw_test[:args.sentences])
    print("corpus:", json.dumps(corpus_stats, indent=1), flush=True)

    out: dict = {"corpus": corpus_stats, "args": vars(args), "conditions": {}}
    # ``norm`` is the canonical text form every tokenizer is trained on;
    # ``raw`` keeps misplaced coeng signs so the repair layer can be measured.
    conditions = {
        "norm": split.test[:args.sentences],
        "raw": split.raw_test[:args.sentences],
    }

    for granularity in [g.strip() for g in args.granularities.split(",") if g.strip()]:
        tokenizers = build_tokenizers(acd=not args.no_acd, granularity=granularity)
        for cond, sents in conditions.items():
            results: dict = {}
            tag = f"{granularity}/{cond}"
            print(f"\n### scoring at {tag} on {len(sents)} sentences", flush=True)
            for name, ad in tokenizers:
                r = score(ad, sents, granularity)
                r["n_sentences_scored"] = len(sents)
                vd = vocab_diagnostics(ad, name, conditions["norm"][:args.cov_sentences],
                                       granularity)
                if vd:
                    r["vocab"] = {k: v for k, v in vd.items() if k != "illegal_examples"}
                    r["vocab_illegal_examples"] = vd.get("illegal_examples", [])
                results[name] = r
                print(f"  {name:24s} CBA={r['CBA']:.4f} SAR={r['SAR']:.4f} "
                      f"IFR={r['IFR']:.4f} unk={r['unk_rate']:.4f} "
                      f"tiling_bad={r['tiling_failures']} "
                      f"({r['seconds']}s)", flush=True)
            out["conditions"][tag] = results
            print_table(results, f"granularity={granularity}  text={cond}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
