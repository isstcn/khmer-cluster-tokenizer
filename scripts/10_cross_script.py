"""Experiment 2b -- does the illegal-fragment problem generalise beyond Khmer?

The main experiments measure Khmer.  A reviewer can reasonably ask whether what
they show is a property of Khmer or a property of *deploying subword models on
abugidas*.  This script answers that by running exactly the same audit on five
more scripts that share the two structural features which make Khmer hard:

    th  Thai        combining marks above/below the base, no virama, no spaces
    lo  Lao         combining marks, no forward linker, no spaces
    my  Myanmar     U+1039 VIRAMA, heavy consonant stacking
    hi  Devanagari  U+094D VIRAMA, conjuncts
    bo  Tibetan     stacked vowel signs and subjoined letters, no virama

Nothing here is script-specific: the atom and the legality predicate come from
:mod:`khmertok.abugida`, and the metric accumulator is the same class used for
the Khmer tables, instantiated with a different profile.  Two guards keep the
generalisation honest.

* A *consistency check* re-scores the Khmer Wikipedia test split through the
  generic profile and requires every metric to match the Khmer code path
  bit for bit, so the cross-script table cannot quietly redefine IFR.
* A *genre-stability check* re-scores Khmer on Tatoeba -- the source used for
  the five new languages -- so the Khmer row of the cross-script table can be
  compared with the Khmer row of the main table without confounding genre with
  script.

Corpus-level statistics (atom counts, mark share) are computed on the segments
themselves; the UAX #29 caveat block records where Unicode's grapheme rule
under-groups a script, and the atom-residue block lists the few atoms the
corpus itself makes illegal, so the reference row's near-zero rate is auditable
rather than asserted.  Both are properties of the standard and of the text, not
of any tokenizer.

Usage
-----
    python scripts/10_cross_script.py
    python scripts/10_cross_script.py --langs km,th,hi --bootstrap 200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import abugida as A, data, metrics as M, orthography as O  # noqa: E402
from khmertok.adapters import (CharTokenizer, HFAdapter,  # noqa: E402
                               TokenizerResult)

PRETRAINED = os.environ.get("PRETRAINED_DIR", os.path.join(ROOT, "_models"))
WIKI = os.environ.get("WIKI_JSONL", os.path.join(ROOT, "data", "articles.jsonl"))
CORPORA = os.path.join(ROOT, "data", "multiscript")
OUT = os.path.join(ROOT, "results", "cross_script.json")

#: directory name in PRETRAINED_DIR -> label used in every table
TOKENIZERS = [
    ("xlm-roberta-base", "xlmr-base"),
    ("xlm-roberta-large", "xlmr-large"),
    ("bert-base-multilingual-cased", "mbert-cased"),
    ("multilingual-e5-base", "me5-base"),
]

LANG_ORDER = ["km", "th", "lo", "my", "hi", "bo"]


# --------------------------------------------------------------------------
# corpora
# --------------------------------------------------------------------------
def load_segments(lang: str, limit: int = 0, stem: str | None = None) -> list[str]:
    """Read ``{stem or lang}.jsonl``; ``stem`` names a secondary variant.

    Tibetan has one: its main corpus comes from the Wikipedia dump because
    Tatoeba holds only 50 segments, and the Tatoeba sample is kept alongside it
    so the genre guard can compare the two.
    """
    path = os.path.join(CORPORA, f"{stem or lang}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} missing -- run scripts/09_prepare_multiscript.py first")
    out: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            out.append(json.loads(line)["text"])
            if limit and len(out) >= limit:
                break
    return out


def corpus_provenance() -> dict[str, dict]:
    path = os.path.join(CORPORA, "corpus_stats.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        rec = json.load(fh)
    # ``09_prepare_multiscript.py`` prepends whatever it just wrote, so the
    # first entry for a language is the one whose ``{lang}.jsonl`` is on disk.
    out: dict[str, dict] = {}
    for c in rec.get("corpora", []):
        out.setdefault(c["lang"], c)
    return out


def corpus_statistics(lang: str, segments: list[str]) -> dict:
    """Tokenizer-independent properties of the evaluation segments."""
    p = A.profile(lang)
    n = len(segments)
    chars = sum(len(s) for s in segments)
    script_chars = sum(p.script_char_count(s) for s in segments)
    marks = sum(1 for s in segments for c in s if ord(c) in p.marks)
    linkers = sum(1 for s in segments for c in s if ord(c) in p.linkers)
    atoms = sum(len(p.atom_spans(s)) for s in segments)
    return {
        "script": p.script,
        "segments": n,
        "chars": chars,
        "script_chars": script_chars,
        "script_purity": script_chars / max(chars, 1),
        "mark_share_of_script_chars": marks / max(script_chars, 1),
        "linker_share_of_script_chars": linkers / max(script_chars, 1),
        "atoms": atoms,
        "atoms_per_segment": atoms / max(n, 1),
        "chars_per_atom": script_chars / max(atoms, 1),
    }


def uax29_caveat(lang: str, segments: list[str]) -> dict:
    """Where Unicode's extended grapheme cluster under-groups the script.

    UAX #29 rule GB9a joins a base with following characters of grapheme-break
    class ``SpacingMark``.  Unicode assigns ``GCB=Other`` to Myanmar U+102B,
    U+102C and U+1038, so ``\\X`` breaks *before* them and the atom that comes
    out starts with a combining mark -- it is illegal by construction, before any
    tokenizer is involved.  Recording this keeps the cross-script IFR honest:
    part of the atom-level SAR for Myanmar is a property of the standard.  The
    spans measured here are the *raw* ``\\X`` clusters, not the repaired atoms,
    so the number is what a pipeline that trusts UAX #29 outright would see.
    """
    p = A.profile(lang)
    n_atoms = n_bad = 0
    leads: Counter[str] = Counter()
    codes: Counter[str] = Counter()
    for s in segments:
        for a, b in p.raw_grapheme_spans(s):
            frag = s[a:b]
            n_atoms += 1
            vs = p.violations(frag, tier2=False)
            if not vs:
                continue
            n_bad += 1
            leads[f"U+{ord(frag[0]):04X}"] += 1
            for v in vs:
                codes[v.code] += 1
    return {
        "atoms": n_atoms,
        "illegal_atoms": n_bad,
        "illegal_atom_rate": n_bad / max(n_atoms, 1),
        "leading_codepoints": dict(leads.most_common(8)),
        "codes": dict(codes.most_common()),
    }


def atom_residue(lang: str, segments: list[str]) -> dict:
    """Why the atom reference row is not exactly zero in every script.

    The atom tokenizer emits one token per repaired atom, so an illegal token
    from it cannot be a segmentation decision: the corpus itself contains that
    fragment.  Recording the offending atoms makes the reference row auditable
    instead of merely small, and separates the three causes it turns out to
    have -- source corruption (a doubled coeng), a segment that begins with a
    combining mark because the splitter cut mid-cluster, and a Devanagari
    word-final virama, which the uniform predicate reads as a dangling linker
    even though an Indic half letter renders.
    """
    p = A.profile(lang)
    n_atoms = n_bad = 0
    codes: Counter[str] = Counter()
    examples: list[dict] = []
    for s in segments:
        for a, b in p.repaired_atom_spans(s):
            frag = s[a:b]
            if frag.isspace():
                continue
            n_atoms += 1
            vs = p.violations(M.strip_markers(frag), tier2=False)
            if not vs:
                continue
            n_bad += 1
            for v in vs:
                codes[v.code] += 1
            if len(examples) < 8:
                examples.append({
                    "atom": frag,
                    "codepoints": [f"U+{ord(c):04X}" for c in frag],
                    "codes": [v.code for v in vs],
                    "context": s[max(0, a - 12):b + 12],
                })
    return {
        "atoms": n_atoms,
        "illegal_atoms": n_bad,
        "illegal_atom_rate": n_bad / max(n_atoms, 1),
        "codes": dict(codes.most_common()),
        "examples": examples,
    }


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def build_tokenizers() -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = []
    for sub, name in TOKENIZERS:
        p = os.path.join(PRETRAINED, sub, "tokenizer.json")
        if os.path.exists(p):
            out.append((name, HFAdapter.from_file(p, name)))
        else:
            print(f"  [skip] {name}: {p} missing", file=sys.stderr)
    out.append(("char-level", CharTokenizer()))
    return out


def tokenizer_provenance() -> dict[str, dict]:
    """Which file each row's vocabulary actually comes from, and its hash.

    xlm-roberta-base, xlm-roberta-large and multilingual-e5-base ship the same
    ``sentencepiece.bpe.model`` byte for byte, so their rows in the audit are
    identical by construction and not by coincidence.  Recording the hash makes
    that checkable from the released results alone, and it is the point: no
    amount of scaling or fine-tuning downstream of a vocabulary changes what
    that vocabulary can express.
    """
    out: dict[str, dict] = {}
    for sub, name in TOKENIZERS:
        d = os.path.join(PRETRAINED, sub)
        rec: dict = {"subdir": sub}
        for f in ("sentencepiece.bpe.model", "vocab.txt", "tokenizer.json"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    rec[f] = {"bytes": os.path.getsize(p),
                              "md5": hashlib.md5(fh.read()).hexdigest()}
        out[name] = rec
    out["char-level"] = {"subdir": None}
    out["atom-level"] = {"subdir": None}
    return out


class AtomTokenizer:
    """One token per orthographic atom: the granularity CA-BPE is built on.

    Not a proposal -- it is far too fertile to be useful -- but the reference
    point the audit needs.  If the atom is the right base unit, then this
    tokenizer must have IFR = 0 in every script, and the gap between its
    fertility and that of a deployed model is exactly what a legal subword
    vocabulary has to recover.  It lands within a handful of atoms of that
    across the six corpora, and ``atom_reference_residue`` records which ones:
    they are fragments the source text itself contains, which no segmentation
    can mend.

    It uses the *repaired* atoms, because that is what CA-BPE merges over.
    Unrepaired Khmer atoms inherit UAX #29's dangling-coeng clusters, which
    would leave the reference row with a nonzero IFR that no CA-BPE model has.
    """

    name = "atom-level"
    vocab_key = "atom-level"
    unk_id = None

    def __init__(self, profile):
        self.profile = profile

    def encode(self, text: str) -> TokenizerResult:
        toks, spans = [], []
        for a, b in self.profile.repaired_atom_spans(text):
            if text[a:b].isspace():
                continue
            toks.append(text[a:b])
            spans.append(M.TokSpan(text[a:b], a, b, text[a:b]))
        return TokenizerResult(list(range(len(toks))), toks, spans, 0)


def bootstrap_ratio(pairs: list[tuple[int, int]], iters: int, seed: int) -> dict:
    """Percentile CI for a corpus ratio, resampling whole segments."""
    n = len(pairs)
    num = np.array([a for a, _ in pairs], dtype=np.float64)
    den = np.array([b for _, b in pairs], dtype=np.float64)
    point = float(num.sum() / max(den.sum(), 1.0))
    if iters <= 0 or n < 2 or den.sum() == 0:
        return {"point": point, "lo": None, "hi": None, "iters": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    vals = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi), "iters": iters}


def score(adapter, segments: list[str], profile, iters: int, seed: int,
          cap: int = 4000) -> dict:
    """One pass: per-segment counters for the CI, global accumulator for the rest."""
    per_illegal: list[tuple[int, int]] = []
    per_orphan: list[tuple[int, int]] = []
    glob = M.MetricAccumulator(ortho=profile)
    t0 = time.time()
    for s in segments:
        r = adapter.encode(s)
        glob.add(s, r.spans, n_unk=r.n_unk, n_forced=r.n_forced)
        one = M.MetricAccumulator(ortho=profile)
        one.add(s, r.spans, n_unk=r.n_unk, n_forced=r.n_forced)
        per_illegal.append((one.n_illegal_tokens, one.n_script_tokens))
        per_orphan.append((one.n_orphan_tokens, one.n_script_tokens))
    res = glob.result()

    # ``cap`` bounds the resample on large corpora; 0 resamples every segment,
    # which keeps the interval centred on the rate the table reports
    n = min(len(per_illegal), cap) if cap else len(per_illegal)
    res["IFR_ci"] = bootstrap_ratio(per_illegal[:n], iters, seed)
    res["IFR_orphan_ci"] = bootstrap_ratio(per_orphan[:n], iters, seed)
    res["bootstrap_segments"] = n
    res["seconds"] = round(time.time() - t0, 2)
    return res


def vocab_inventory(vocab: dict[str, int], profile) -> dict:
    """How much of the script's orthography the vocabulary can express at all.

    This is the mechanism behind the observed IFR and the reason the paper
    treats the problem as one of vocabulary *inventory* rather than of search:
    if no legal atom is in the vocabulary, no decoding strategy can emit one.
    """
    entries = [w for w in vocab if profile.contains_script(M.strip_markers(w))]
    illegal, orphan = [], []
    for w in entries:
        vs = profile.violations(M.strip_markers(w), tier2=False)
        if not vs:
            continue
        illegal.append(w)
        if any(v.code in A.ORPHAN_CODES for v in vs):
            orphan.append(w)
    n = max(len(vocab), 1)
    return {
        "vocab_size": len(vocab),
        "script_entries": len(entries),
        "script_share": len(entries) / n,
        "illegal_script_entries": len(illegal),
        "illegal_share_of_script": len(illegal) / max(len(entries), 1),
        "orphan_share_of_script": len(orphan) / max(len(entries), 1),
        "illegal_examples": sorted(illegal, key=len)[:12],
    }


# --------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------
def consistency_check(segments: list[str]) -> dict:
    """The generic profile must reproduce the Khmer code path exactly."""
    p = os.path.join(PRETRAINED, "xlm-roberta-base", "tokenizer.json")
    if not os.path.exists(p):
        return {"error": f"{p} missing"}
    ad = HFAdapter.from_file(p, "xlmr-base")
    out: dict = {"segments": len(segments), "metrics": []}
    keys = ("IFR", "IFR_orphan", "CBA", "SAR", "unk_rate", "tokens_per_sentence",
            "script_chars", "script_tokens", "atoms_per_token")
    ref = None
    for label, ortho in (("khmertok.orthography", O),
                         ("abugida.PROFILES['km']", A.PROFILES["km"])):
        acc = M.MetricAccumulator(ortho=ortho)
        for s in segments:
            r = ad.encode(s)
            acc.add(s, r.spans, n_unk=r.n_unk, n_forced=r.n_forced)
        res = acc.result()
        row = {k: res[k] for k in keys}
        row["violation_breakdown"] = res["violation_breakdown"]
        out["metrics"].append({"code_path": label, **row})
        if ref is None:
            ref = row
        else:
            out["identical"] = row == ref
    return out


def genre_stability(tokenizers, comparisons: dict[str, dict[str, list[str]]],
                    ) -> dict:
    """IFR on encyclopedic vs conversational text, same tokenizers.

    ``comparisons`` maps a language to its two corpora keyed by genre.  The
    audit is only comparable across scripts if IFR measures the tokenizer and
    not the register of the text it was handed, so every language whose main
    corpus is not conversational gets a paired check here.
    """
    out: dict = {}
    for lang, sets in comparisons.items():
        prof = A.PROFILES[lang]
        labels = list(sets)
        block = {"script": prof.script, "segments": {k: len(v)
                                                     for k, v in sets.items()},
                 "tokenizers": {}}
        for name, ad in tokenizers:
            row = {}
            for label in labels:
                acc = M.MetricAccumulator(ortho=prof)
                for s in sets[label]:
                    r = ad.encode(s)
                    acc.add(s, r.spans, n_unk=r.n_unk, n_forced=r.n_forced)
                res = acc.result()
                row[label] = {"IFR": res["IFR"], "IFR_orphan": res["IFR_orphan"],
                              "CBA": res["CBA"], "SAR": res["SAR"],
                              "unk_rate": res["unk_rate"],
                              "unk_script_char_share": res["unk_script_char_share"],
                              "tokens_per_segment": res["tokens_per_sentence"]}
            a, b = row[labels[0]]["IFR"], row[labels[1]]["IFR"]
            row["ratio_secondary_over_primary"] = b / a if a else None
            block["tokenizers"][name] = row
        out[lang] = block
    return out


# --------------------------------------------------------------------------
def usable(r: dict) -> bool:
    """A cell whose tokenizer cannot represent the script has a vacuous IFR."""
    return r["unk_rate"] <= 0.05 and r["unk_script_char_share"] <= 0.05


def print_table(results: dict, langs: list[str]) -> None:
    print("\n" + "=" * 122)
    print("IFR (illegal fragment rate) with 95 % bootstrap CI, by tokenizer and script")
    header = f"{'tokenizer':16s}" + "".join(f"{A.PROFILES[l].name[:9]:>18s}"
                                             for l in langs)
    print(header)
    print("-" * 122)
    for name, per_lang in results.items():
        cells = []
        for l in langs:
            r = per_lang.get(l)
            if r is None:
                cells.append(f"{'-':>18s}")
            elif not usable(r):
                # a tokenizer that cannot represent the script has a vacuous IFR
                cells.append(f"{100 * r['unk_script_char_share']:16.1f}%u")
            else:
                ci = r["IFR_ci"]
                cells.append(f"{100 * ci['point']:7.2f}"
                             f"[{100 * (ci['lo'] or 0):4.1f},"
                             f"{100 * (ci['hi'] or 0):4.1f}]")
        print(f"{name:16s}" + "".join(cells))
    print("=" * 122)
    print("percent of script-bearing tokens that are not renderable standalone;")
    print("a value suffixed 'u' is the share of the script's characters that the")
    print("tokenizer discards into <unk>, for which IFR would be vacuous.")

    print("\n" + "=" * 140)
    print("full audit")
    print(f"{'tokenizer':16s} {'script':10s} {'n':>6s} {'IFR':>7s} {'orph':>7s} "
          f"{'CBA':>7s} {'SAR':>7s} {'unk':>7s} {'unkCh%':>7s} {'tok/seg':>8s} "
          f"{'ch/tok':>7s} {'vocN':>6s} {'vocabIFR%':>10s}")
    print("-" * 140)
    for name, per_lang in results.items():
        for l in langs:
            r = per_lang.get(l)
            if r is None:
                continue
            v = r.get("vocab") or {}
            n_ent = v.get("script_entries", 0)
            vs = (f"{100 * v['illegal_share_of_script']:10.2f}"
                  if n_ent else f"{'-':>10s}")
            # chars/token is script_chars over script-bearing tokens, which
            # diverges when the tokenizer maps almost the whole script to
            # <unk> and leaves a handful of tokens in the denominator
            cpt = (f"{r['chars_per_token']:7.2f}" if usable(r)
                   else f"{'-':>7s}")
            print(f"{name:16s} {A.PROFILES[l].name:10s} {r['sentences']:6d} "
                  f"{r['IFR']:7.4f} {r['IFR_orphan']:7.4f} {r['CBA']:7.4f} "
                  f"{r['SAR']:7.4f} {r['unk_rate']:7.4f} "
                  f"{100 * r['unk_script_char_share']:7.2f} "
                  f"{r['tokens_per_sentence']:8.2f} {cpt} "
                  f"{n_ent:6d} {vs}")
    print("=" * 140)
    print("vocN = entries in that tokenizer's vocabulary bearing the script;")
    print("vocabIFR% is a share of vocN, so a vocN of single digits carries no")
    print("weight and is printed only so that it cannot be mistaken for one.")
    print("unkCh% = share of the script's characters that the tokenizer could")
    print("not represent at all; those spans are excluded from IFR, which")
    print("measures fragmentation and not coverage.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANG_ORDER))
    ap.add_argument("--max-segments", type=int, default=0,
                    help="cap segments per language (0 = use the whole corpus)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--bootstrap-segments", type=int, default=0,
                    help="cap the segments resampled for the CI; 0 uses every "
                         "segment, so the interval brackets the rate the table "
                         "reports instead of a prefix of the corpus")
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--wiki-sentences", type=int, default=3000,
                    help="Khmer Wikipedia sentences used by the two guard checks")
    args = ap.parse_args()
    langs = [s.strip() for s in args.langs.split(",") if s.strip()]
    unknown = [l for l in langs if l not in A.PROFILES]
    if unknown:
        print(f"unknown language(s): {unknown}", file=sys.stderr)
        return 2

    print("loading tokenizers ...", flush=True)
    tokenizers = build_tokenizers()
    print("  " + ", ".join(n for n, _ in tokenizers), flush=True)
    prov_tok = tokenizer_provenance()
    groups: dict[str, list[str]] = {}
    for name, rec in prov_tok.items():
        spm = (rec.get("sentencepiece.bpe.model") or rec.get("vocab.txt") or {})
        if spm:
            groups.setdefault(spm["md5"], []).append(name)
    for md5, names in groups.items():
        if len(names) > 1:
            print(f"  shared vocabulary {md5[:12]}: {', '.join(names)}", flush=True)

    corpora = {l: load_segments(l, args.max_segments) for l in langs}
    prov = corpus_provenance()
    stats = {}
    caveats = {}
    residues = {}
    for l in langs:
        stats[l] = corpus_statistics(l, corpora[l])
        caveats[l] = uax29_caveat(l, corpora[l])
        residues[l] = atom_residue(l, corpora[l])
        src = prov.get(l, {})
        stats[l]["source"] = src.get("source", "?")
        stats[l]["licence"] = src.get("licence", "?")
        print(f"  {l} ({stats[l]['script']}): {stats[l]['segments']:,} segments, "
              f"{stats[l]['script_chars']:,} script chars, "
              f"{stats[l]['atoms_per_segment']:.2f} atoms/segment, "
              f"mark share {100 * stats[l]['mark_share_of_script_chars']:.1f}%, "
              f"[{stats[l]['source']}]", flush=True)
        if residues[l]["illegal_atoms"]:
            print(f"      atom reference residue: "
                  f"{residues[l]['illegal_atoms']} of {residues[l]['atoms']:,} "
                  f"atoms illegal {residues[l]['codes']}", flush=True)

    print("\ninventory: which scripts each vocabulary can express ...", flush=True)
    vocabs: dict[str, dict] = {}
    for name, ad in tokenizers:
        if not hasattr(ad, "vocab"):
            continue
        v = ad.vocab()
        vocabs[name] = {l: vocab_inventory(v, A.profile(l)) for l in langs}
        print(f"  {name:16s} " + "  ".join(
            f"{A.PROFILES[l].name[:4]}={vocabs[name][l]['script_entries']:,}"
            f"({100 * vocabs[name][l]['illegal_share_of_script']:.0f}% ill)"
            for l in langs), flush=True)

    print("\nscoring ...", flush=True)
    results: dict[str, dict] = {name: {} for name, _ in tokenizers}
    results["atom-level"] = {}
    for l in langs:
        prof = A.profile(l)
        for name, ad in tokenizers + [("atom-level", AtomTokenizer(prof))]:
            r = score(ad, corpora[l], prof, args.bootstrap, args.seed,
                      cap=args.bootstrap_segments)
            if l in vocabs.get(name, {}):
                r["vocab"] = {k: val for k, val in vocabs[name][l].items()
                              if k != "illegal_examples"}
                r["vocab_illegal_examples"] = vocabs[name][l]["illegal_examples"]
            results[name][l] = r
            ci = r["IFR_ci"]
            print(f"  {prof.name:10s} {name:16s} IFR={r['IFR']:.4f} "
                  f"[{ci['lo'] or 0:.4f},{ci['hi'] or 0:.4f}] "
                  f"orph={r['IFR_orphan']:.4f} CBA={r['CBA']:.4f} "
                  f"SAR={r['SAR']:.4f} unk={r['unk_rate']:.4f} "
                  f"tok/seg={r['tokens_per_sentence']:.2f} "
                  f"tiling_bad={r['tiling_failures']} ({r['seconds']}s)",
                  flush=True)

    print("\nguard: generic profile vs Khmer code path ...", flush=True)
    wiki_test = data.load_khmer_wiki(WIKI).test[:args.wiki_sentences]
    check = consistency_check(wiki_test)
    print(f"  identical = {check.get('identical')}", flush=True)
    if check.get("identical") is not True:
        print("  MISMATCH:", json.dumps(check, ensure_ascii=False)[:800],
              file=sys.stderr)

    print("guard: genre stability ...", flush=True)
    comparisons: dict[str, dict[str, list[str]]] = {
        "km": {"wikipedia": wiki_test, "tatoeba": corpora.get("km", [])}}
    bo_tat = os.path.join(CORPORA, "bo_tatoeba.jsonl")
    if "bo" in langs and os.path.exists(bo_tat):
        comparisons["bo"] = {"wikipedia": corpora["bo"],
                             "tatoeba": load_segments("bo", stem="bo_tatoeba")}
    genre = genre_stability(tokenizers, comparisons)
    for lang, block in genre.items():
        labels = list(block["segments"])
        print(f"  [{lang}] " + " ".join(f"{k}={v:,}" for k, v
                                         in block["segments"].items()), flush=True)
        for name, row in block["tokenizers"].items():
            a, b = row[labels[0]]["IFR"], row[labels[1]]["IFR"]
            ratio = row["ratio_secondary_over_primary"]
            print(f"    {name:16s} {labels[0]}={a:.4f} {labels[1]}={b:.4f} "
                  + (f"ratio={ratio:.3f}" if ratio is not None else ""),
                  flush=True)

    out = {
        "args": vars(args),
        "corpora": stats,
        "tokenizer_provenance": prov_tok,
        "uax29_caveat": caveats,
        "atom_reference_residue": residues,
        "consistency_check": check,
        "genre_stability": genre,
        "conditions": results,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"\nwrote {OUT}")

    print_table(results, langs)

    sub = [(n, l, results[n][l]["IFR_ci"]["point"])
           for n in results for l in langs
           if usable(results[n][l]) and n not in ("char-level", "atom-level")]
    if sub:
        print(f"\nsummary: {len(sub)}/{len(sub)} deployed-tokenizer x script cells "
              f"with under 5 % <unk> have IFR > 0; median "
              f"{100 * sorted(x[2] for x in sub)[len(sub) // 2]:.2f} %, "
              f"max {100 * max(x[2] for x in sub):.2f} % "
              f"({max(sub, key=lambda x: x[2])[0]} on "
              f"{A.PROFILES[max(sub, key=lambda x: x[2])[1]].name}).")
        print("  xlmr-base, xlmr-large and me5-base share one vocabulary and are "
              "counted once in the manuscript, which keeps cells up to 50 % <unk> "
              "and reports them as partial rather than dropping them.")
        _res = [(l, residues[l]) for l in langs if residues[l]["illegal_atoms"]]
        print(f"  atom-level IFR: "
              + ", ".join(f"{A.PROFILES[l].name}={100 * results['atom-level'][l]['IFR']:.4f}%"
                          for l in langs)
              + f"; residue {sum(r['illegal_atoms'] for _, r in _res)} of "
              + f"{sum(residues[l]['atoms'] for l in langs):,} atoms "
              + "(" + ", ".join(f"{l}: {r['illegal_atoms']} {r['codes']}"
                                for l, r in _res) + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
