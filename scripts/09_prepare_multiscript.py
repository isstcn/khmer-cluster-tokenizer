"""Build the evaluation corpora for the cross-script audit (Experiment 2b).

Experiment 2b asks whether the illegal-fragment problem documented for Khmer is
a property of Khmer or a property of deploying subword models on abugidas.  It
therefore needs held-out monolingual text in five more scripts that share the
two structural features which make Khmer hard to tokenize: combining marks that
cannot stand alone, and -- for Khmer, Myanmar and Devanagari -- a virama-class
sign that subscripts a *following* base.

    th  Thai        marks above/below the base, no virama, no spaces
    lo  Lao         marks, no forward linker, no spaces
    my  Myanmar     U+1039 VIRAMA, heavy consonant stacking
    hi  Devanagari  U+094D VIRAMA, conjuncts
    bo  Tibetan     stacked vowel signs and subjoined letters, no virama

Two sources are supported.  ``--source tatoeba`` (the default) fetches the
per-language sentence export from Tatoeba (CC BY 2.0 FR): a few hundred
kilobytes per language, one genre for every language including Khmer, so the
comparison is internally consistent.  ``--source wikipedia`` streams the
official pages-articles dump (CC BY-SA 4.0, the licence of the Khmer snapshot
in ``data/articles.jsonl``) and samples whole articles in two passes so the
committed file stays small.

The paper reports Tatoeba for five languages and Wikipedia for Tibetan.
Tatoeba holds 50 Tibetan sentences in total, which cannot support a bootstrap
interval, so ``bo`` is drawn from the dump instead -- 5,052 segments from 92
whole articles -- and the 50 Tatoeba sentences are kept as
``bo_tatoeba.jsonl``, the secondary corpus of the genre guard in Experiment 2b.
Mixing sources across languages is therefore deliberate, and bounding what it
costs is the job of that guard rather than of this script.

These corpora are evaluation-only -- nothing is trained on them -- so every
segment is used and no train/dev/test split is assigned.  Segments must be at
least 70 % target-script characters, so the audit measures the script and not
code-switching.

Usage
-----
    python scripts/09_prepare_multiscript.py                       # tatoeba
    python scripts/09_prepare_multiscript.py --langs th,hi
    python scripts/09_prepare_multiscript.py --source wikipedia --langs bo

Running one source for a subset of languages is safe: ``main`` merges into the
existing ``corpus_stats.json`` instead of replacing it, and prepends what it
just wrote, so the first entry for a language is always the one on disk.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import os
import random
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from khmertok import abugida as A                              # noqa: E402
from khmertok.data import normalize                            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAWDIR = os.path.join(ROOT, "data", "_multiscript_raw")
OUTDIR = os.path.join(ROOT, "data", "multiscript")
NS = "{http://www.mediawiki.org/xml/export-0.11/}"

#: lang -> (Tatoeba ISO 639-3 code, wiki db, sentence terminators)
LANGS = {
    "km": ("khm", "kmwiki", "\u17d4\u17da"),
    "th": ("tha", "thwiki", ""),
    "lo": ("lao", "lowiki", ""),
    "my": ("mya", "mywiki", "\u104a\u104b"),
    "hi": ("hin", "hiwiki", "\u0964\u0965"),
    "bo": ("bod", "bowiki", "\u0f0d\u0f0e"),
}

TEMPLATE = re.compile(r"\{\{[^{}]*(?:\{\{[^{}]*\}\}[^{}]*)*\}\}", re.S)
REF = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>", re.S)
COMMENT = re.compile(r"<!--.*?-->", re.S)
LINK = re.compile(r"\[\[([^\]]*)\]\]")
TAG = re.compile(r"<[^>]+>")
WS = re.compile(r"[ \t]+")
LATIN_END = "!?"


# --------------------------------------------------------------------------
# shared filters
# --------------------------------------------------------------------------
def script_purity(seg: str, lang: str) -> float:
    """Fraction of letters that belong to the target script's blocks."""
    blocks = A.PROFILES[lang].blocks
    letters = [c for c in seg if not c.isspace()
               and not (c.isascii() and c.isdigit())]
    if not letters:
        return 0.0
    return sum(1 for c in letters
               if any(lo <= ord(c) < hi for lo, hi in blocks)) / len(letters)


def segments_of(text: str, terminators: str) -> list[str]:
    """Split cleaned text into the unit the cross-script table reports.

    Scripts with a terminator give sentences.  Thai and Lao have none and
    separate clauses with a space, so their unit is the clause; the paper says
    "segment" for this reason.
    """
    if terminators:
        pat = re.compile(r"(?<=[%s%s])\s*|\n+"
                         % (re.escape(terminators), re.escape(LATIN_END)))
    else:
        pat = re.compile(r"\s+")
    return [s for s in (" ".join(c.split()) for c in pat.split(text))
            if len(s) >= 8]


def usable(seg: str, lang: str) -> bool:
    s = normalize(seg)
    return len(s) >= 8 and script_purity(s, lang) >= 0.7


def write(lang: str, records: list[tuple[str, str]],
          stem: str | None = None) -> dict:
    """Write ``{id, text}`` records and return corpus statistics."""
    os.makedirs(OUTDIR, exist_ok=True)
    stem = stem or lang
    out = os.path.join(OUTDIR, f"{stem}.jsonl")
    n_char = 0
    with open(out, "w", encoding="utf-8") as fh:
        for sid, text in records:
            fh.write(json.dumps({"lang": lang, "id": sid, "text": text},
                                ensure_ascii=False) + "\n")
            n_char += len(text)
    stats = {"lang": lang, "file": stem, "script": A.SCRIPT_OF[lang],
             "segments": len(records), "chars": n_char,
             "mean_segment_chars": n_char / max(len(records), 1)}
    print(f"[ok]   {lang} ({stats['script']}): {len(records):,} segments, "
          f"{n_char:,} chars -> {os.path.relpath(out, ROOT)}", flush=True)
    return stats


# --------------------------------------------------------------------------
# source: Tatoeba
# --------------------------------------------------------------------------
def fetch(url: str, path: str, label: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        print(f"[skip] {label}: cached {os.path.basename(path)}", flush=True)
        return path
    req = urllib.request.Request(
        url, headers={"User-Agent": "khmer-cluster-tokenizer/1.0 (research)"})
    tmp, done = path + ".part", 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        total = int(r.headers.get("Content-Length", 0))
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total and done % (16 << 20) < (1 << 16):
                print(f"  {label}: {done / 2**20:.0f}/{total / 2**20:.0f} MB",
                      flush=True)
    os.replace(tmp, path)
    print(f"[ok]   {label}: {done / 2**20:.1f} MB", flush=True)
    return path


def prepare_tatoeba(lang: str, stem: str | None = None) -> dict:
    iso3 = LANGS[lang][0]
    url = ("https://downloads.tatoeba.org/exports/per_language/"
           f"{iso3}/{iso3}_sentences.tsv.bz2")
    path = fetch(url, os.path.join(RAWDIR, f"{iso3}.tsv.bz2"), f"tatoeba {lang}")
    records = []
    with bz2.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            sid, text = parts[0], parts[2]
            if usable(text, lang):
                records.append((sid, normalize(text)))
    stats = write(lang, records, stem)
    stats["source"] = "tatoeba"
    stats["licence"] = "CC BY 2.0 FR"
    return stats


# --------------------------------------------------------------------------
# source: Wikipedia dumps
# --------------------------------------------------------------------------
def clean_wikitext(text: str) -> str:
    text = COMMENT.sub(" ", text)
    text = REF.sub(" ", text)
    text = TEMPLATE.sub(" ", text)

    def repl(m: re.Match) -> str:
        target = m.group(1).split("|")[-1]
        # namespace-qualified links (File:, Category:, localisations thereof)
        return " " if ":" in target else target

    return WS.sub(" ", TAG.sub(" ", LINK.sub(repl, text)))


def iter_pages(path: str):
    with bz2.open(path, "rb") as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag != NS + "page":
                continue
            title = el.findtext(NS + "title", "") or ""
            text = el.findtext(NS + "revision/" + NS + "text", "") or ""
            el.clear()
            if ":" in title or not text.strip():
                continue
            yield title, text


def article_segments(path: str, lang: str):
    terminators = LANGS[lang][2]
    for title, text in iter_pages(path):
        segs = [normalize(s) for s in
                segments_of(clean_wikitext(text), terminators)]
        segs = [s for s in segs if usable(s, lang)]
        if len(segs) >= 3:
            yield hashlib.md5(title.encode("utf-8")).hexdigest()[:10], segs


def prepare_wikipedia(lang: str, max_segments: int, seed: int,
                      stem: str | None = None) -> dict:
    wiki = LANGS[lang][1]
    url = (f"https://dumps.wikimedia.org/{wiki}/latest/"
           f"{wiki}-latest-pages-articles.xml.bz2")
    path = fetch(url, os.path.join(RAWDIR, f"{wiki}-pages-articles.xml.bz2"),
                 f"dump {lang}")

    # pass one: article id -> segment count, so a seeded subset of *whole*
    # articles can be drawn without holding the corpus in memory
    counts = [(aid, len(segs)) for aid, segs in article_segments(path, lang)]
    total = sum(n for _, n in counts)
    rng = random.Random(seed)
    order = sorted(counts)
    rng.shuffle(order)
    chosen, acc = set(), 0
    for aid, n in order:
        if acc >= max_segments:
            break
        chosen.add(aid)
        acc += n
    print(f"  {lang}: {len(counts):,} articles / {total:,} segments; "
          f"sampling {len(chosen):,} articles", flush=True)

    records = []
    for aid, segs in article_segments(path, lang):
        if aid in chosen:
            records.extend((f"{aid}:{k}", s) for k, s in enumerate(segs))
    stats = write(lang, records, stem)
    stats.update(source="wikipedia", licence="CC BY-SA 4.0",
                 articles_available=len(counts), segments_available=total,
                 articles_sampled=len(chosen), seed=seed)
    return stats


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="th,hi,my,km,lo,bo")
    ap.add_argument("--source", choices=("tatoeba", "wikipedia"),
                    default="tatoeba")
    ap.add_argument("--max-segments", type=int, default=30000,
                    help="wikipedia source: segment budget per language")
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--min-purity", type=float, default=0.7)
    ap.add_argument("--out-stem", default="",
                    help="write <stem>.jsonl instead of <lang>.jsonl; used for "
                         "the Tibetan Tatoeba control corpus, which must not "
                         "overwrite the Wikipedia one")
    args = ap.parse_args()
    langs = [s.strip() for s in args.langs.split(",") if s.strip()]
    unknown = [l for l in langs if l not in LANGS]
    if unknown:
        print(f"unknown language(s): {unknown}; choose from {list(LANGS)}",
              file=sys.stderr)
        return 2
    if args.out_stem and len(langs) != 1:
        print("--out-stem needs exactly one --langs value", file=sys.stderr)
        return 2

    stats = [prepare_tatoeba(l, args.out_stem or None)
             if args.source == "tatoeba"
             else prepare_wikipedia(l, args.max_segments, args.seed,
                                    args.out_stem or None)
             for l in langs]
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, "corpus_stats.json")
    # merge rather than replace: Tibetan is small on Tatoeba and is drawn from
    # its Wikipedia dump instead, so one run must not erase the other languages
    prior = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                prior = json.load(fh).get("corpora", [])
        except (json.JSONDecodeError, OSError):
            prior = []
    done = {(s["lang"], s["source"], s["file"]) for s in stats}
    merged = stats + [s for s in prior
                      if (s["lang"], s["source"], s.get("file", s["lang"]))
                      not in done]
    sources = sorted({s["source"] for s in merged})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"source": sources[0] if len(sources) == 1 else "mixed",
                   "min_script_purity": args.min_purity,
                   "corpora": merged}, fh,
                  ensure_ascii=False, indent=2)
    print(f"\n{len(stats)} corpora in {os.path.relpath(OUTDIR, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
