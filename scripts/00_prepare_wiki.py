"""Rebuild the Khmer Wikipedia corpus from the official dump.

The paper's numbers correspond to the *snapshot* shipped in
``data/articles.jsonl`` (provenance and dump date in ``data/DATA_CARD.md``).
This script is provided so that the corpus can be rebuilt, audited or
refreshed from the primary source; a rebuild from a later dump will contain a
different article set and is therefore not expected to reproduce the paper's
figures digit for digit.

Pipeline: stream the pages-articles dump, drop redirects and stubs, strip
wiki markup, split into sentences on Khmer sentence terminators, and assign a
deterministic article-level train/dev/test split (90/5/5 by MD5 of the
article id) so that a rebuild is reproducible.

Usage
-----
    python scripts/00_prepare_wiki.py --out data/articles_rebuilt.jsonl
    python scripts/00_prepare_wiki.py --dump path/to/kmwiki.xml.bz2
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

DUMP_URL = ("https://dumps.wikimedia.org/kmwiki/latest/"
            "kmwiki-latest-pages-articles.xml.bz2")
NS = "{http://www.mediawiki.org/xml/export-0.11/}"

SENT_END = re.compile(r"(?<=[។៚!?])\s*|\n+")
TEMPLATE = re.compile(r"\{\{[^{}]*(?:\{\{[^{}]*\}\}[^{}]*)*\}\}", re.S)
REF = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>", re.S)
COMMENT = re.compile(r"<!--.*?-->", re.S)
FILE_LINK = re.compile(r"\[\[(?:File|Image|ឯកសារ):[^\]]*\]\]", re.I)
LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
TAG = re.compile(r"<[^>]+>")
WS = re.compile(r"[ \t]+")


def clean_wikitext(text: str) -> str:
    text = COMMENT.sub(" ", text)
    text = REF.sub(" ", text)
    text = TEMPLATE.sub(" ", text)
    text = FILE_LINK.sub(" ", text)
    text = LINK.sub(r"\1", text)
    text = TAG.sub(" ", text)
    return WS.sub(" ", text)


def sentences_of(text: str) -> list[str]:
    out = []
    for chunk in SENT_END.split(text):
        s = " ".join(chunk.split())
        if len(s) >= 8:
            out.append(s)
    return out


def split_of(article_id: str) -> str:
    h = int(hashlib.md5(article_id.encode()).hexdigest(), 16) % 20
    return "train" if h < 18 else ("dev" if h == 18 else "test")


def iter_articles(dump_path: str):
    with bz2.open(dump_path, "rb") as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag != NS + "page":
                continue
            title = el.findtext(NS + "title", "") or ""
            text = el.findtext(NS + "revision/" + NS + "text", "") or ""
            el.clear()
            if ":" in title or not text.strip():
                continue
            body = clean_wikitext(text)
            sents = sentences_of(body)
            if len(sents) < 3:
                continue
            aid = hashlib.md5(title.encode("utf-8")).hexdigest()[:10]
            yield {"id": aid, "title": title, "split": split_of(aid),
                   "sentences": sents}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "kmwiki-pages-articles.xml.bz2"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "articles_rebuilt.jsonl"))
    args = ap.parse_args()

    if not os.path.exists(args.dump):
        print(f"dump not found at {args.dump}\ndownload it with:\n"
        f"  curl -L -o {args.dump} {DUMP_URL}", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for rec in iter_articles(args.dump):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 500 == 0:
                print(f"  {n} articles", flush=True)
    print(f"wrote {n} articles -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
