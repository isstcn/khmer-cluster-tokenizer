"""Corpus loading and normalisation.

Two corpora are used.

Khmer Wikipedia (``articles.jsonl``)
    Monolingual Khmer text with article-level train/dev/test splits.  Used for
    tokenizer training, intrinsic diagnostics and language-modelling.

NLLB en-km (OPUS release)
    397k Khmer-English parallel sentences.  Used for the cross-lingual retrieval
    experiment, which is the paper's applied evaluation.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field

from . import orthography as O

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Canonical text form used everywhere in this project.

    NFC, zero-width characters removed, misplaced coeng repaired, and runs of
    whitespace collapsed to a single space so that detokenisation is a
    well-defined inverse.
    """
    return _WS.sub(" ", O.canonicalize(text)).strip()


def prenormalize(text: str) -> str:
    """``normalize`` without the coeng repair, i.e. the raw orthography.

    Kept position-aligned with :func:`normalize` so corpus-level statistics
    about misplaced coeng signs can be measured on unmodified text.
    """
    text = unicodedata.normalize("NFC", O.strip_invisible(text))
    return _WS.sub(" ", text).strip()


@dataclass
class WikiSplit:
    train: list[str]
    dev: list[str]
    test: list[str]
    #: raw orthography for the test split, index-aligned with ``test``
    raw_test: list[str] = field(default_factory=list)

    def all_sentences(self) -> list[str]:
        return self.train + self.dev + self.test


def load_khmer_wiki(path: str, max_sentences: int | None = None,
                    min_len: int = 8, max_len: int = 400) -> WikiSplit:
    """Load the Khmer Wikipedia dump, keeping the stored article-level splits."""
    out = {"train": [], "dev": [], "test": []}
    raw_test: list[str] = []
    total = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            split = rec.get("split", "train")
            if split not in out:
                split = "train"
            for raw in rec.get("sentences", []):
                s = normalize(raw)
                if not O.contains_khmer(s):
                    continue
                if not (min_len <= len(s) <= max_len):
                    continue
                out[split].append(s)
                if split == "test":
                    raw_test.append(prenormalize(raw))
                total += 1
                if max_sentences and total >= max_sentences:
                    return WikiSplit(raw_test=raw_test, **out)
    return WikiSplit(raw_test=raw_test, **out)


NLLB_ZIP = "en-km.txt.zip"


def load_nllb(directory: str, max_pairs: int | None = None,
              min_km_len: int = 10, max_km_len: int = 400) -> tuple[list[str], list[str]]:
    """Read the OPUS NLLB en-km Moses release and return ``(en, km)`` lists.

    The archive is extracted on first use and a filtered JSONL cache is written
    next to it so repeated runs are fast and deterministic.
    """
    cache = os.path.join(directory, "en-km.filtered.jsonl")
    if not os.path.exists(cache):
        zip_path = os.path.join(directory, NLLB_ZIP)
        if not os.path.exists(zip_path):
            raise FileNotFoundError(
                f"{zip_path} not found. Download it with:\n"
                f"  curl -L -o {zip_path} "
                f"https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/en-km.txt.zip"
            )
        en_path = km_path = None
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            for n in names:
                low = n.lower()
                if low.endswith(".en"):
                    en_path = n
                elif low.endswith(".km"):
                    km_path = n
            if not en_path or not km_path:
                raise RuntimeError(f"cannot locate .en/.km inside {names}")
            with zf.open(en_path) as fe, zf.open(km_path) as fk, \
                    open(cache, "w", encoding="utf-8") as fout:
                for le, lk in zip(fe, fk):
                    en = le.decode("utf-8", "replace").strip()
                    km = normalize(lk.decode("utf-8", "replace"))
                    if not en or not O.contains_khmer(km):
                        continue
                    if not (min_km_len <= len(km) <= max_km_len):
                        continue
                    fout.write(json.dumps({"en": en, "km": km},
                                          ensure_ascii=False) + "\n")

    en, km = [], []
    with open(cache, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            en.append(rec["en"])
            km.append(rec["km"])
            if max_pairs and len(en) >= max_pairs:
                break
    return en, km
