# Data card — `articles.jsonl`

| field | value |
|---|---|
| content | Khmer Wikipedia article text, sentence-split |
| source | `kmwiki-latest-pages-articles.xml.bz2`, Wikimedia dumps (`https://dumps.wikimedia.org/kmwiki/latest/`) |
| snapshot downloaded | 2026-10-28 |
| articles | 1557 (train 1243 / dev 150 / test 164) |
| sentences (raw) | 71857 (train 59676 / dev 6089 / test 7592) |
| preprocessing | wiki markup stripped, references/templates removed, whitespace collapsed; splits stored per article |
| license of underlying text | CC BY-SA 4.0 (Wikimedia Foundation); this derived snapshot is redistributed under the same licence |
| rebuild | `python scripts/00_prepare_wiki.py` (rebuilds from a current dump; see caveat below) |

## Caveat

All numbers in the paper and in `results/` correspond to **this snapshot**,
including its stored article-level splits. Rebuilding from a later dump yields
a different article set and is provided for auditability, not for digit-level
reproduction.

## English side of the token-tax experiment

`scripts/05_token_tax.py` streams the English side of the OPUS NLLB en–km
release directly from `en-km.txt.zip`
(`https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/en-km.txt.zip`). Only the
English side is used; the Khmer side of that release is pre-segmented with
roughly twice the space density of natural Khmer text and is unsuitable for
studying tokenization of a spaceless script. The archive is not redistributed
here; the script prints the download command when it is missing.

## Cross-script evaluation corpora — `multiscript/`

Evaluation-only: nothing is trained on any of these files. Every segment must
be at least 70 % target-script characters (`--min-purity`), so each audit
measures the script and not code-switching. `corpus_stats.json` records, per
corpus, the source, licence, segment and character counts and the file it was
written to.

| file | script | source | licence | segments |
|---|---|---|---|---|
| `km.jsonl` | Khmer | Tatoeba `khm` export | CC BY 2.0 FR | 2283 |
| `th.jsonl` | Thai | Tatoeba `tha` export | CC BY 2.0 FR | 6651 |
| `lo.jsonl` | Lao | Tatoeba `lao` export | CC BY 2.0 FR | 227 |
| `my.jsonl` | Myanmar | Tatoeba `mya` export | CC BY 2.0 FR | 551 |
| `hi.jsonl` | Devanagari | Tatoeba `hin` export | CC BY 2.0 FR | 16070 |
| `bo.jsonl` | Tibetan | `bowiki` pages-articles dump | CC BY-SA 4.0 | 5052 |
| `bo_tatoeba.jsonl` | Tibetan | Tatoeba `bod` export (genre control) | CC BY 2.0 FR | 50 |

Tibetan's primary corpus is its Wikipedia dump because Tatoeba holds only 50
Tibetan sentences, too few to audit; the 50-sentence sample is kept beside it
so the genre-stability guard can compare encyclopedic against conversational
text with the same tokenizers. Rebuild with
`scripts/09_prepare_multiscript.py` (network required).

The corpora are not orthographically clean and the audit does not pretend
otherwise: 11 of the 556,337 atoms they contain are illegal on their own
terms — one doubled Khmer coeng, three Thai segments that begin with a
combining mark because the sentence splitter cut mid-cluster, and seven
Devanagari word-final viramas, which are legal orthography there but count as
dangling linkers under a predicate that is uniform across scripts.
`atom_reference_residue` in `results/cross_script.json` lists each one with its
code points and surrounding context, so the atom reference row of Table 6 can
be checked atom by atom rather than taken on trust.

## Parallel data for the translation probe

`scripts/11_translation.py` uses the OPUS NLLB en–km Moses release
(CC BY 4.0), the same archive as the token-tax English side: 80,000 sentence
pairs for training, 2,000 for development and 2,000 held out for testing,
drawn with a fixed seed. Unlike the token-tax experiment the Khmer side *is*
used here, as the translation target. Its pre-segmentation cannot advantage
any condition: chrF is computed on whitespace-stripped character sequences
and atom-BLEU on atom multisets, and all five conditions are scored against
the same references, so the extra spaces cancel out of every comparison the
paper reports.
