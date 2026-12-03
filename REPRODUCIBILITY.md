# README — Companion Code and Data

*Prepared as the reproducibility supplement for submission to PeerJ Computer
Science. This archive contains every script, model, corpus and results file
needed to reproduce all tables, figures and numbers in the manuscript.*

---

## 1. Title

**Orthography-Constrained Subword Tokenization for Khmer: Eliminating Illegal
Cluster Fragments and Reducing the Token Tax** — companion code and data.

Project / dataset name: `khmer-cluster-tokenizer`.

Permanent public archive (source of truth): https://github.com/isstcn/khmer-cluster-tokenizer
(pinned at commit `4180a2c88703a68b64caf2eeaad2ad6ecb813670`, 2026-12-03; the code, corpora,
models and results files in this archive are byte-identical to that tree — the earlier release
commit was `f65dec869867d8f05e991460d025a9b886d5a824`, 2026-11-17). This README is published in
the repository as `REPRODUCIBILITY.md`, which the repository's own README links to.

---

## 2. Description

This archive holds the full implementation and the exact data behind the
manuscript. The paper studies whether a subword tokenizer respects Khmer
orthography. Khmer is an abugida written without inter-word spaces; its
functional unit is the *character cluster* (a base consonant, an optional
U+17D2 *coeng* subscript, and a stack of dependent vowels and signs). Tokenizers
trained on raw characters cut these clusters, emitting fragments that cannot be
rendered on their own.

The package provides:

- a Khmer/multi-script orthography library (`khmertok/`) that defines
  *atoms*, an orthographic *legality* predicate, and the *misplaced-coeng*
  repair;
- three auditable metrics — cluster boundary alignment (CBA), split atom rate
  (SAR) and illegal fragment rate (IFR) — plus a sentence-level bootstrap;
- **CA-BPE**, a byte-pair encoding trained over orthographic atoms that cannot
  cut a cluster (IFR exactly 0 by construction);
- **ACD**, an atom-constrained Viterbi decoding diagnostic over a frozen XLM-R
  vocabulary;
- the audit of deployed tokenizers (XLM-R base/large, mBERT, mE5), the matched
  vocabulary-size comparison, the language-modelling and token-tax probes, the
  six-script cross-script audit, and the en→km translation probe;
- every `results/*.json` the tables and figures are read from, the trained
  tokenizers in `models/`, the corpus snapshot in `data/`, and the 14 scripts
  that regenerate everything.

The manuscript file itself is **not** redistributed here; `scripts/08_manuscript.py`
rebuilds it locally from the committed `results/*.json`, so a number that is not
in a committed JSON file cannot appear in the paper.

---

## 3. Dataset Information

All corpora are publicly licensed secondary sources. No new human-subject data
was collected. Full provenance and per-corpus counts are in `data/DATA_CARD.md`
and `data/multiscript/corpus_stats.json`.

| Corpus | Used for | Source (third-party URL/DOI) | Licence | Snapshot |
|---|---|---|---|---|
| Khmer Wikipedia | main corpus; train/dev/test, 3,000 held-out test sentences | `https://dumps.wikimedia.org/kmwiki/latest/kmwiki-latest-pages-articles.xml.bz2` | CC BY-SA 4.0 (Wikimedia Foundation) | downloaded 2026-10-28; snapshot committed as `data/articles.jsonl` |
| Thai / Lao / Myanmar / Devanagari sentences | cross-script audit (RQ6) | `https://downloads.tatoeba.org/exports/per_language/<iso3>/<iso3>_sentences.tsv.bz2` (tha, lao, mya, hin) | CC BY 2.0 FR (Tatoeba) | fetched by `scripts/09_prepare_multiscript.py` |
| Khmer sentences (Tatoeba `khm`) | cross-script control | same Tatoeba export path | CC BY 2.0 FR | committed as `data/multiscript/km.jsonl` |
| Tibetan | cross-script audit (primary, Wikipedia) + 50-sentence Tatoeba genre control | `https://dumps.wikimedia.org/bowiki/latest/bowiki-latest-pages-articles.xml.bz2`; Tatoeba `bod` export | CC BY-SA 4.0 / CC BY 2.0 FR | fetched by `scripts/09_prepare_multiscript.py` |
| English–Khmer parallel | token-tax English side; translation probe (RQ7), 80,000 train / 2,000 dev / 2,000 test pairs | OPUS-NLLB release, `https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/en-km.txt.zip` (paper: NLLB Team et al., 2022, arXiv:2207.04672) | CC BY 4.0 | **not redistributed** (~400 MB); point `NLLB_ZIP`/`NLLB_DIR` at your local copy |

Pretrained reference models are loaded through Hugging Face and are **not**
redistributed: https://huggingface.co/facebook/xlm-roberta-base,
https://huggingface.co/facebook/xlm-roberta-large,
https://huggingface.co/google-bert/bert-base-multilingual-cased,
https://huggingface.co/intfloat/multilingual-e5-base. They are downloaded on
first use into `PRETRAINED_DIR` (default `./_models`) by `scripts/01_diagnose.py`.

**Data preprocessing steps.** For the Khmer corpus (see `data/DATA_CARD.md`):
wiki markup stripped; references and templates removed; invisible characters
removed; whitespace collapsed; text normalised to Unicode NFC; sentence-split
per article; deterministic train/dev/test splits (1243/150/164 articles,
59676/6089/7592 sentences). For the cross-script corpora: every retained segment
must be at least 70% target-script characters, so the audit measures the script
and not code-switching; nothing is trained on these files. For the translation
probe: pairs drawn with a fixed seed; the Khmer side is scored on
whitespace-stripped character sequences and atom multisets so its pre-segmentation
cancels out of every comparison. All preprocessing is reproducible from
`scripts/00_prepare_wiki.py` and `scripts/09_prepare_multiscript.py`.

---

## 4. Code Information

```
khmertok/                 the library
  orthography.py          Khmer atoms, legality predicates, misplaced-coeng repair
  abugida.py              the same, parameterised over six abugidas (cross-script)
  bpe.py                  pretokenizers, BPE training/encoding, span tracking
  constrained.py          atom-constrained decoding (ACD) over a frozen vocab
  metrics.py              CBA / SAR / IFR, tiling invariant, vocab diagnostics, bootstrap
  adapters.py             one interface over HF tokenizers, SentencePiece, BPE
  data.py                 corpus loading and normalisation
scripts/                  experiments 01–12, plus 00_prepare and run_all driver
tests/                    37 assertion-based checks (run as scripts) + validate_orthography.py
data/                     corpus snapshot, multiscript corpora, DATA_CARD.md
models/                   the tokenizers this project trains (committed)
results/                  JSON output of every experiment (committed)
figures/                  PNG figures (figN_*.png is Figure N of the paper)
requirements.txt          Python dependencies
LICENSE / NOTICE          MIT licence for the code, plus third-party notices
```

Dependencies are open-source only. The two neural probes (`04_lm.py`,
`11_translation.py`) are from-scratch transformers; no closed or proprietary
code is used.

---

## 5. Usage Instructions

Install:

```bash
unzip supplemental.zip && cd supplemental
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Linux / macOS
.venv\Scripts\pip install -r requirements.txt    # Windows
```

Run the test suite (37 checks, no data or network needed):

```bash
python tests/test_orthography.py && python tests/test_tokenizers.py \
    && python tests/test_abugida.py && python tests/test_metrics.py
```

Check the paper against the committed artefacts — no GPU, no network, a few
seconds — by rebuilding the figures from `results/*.json`:

```bash
python scripts/07_figures.py
```

Rerun a single experiment offline (the trained tokenizers in `models/` are
committed):

```bash
python scripts/03_intrinsic.py       # matched-vocabulary comparison (Table 2, Fig 4)
python scripts/10_cross_script.py    # six-script audit (Table 6, Fig 8)
```

Regenerate the whole pipeline from scratch (~5 h wall-clock, GPU optional for
the two probes):

```bash
python scripts/run_all.py
python scripts/run_all.py --skip lm            # without the LM probe
python scripts/run_all.py --skip translation   # without the en->km probe
```

Third-party inputs not redistributed here must be pointed at locally:

```bash
export PRETRAINED_DIR=/path/to/models    # xlm-roberta-base/-large, bert-base-multilingual-cased, multilingual-e5-base
export NLLB_ZIP=/path/to/en-km.txt.zip   # https://opus.nlpl.eu/repository.php
export NLLB_DIR=/path/to/nllb            # a directory holding en-km.txt.zip
```

Steps 01 and 05–06 run offline once the reference tokenizers are present;
steps 09–11 fetch Tatoeba, the Tibetan dump and the NLLB release on first run.
Every condition whose input files are missing is skipped and reported rather
than failing.

---

## 6. Requirements

- Python ≥ 3.10 (the scripts use PEP 604 union syntax). Tested with Python 3.12.10.
- Library versions pinned as minimums in `requirements.txt`; the versions the
  experiments actually ran on are listed in §7 (Computing infrastructure).
- `torch` is needed only by `scripts/04_lm.py` and `scripts/11_translation.py`;
  every other step runs on CPU. GPU is optional for those two (they auto-select
  `cuda` when available, otherwise `cpu`).
- Network access is needed only to fetch the non-redistributed third-party
  inputs (reference tokenizers, NLLB release, Tatoeba exports, Tibetan dump);
  the committed `results/*.json` let you verify every number offline.

---

## 7. Methodology

The study proceeds as a chain of controlled experiments; each writes a JSON
artefact that the manuscript reads directly.

1. **Diagnose (RQ1).** `scripts/01_diagnose.py` encodes 3,000 held-out Khmer
   sentences with each deployed tokenizer and measures IFR/SAR/CBA → `diagnosis.json`
   (Table 1, Figs 2–3).
2. **Train (method).** `scripts/02_train_tokenizers.py` trains CA-BPE (grapheme
   and syllable atoms) and the character-BPE baseline at matched vocabulary sizes
   8k/16k/32k/64k → `models/`.
3. **Matched-size comparison (RQ3/RQ4).** `scripts/03_intrinsic.py` and
   `scripts/04_lm.py` compare IFR, compression and bits-per-character at equal
   vocabulary size → `intrinsic.json`, `lm.json` (Tables 2–3, Figs 4–5).
4. **Token tax (RQ5).** `scripts/05_token_tax.py` measures tokens-per-byte for
   Khmer vs English → `token_tax.json` (Table 4, Fig 6).
5. **Qualitative (misplaced coeng).** `scripts/06_examples.py` → `examples.json`
   (Table 5, Figs 1 and 7).
6. **Cross-script (RQ6).** `scripts/09_prepare_multiscript.py` then
   `scripts/10_cross_script.py` audit six abugidas → `cross_script.json`
   (Table 6, Fig 8).
7. **Downstream probe (RQ7).** `scripts/11_translation.py` trains five identical
   seq2seq conditions differing only in the target tokenizer → `downstream.json`
   (Table 7, Fig 9); `scripts/12_seed_variance.py` reduces two extra training
   seeds to mean±SD → `seed_variance.json`.

**Evaluation method.** The proposed technique is evaluated as a controlled
ablation, not by a single accuracy figure. The base unit (character vs grapheme
atom vs syllable atom) is the *only* variable in the matched-vocabulary
comparison; the target tokenizer is the *only* variable in the translation probe
(one fixed source tokenizer, model architecture and schedule across all five
conditions). Legality is judged by the directly interpretable IFR (exactly 0 for
CA-BPE by construction); modelling cost is judged in bits-per-character and
bits-per-byte, which are tokenization-agnostic; translation quality is judged by
chrF and an atom-level BLEU. Every interval quoted is a 2,000-draw sentence-level
bootstrap percentile interval (fixed bootstrap seed, computed from per-sentence
sufficient statistics without retraining). Before any metric is computed, a
shared accumulator checks a tiling invariant — the reported spans must cover
exactly the non-whitespace characters of the source — so a lossy tokenizer cannot
score. Seed-to-seed stability is bounded by two additional training seeds
(seeds 20261030 and 20261031).

**Assessment metrics and why they are used.**

- **CBA** (cluster boundary alignment): fraction of token boundaries that
  coincide with atom boundaries; 1.0 means the tokenizer never cuts a cluster.
  Chosen because it is the most direct measure of respect for the script's
  functional unit.
- **SAR** (split atom rate): fraction of atoms cut into ≥2 tokens; quantifies
  damage to the linguistic unit.
- **IFR** (illegal fragment rate): fraction of Khmer tokens violating the
  legality predicate (orphan leading coeng/mark, dangling coeng, coeng on a
  non-subscriptable code point); the paper's headline measure of renderability,
  and exactly 0 for CA-BPE by construction.
- **Bits per character / bits per byte**: modelling cost, independent of how the
  text is segmented, so the comparison across tokenizers is fair.
- **chrF** (n = 1…6, β = 2): character n-gram F-score; used because word-level
  BLEU is unreliable for a script without stable word boundaries. An atom-level
  corpus BLEU is reported alongside it.
- **Target/output legality**: every generated sentence is re-audited, so a
  condition can be judged on what it was taught and on what it emitted.

---

## 8. Computing Infrastructure

All experiments were run on a single workstation; software versions are those
recorded in the run environment.

- Operating system: Microsoft Windows 11 Pro, build 10.0.26300 (x64).
- Hardware: ASUS NUC15CRSU9 — Intel Core Ultra 9 285H CPU, 16 GB DDR5-5600 RAM,
  with an NVIDIA GeForce RTX 2080 Ti GPU used for the two neural probes
  (`04_lm.py`, `11_translation.py`); all other steps ran on CPU.
- Software: Python 3.12.10; PyTorch 2.6.0+cu118 (CUDA 11.8); 🤗 Transformers
  4.57.1; `tokenizers` 0.22.2; `sentencepiece` 0.2.2; NumPy 2.5.4; Matplotlib
  3.11.2; python-docx 1.2.0; regex 2026.9.29.
- The scripts select `cuda` when available and otherwise `cpu`, so the pipeline
  also runs on a CPU-only machine (slower for the two probes, identical results).

---

## 9. Citations

If you reuse this dataset or code, please cite:

- The manuscript: *Orthography-Constrained Subword Tokenization for Khmer:
  Eliminating Illegal Cluster Fragments and Reducing the Token Tax*
  (Zhou Zili; Lu Changyu), submitted to PeerJ Computer Science.
- The companion repository: https://github.com/isstcn/khmer-cluster-tokenizer

The third-party data are used under their own licences; their primary
references are, among others: NLLB Team et al. (2022), *No Language Left Behind*
(arXiv:2207.04672) for the English–Khmer parallel release; the Wikimedia
Foundation Wikipedia dumps; and the Tatoeba project. Full reference details are
in the manuscript's reference list.

---

## 10. Licence & Contribution Guidelines

- **Code**: MIT (see `LICENSE` and `NOTICE`).
- **Khmer corpus snapshot** (`data/articles.jsonl`): CC BY-SA 4.0 (Wikimedia
  contributors), see `data/DATA_CARD.md`.
- **Cross-script corpora**: Tatoeba exports, CC BY 2.0 FR (Thai, Lao, Myanmar,
  Devanagari, and the Tibetan control sample); Tibetan Wikipedia dump, CC BY-SA 4.0.
- **Parallel data**: OPUS NLLB en–km, CC BY 4.0 (not redistributed).
- **Contribution**: open an issue or a pull request on the GitHub repository
  linked in §1. When adding a corpus or a metric, keep the tiling-invariant
  check and the sentence-level bootstrap contract intact (see `tests/test_metrics.py`)
  so new results stay comparable with the committed artefacts.
- **Contact**: Lu Changyu (corresponding author), isstcn@126.com.