# Orthography-Constrained Subword Tokenization for Khmer
# 面向高棉语的正字法约束子词切分

**Eliminating illegal cluster fragments and reducing the token tax /
消除非法字符簇碎片并降低 token 税负**

Companion code for the manuscript titled above. Every table, figure and number
in it is produced by the scripts in this repository. The manuscript file itself
is not redistributed here. `scripts/08_manuscript.py` builds it locally into
`paper/` from the committed `results/*.json`, in three variants:
`manuscript_en.docx` (English only, the file to submit), `manuscript_zh.docx`
(Chinese only), and `manuscript_bilingual.docx` (the two side by side, for
revision).

本文档为上述论文的配套代码。论文中的每一张表、每一幅图、每一个数字均由本仓库脚本生成。
稿件文件本身不随仓库分发。`scripts/08_manuscript.py` 从已提交的 `results/*.json`
在本地 `paper/` 下生成三个版本：`manuscript_en.docx`（纯英文，投稿用）、
`manuscript_zh.docx`（纯中文）与 `manuscript_bilingual.docx`（中英对照，便于修改）。

A section-by-section reproducibility guide in plain text (dataset URLs and
licences, code layout, usage instructions, requirements, methodology, computing
infrastructure, citations, licence & contribution guidelines) is maintained in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). /
按章节组织的纯文本复现指南（数据集 URL 与许可、代码结构、使用说明、依赖要求、方法学、
计算环境、引用、许可与贡献说明）见 [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)。

---

## The claim in one paragraph / 一段话概括

Khmer is written without inter-word spaces; its functional unit is the
*character cluster* (base consonant + optional U+17D2 coeng subscript + stack
of dependent vowels and signs). Subword tokenizers are trained on characters
and therefore cut clusters: **16.13 % of the Khmer tokens emitted by XLM-R
(base, large, mE5) are illegal fragments** — orphan combining marks and
dangling coeng signs that cannot be rendered alone (13.03 % under the raw
SentencePiece model, 38.67 % under character-level segmentation). We show the
cause is the
vocabulary *inventory*, not the segmentation *search* (atom-constrained
decoding over the frozen XLM-R vocabulary recovers only 13.03 % → 11.45 %),
and we fix it with **CA-BPE**, byte-pair encoding trained over orthographic
*atoms*: illegal fragment rate **exactly 0** on held-out text at every
matched vocabulary size, no compression penalty above 16k, and marginally
better bits-per-character from an identically-sized language-model probe.
Two extensions bound the claim: the same audit on held-out Thai, Lao,
Myanmar, Devanagari and Tibetan text finds **every deployed vocabulary that
can express a script fragments it** (9/9 deployed tokenizer–script cells
nonzero, max 35.29 %; 15/15 cells including the character-level control we
train ourselves, max 53.47 %) while the atom reference is zero to within 11
source-text atoms in 556,337, and a from-scratch
en→km transformer shows the corruption entering the **training signal**
(5.69 % of the character recipe's teaching targets are illegal pieces,
0.13 % for CA-BPE — a 43-fold difference) that chrF cannot see: the five
conditions span 1.38 chrF points in total, so legality has to be audited
directly rather than inferred from translation quality. Neither search-side
remedy removes it downstream: atom-constrained decoding lowers the illegal
share of the teaching targets only 10.16 % → 9.02 % while costing 20 % more
tokens per output, and a generation-time legality mask does reach 0 % emitted
illegality but drops chrF from 15.72 to 15.15 — a cost that holds across three
training seeds (0.54–0.64 points), unlike the output lengthening that
accompanies it in that run (25.07 → 27.45 tokens there, 0.19–2.37 across
seeds).

高棉语书写不使用词间空格，其功能单位是*字符簇*（基辅音 + 可选的 U+17D2 coeng
下标 + 一串依赖元音与符号）。子词分词器在字符上训练，因而会切断字符簇：**XLM-R
（base、large、mE5）输出的高棉语 token 中有 16.13 % 是非法碎片**——即无法独立渲染的
孤立组合符号与悬空 coeng（原始 SentencePiece 模型下为 13.03 %，字符级切分下为
38.67 %）。我们证明成因在于词表*库存*而非切分*搜索*（在冻结的
XLM-R 词表上做原子约束解码仅能把 13.03 % 改善到 11.45 %），并提出 **CA-BPE**——
在正字法*原子*上训练的字节对编码：在留出文本上、所有匹配词表规模下非法碎片率
**严格为 0**，16k 以上无压缩代价，且在同规模语言模型探针上每字符比特略优。
两处延伸限定了该主张：同一审计在留出的泰语、老挝语、缅甸语、天城文与藏语文本上
发现**凡能表达某文字的已部署词表都会切碎它**（9/9 个已部署分词器×文字单元非零，
最大 35.29 %；加上我们自己训练的字符级对照则为 15/15 个单元，最大 53.47 %），而原子
参照在 556,337 个原子中仅偏离 11 个源文本原子；从零训练的 en→km 变换器则显示损坏进入
**训练信号**（字符配方的教学目标中 5.69 % 为非法片段，CA-BPE 为 0.13 %，相差 43 倍），
而 chrF 看不见这一差异：五种条件的 chrF 总共仅相差 1.38 点，因此合法性必须被直接审计，
不能从翻译质量推断。两种搜索侧的补救在下游均无法消除它：原子约束解码仅把教学目标的非法占比
从 10.16 % 降到 9.02 %，却使每句输出多耗 20 % 的 token；生成时的合法性掩码确实把输出
非法率压到 0 %，但 chrF 由 15.72 降至 15.15——该代价在三个训练种子之间稳定成立
（0.54–0.64 点），而与之伴随的输出变长则不然（该次运行为 25.07 → 27.45 个 token，
各种子之间为 0.19–2.37，均值 1.05）。

---

## Install / 安装

```bash
git clone https://github.com/isstcn/khmer-cluster-tokenizer.git && cd khmer-cluster-tokenizer
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Linux / macOS
.venv\Scripts\pip install -r requirements.txt    # Windows
python tests/test_orthography.py && python tests/test_tokenizers.py && python tests/test_abugida.py && python tests/test_metrics.py   # 37 checks, no data needed
```

Python ≥ 3.10 is required (the scripts use PEP 604 unions). `torch` is only
needed by `scripts/04_lm.py` and `scripts/11_translation.py`; every other step
runs on CPU.

需要 Python ≥ 3.10（脚本使用 PEP 604 联合类型）。`torch` 仅
`scripts/04_lm.py` 与 `scripts/11_translation.py` 需要；其余步骤均可在 CPU 上运行。

The corpus snapshot ships in `data/articles.jsonl` (see `data/DATA_CARD.md`
for provenance and licence). Reference tokenizers are downloaded on first use
into `PRETRAINED_DIR` (default `./_models`); set the environment variable to
point elsewhere:

语料快照随仓库提供于 `data/articles.jsonl`（来源与许可见 `data/DATA_CARD.md`）。
参照分词器在首次使用时下载到 `PRETRAINED_DIR`（默认 `./_models`），可用环境变量改址：

```bash
export PRETRAINED_DIR=/path/to/models     # xlm-roberta-base, xlm-roberta-large,
                                          # bert-base-multilingual-cased, multilingual-e5-base
```

`scripts/01_diagnose.py` expects the Hugging Face `tokenizer.json` (and, for
the SentencePiece conditions, `sentencepiece.bpe.model`) of
`xlm-roberta-base`, `xlm-roberta-large`, `bert-base-multilingual-cased` and
`multilingual-e5-base` under that directory. All of them are optional: every
condition whose files are missing is skipped and reported.

The English side of the token tax (`scripts/05_token_tax.py`) streams from the
OPUS NLLB `en-km.txt.zip` release (~400 MB, not redistributed here). Point
`NLLB_ZIP` at your local copy (default `data/en-km.txt.zip`); without it the
Khmer column is still produced and the English column is reported as
unavailable — but `scripts/08_manuscript.py` then refuses to build, because
Table 4 would lose the comparison that defines the tax. The translation probe
(`scripts/11_translation.py`) reads the same release from `NLLB_DIR`
(default `data/nllb`): put `en-km.txt.zip` there and it is extracted once, with
a filtered cache written beside it.

token 税负的英语一侧（`scripts/05_token_tax.py`）从 OPUS NLLB 的
`en-km.txt.zip`（约 400 MB，本仓库不再分发）流式读取。请将 `NLLB_ZIP`
指向本地副本（默认 `data/en-km.txt.zip`）；若缺失，高棉语一侧仍会生成，英语
一侧报告为不可用——但此时 `scripts/08_manuscript.py` 会拒绝构建，因为表 4 将失去
定义该税负的那一列对照。翻译探针（`scripts/11_translation.py`）从 `NLLB_DIR`
（默认 `data/nllb`）读取同一发布版：将 `en-km.txt.zip` 放入该目录即可，首次使用
时解压一次，并在其旁写入过滤后的缓存。

```bash
export NLLB_ZIP=/path/to/en-km.txt.zip    # https://opus.nlpl.eu/repository.php
export NLLB_DIR=/path/to/nllb             # a directory holding en-km.txt.zip
```

## Reproduce everything / 一键复现

```bash
python scripts/run_all.py                # full pipeline (~5 h, GPU optional)
python scripts/run_all.py --skip lm      # without the language-model probe
python scripts/run_all.py --skip translation   # without the en->km probe
```

To check the paper against the committed artefacts instead — no GPU, no
network, a few seconds — rebuild the figures and the manuscript from
`results/*.json`, or re-derive any single table with the experiment script
that wrote it (the trained tokenizers in `models/` are committed too, so
`03_intrinsic.py` and `10_cross_script.py` also rerun offline):

若只想核对论文而不重跑实验——无需 GPU、无需网络、数秒即可完成——可从
`results/*.json` 重建图形与稿件；或用写出某张表的脚本单独重算该表
（`models/` 下自训分词器亦随仓库提交，故 `03_intrinsic.py` 与
`10_cross_script.py` 同样可离线重跑）：

```bash
python scripts/07_figures.py && python scripts/08_manuscript.py --lang en
```

or step by step / 或逐步执行:

| step | script | writes | paper artefact |
|---|---|---|---|
| 0 | `00_prepare_wiki.py` | rebuild corpus from the official dump | `data/DATA_CARD.md` |
| 1 | `01_diagnose.py` | `results/diagnosis.json` | Table 1, Fig 2–3 |
| 2 | `02_train_tokenizers.py` | `models/<cfg>__v<N>.json` | — |
| 3 | `03_intrinsic.py` | `results/intrinsic.json` | Table 2, Fig 4 |
| 4 | `04_lm.py` | `results/lm.json` | Table 3, Fig 5 |
| 5 | `05_token_tax.py` | `results/token_tax.json` | Table 4, Fig 6 |
| 6 | `06_examples.py` | `results/examples.json` | Table 5, Fig 1 & 7 |
| 9 | `09_prepare_multiscript.py` | `data/multiscript/*.jsonl` | §4.1 |
| 10 | `10_cross_script.py` | `results/cross_script.json` | Table 6, Fig 8 |
| 11 | `11_translation.py` | `results/downstream.json`, `models/nllb/*.json` | Table 7, Fig 9 |
| 12 | `12_seed_variance.py` | `results/seed_variance.json` | §5.8, Limitations |
| 7 | `07_figures.py` | `figures/*.png` | all figures |
| 8 | `08_manuscript.py` | `paper/manuscript_{en,zh,bilingual}.docx` | the manuscript |

Steps 9–11 need network access on first run (Tatoeba exports, the Tibetan
Wikipedia dump, the NLLB parallel release); steps 1–8 and 10–11 then run
offline. `11_translation.py` resumes: a stored condition whose configuration
fingerprint still matches is reused, so an interrupted run continues where it
stopped (`--force` retrains).

The intervals resample the held-out pairs; they cannot see the training draw,
because each condition is trained once. Two extra seeds close that gap from the
outside (~11 h on one RTX 2080 Ti, the encoding cache making the later seeds
cheap):

```bash
python scripts/11_translation.py --seed 20261030 \
    --out results/downstream_seed20261030.json --encode-cache /tmp/enc_cache
python scripts/11_translation.py --seed 20261031 \
    --out results/downstream_seed20261031.json --encode-cache /tmp/enc_cache
python scripts/12_seed_variance.py            # -> results/seed_variance.json
```

`--out` keeps a repeat from overwriting the primary artefact. `--encode-cache`
stores each condition's encoded splits under a hash of both tokenizers' metadata,
the special-token ids, the length caps and the data, and re-encodes the first 150
pairs to verify a hit, so the seed-independent target encoding — the dominant
cost of the SentencePiece conditions — is paid once. `12_seed_variance.py`
accepts a repeat only if its configuration fingerprint matches the primary one
apart from the seed *and* it covers the same conditions, so an interrupted run
cannot silently shrink the table, and then writes mean±SD for every quantity the
paper quotes. When `results/seed_variance.json` exists, `08_manuscript.py` states
the largest seed-to-seed SD of chrF beside the bootstrap interval in §5.8 and
sizes the omission in the Limitations; without it, both places disclose the
omission instead of quantifying it. With the two committed repeats, the largest
seed-to-seed SD of chrF is 0.20 points (atom-g-32k) against ±0.39-point
test-set brackets, while the teaching-signal ratios have SD exactly 0 — they
are properties of the targets, not of training.

区间只对留出句对重采样，看不见训练的随机性，因为每个条件只训练一次。额外两个种子
可以从外部补上这一缺口（单张 RTX 2080 Ti 上约 11 小时；有编码缓存时后续种子很快）：
命令同上。`--out` 使重复运行不会覆盖主产物；`--encode-cache` 以两个分词器的元数据、
特殊 token id、长度上限与数据的哈希为键存放各条件已编码的切分，并重新编码前 150 句
以校验命中，因此与种子无关的目标编码（SentencePiece 各条件的主要开销）只需付一次。
`12_seed_variance.py` 仅在重复运行的配置指纹除种子外与主运行一致、且覆盖相同条件时
才接受它——中断的运行不得悄悄缩小表格——随后为稿件引用的每一个量写出均值±标准差。
当 `results/seed_variance.json` 存在时，`08_manuscript.py` 会在 §5.8 的 bootstrap 区间
旁给出 chrF 的最大种子间标准差，并在局限性中量化这一遗漏；不存在时，两处只作披露。
在已随仓库发布的两个重复运行下，chrF 的最大种子间标准差为 0.20 点（atom-g-32k），
而测试集方括号为 ±0.39 点；教学信号之比的标准差恰为 0——它们是目标的性质，
而非训练的性质。

Every interval quoted in the manuscript is a sentence-level bootstrap percentile
interval over the same resampled units, `--bootstrap 2000` draws at a fixed
`--bootstrap-seed`, computed from per-sentence sufficient statistics rather than
by retraining. chrF, BLEU and bits-per-character are ratios of corpus totals,
not means of per-sentence scores, so each draw re-derives the ratio from the
resampled totals; averaging per-sentence scores would estimate something else.
`tests/test_metrics.py` pins that contract.
`08_manuscript.py --lang en|zh|both` selects the language of the built file.

稿件中引用的每一个区间都是句级 bootstrap 百分位区间：在同一批重采样单元上取
`--bootstrap 2000` 次、固定 `--bootstrap-seed`，并由每句的充分统计量算出，无需重训模型。
chrF、BLEU 与每字符比特都是语料总量的比值，而非逐句分数的均值，因此每一次抽样都要从
重采样后的总量重新推出该比值；对逐句分数取均值估计的是另一个量。`tests/test_metrics.py`
固定了这一约定。`08_manuscript.py --lang en|zh|both` 选择所生成文件的语言。

Figures are drawn from code-point boxes, never from Khmer glyphs: matplotlib
cannot shape combining marks, and an unshaped rendering would misrepresent
the script. Khmer strings appear only in the manuscript, where the Word
layout engine shapes them correctly.

图一律用码点方框绘制，绝不直接渲染高棉字形：matplotlib 无法对组合符号整形，
未整形的渲染会歪曲该文字。高棉语字符串只出现在稿件中（Word 排版引擎可正确整形）。

## Layout / 目录

```
khmertok/            the library
  orthography.py     Khmer atoms, legality predicates, misplaced-coeng repair
  abugida.py         the same, parameterised over six abugidas (Experiment 2b)
  bpe.py             pretokenizers, BPE training/encoding, span tracking
  constrained.py     atom-constrained decoding (ACD) over a frozen vocab
  metrics.py         CBA / SAR / IFR, tiling invariant, vocab diagnostics,
                     the sentence-level bootstrap behind every interval
  adapters.py        one interface over HF tokenizers, SentencePiece, BPE
  data.py            corpus loading and normalisation
scripts/             experiments 01-12 + run_all driver
tests/               37 assertion-based checks (run as scripts)
data/                corpus snapshot + multiscript corpora + DATA_CARD
models/              the tokenizers this project trains (committed);
                     models/nllb/ holds those of the translation probe
results/             JSON outputs of every experiment (committed)
figures/             PNG figures (committed); figN_*.png is Figure N of the paper
paper/               not committed; 08_manuscript.py writes the three manuscript
                     variants here when you build them locally
```

## Metrics / 指标

* **CBA** (cluster boundary alignment): fraction of token boundaries that
  coincide with atom boundaries. 1 = never cuts a cluster.
  **CBA（簇边界对齐率）**：与原子边界重合的 token 边界比例；1 = 从不切断字符簇。
* **SAR** (split atom rate): fraction of atoms cut into ≥2 tokens.
  **SAR（原子切分率）**：被切成 ≥2 个 token 的原子比例。
* **IFR** (illegal fragment rate): fraction of Khmer tokens violating the
  legality predicate (orphan leading coeng/mark, dangling coeng, coeng on a
  non-subscriptable code point).
  **IFR（非法碎片率）**：违反合法性谓词的高棉语 token 比例（孤立起始 coeng/符号、
  悬空 coeng、coeng 作用于不可下标码点）。

Every evaluation first checks the *tiling invariant*: the reported spans must
cover exactly the non-whitespace characters of the source string, so a lossy
tokenizer cannot score.

每次评估先检查*铺满不变式*：所报 span 必须恰好覆盖源串的全部非空白字符，
因此有损的分词器无法得分。

## Licence / 许可

Code: MIT (see `LICENSE` and `NOTICE`). Corpus snapshot: CC BY-SA 4.0 (Wikimedia
contributors), see `data/DATA_CARD.md`. Cross-script corpora: Tatoeba
exports CC BY 2.0 FR (Thai, Lao, Myanmar, Devanagari, and the Tibetan
control sample) and the Tibetan Wikipedia dump CC BY-SA 4.0. Parallel
data for the translation probe: OPUS NLLB en–km, CC BY 4.0.
代码采用 MIT 许可（见 `LICENSE` 与 `NOTICE`）；语料快照采用 CC BY-SA 4.0（维基媒体贡献者），
见 `data/DATA_CARD.md`。跨文字语料：Tatoeba 导出库采用 CC BY 2.0 FR（泰语、老挝语、
缅甸语、天城文及藏语对照样本），藏语 Wikipedia 转储采用 CC BY-SA 4.0。翻译探针所用
平行语料：OPUS NLLB en–km，CC BY 4.0。
