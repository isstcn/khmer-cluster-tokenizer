"""Build the Word manuscript, bilingual or single-language.

Every quantitative claim in the text is injected from ``results/*.json`` at
build time, so the numbers in the manuscript can never drift away from the
numbers produced by the experiment scripts.  Run the experiments first
(``run_all``), then this script.

``--lang both`` (the default) lays the two languages out for revision: section
headings carry both on one line ("1. Introduction 引言") and body paragraphs are
borderless two-column tables, English left and Chinese right, one row per
paragraph.  ``--lang en`` and ``--lang zh`` drop the other language entirely and
use ordinary full-width paragraphs -- that is the file to submit, since a journal
will not take a two-column bilingual manuscript.

Usage
-----
    python scripts/08_manuscript.py                     # paper/manuscript_bilingual.docx
    python scripts/08_manuscript.py --lang en           # paper/manuscript_en.docx
"""
from __future__ import annotations

import argparse
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

EN_FONT = "Times New Roman"
ZH_FONT = "SimSun"          # 宋体
#: MDPI's template is A4; python-docx defaults to US Letter, which silently
#: widens the text column to 16.8 cm and lets every fixed-width table drift.
PAGE_W, PAGE_H = 21.0, 29.7
#: page width minus the two 2.4 cm margins -- the hard ceiling on any table
TEXT_W = PAGE_W - 4.8
COL_W = Cm(TEXT_W / 2 - 0.1)

#: which languages the built document carries: "both" lays English and Chinese
#: out side by side for revision, while "en" and "zh" produce the single-language
#: file a journal actually wants.  Set from --lang in main().
LANG = "both"

GREY = RGBColor(0x44, 0x44, 0x44)


def want(lang: str) -> bool:
    """Is ``lang`` ("en"/"zh") part of the document being built?"""
    return LANG == "both" or LANG == lang


def bi_join(en: str, zh: str, sep: str = " / ") -> str:
    """Cell text for the active language mode(s), for use inside tables."""
    if LANG == "en":
        return en
    if LANG == "zh":
        return zh
    return en + sep + zh


# --------------------------------------------------------------------------
# results access
# --------------------------------------------------------------------------
def load(name: str) -> dict:
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)


def load_opt(name: str) -> dict:
    """An artefact that exists only once the optional experiment has run."""
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def f4(x): return f"{x:.4f}"
def f3(x): return f"{x:.3f}"
def f2(x): return f"{x:.2f}"
def f1(x): return f"{x:.1f}"
def pc(x, d=1): return f"{100 * x:.{d}f}%"


DIAG = load("diagnosis.json")
CORP = DIAG["corpus"]
G = DIAG["conditions"]["grapheme/norm"]
S = DIAG["conditions"]["syllable/norm"]
RAWR = DIAG["conditions"]["grapheme/raw"]
INTR = load("intrinsic.json")["models"]
LM = load("lm.json")
TAXFULL = load("token_tax.json")
TAX = TAXFULL["tokenizers"]
CTX = TAXFULL["args"]["ctx"]
NTAX = TAXFULL["args"]["sentences"]
#: the Khmer side is every qualifying sentence the snapshot holds, which is
#: fewer than the --sentences cap the English side is drawn to, so the caption
#: reports the counts actually scored rather than the requested one
NTAX_KM = TAX["xlmr-base"]["km"]["sentences"]
NTAX_EN = TAX["xlmr-base"]["en"]["sentences"]
if "en" not in TAX["xlmr-base"]:
    raise SystemExit(
        "results/token_tax.json has no English side, so the token tax is "
        "undefined. Re-run scripts/05_token_tax.py with NLLB_ZIP pointing at "
        "the OPUS NLLB en-km.txt.zip.")
EX = load("examples.json")

XS = load("cross_script.json")
XSC = XS["conditions"]
XS_LANGS = ["km", "th", "lo", "my", "hi", "bo"]
XS_NAME = {"km": "Khmer", "th": "Thai", "lo": "Lao", "my": "Myanmar",
           "hi": "Devanagari", "bo": "Tibetan"}
XS_SCRIPT = {"km": "Khmr", "th": "Thai", "lo": "Laoo", "my": "Mymr",
             "hi": "Deva", "bo": "Tibt"}
#: xlmr-large and me5-base are omitted from the cross-script table because the
#: released provenance record shows all three ship one byte-identical model
XS_TOKS = ["xlmr-base", "mbert-cased", "char-level", "atom-level"]
XS_TOK_LABEL = {"xlmr-base": "XLM-R base = large = mE5",
                "mbert-cased": "mBERT cased",
                "char-level": "character BPE",
                "atom-level": "atom reference"}
XS_ZH = {"km": "高棉语", "th": "泰语", "lo": "老挝语", "my": "缅甸语",
         "hi": "天城文", "bo": "藏语"}
XS_TOK_ZH = {"xlmr-base": "XLM-R base = large = mE5",
             "mbert-cased": "mBERT cased",
             "char-level": "字符 BPE",
             "atom-level": "原子参照"}


def xsc(tok: str, lang: str) -> dict:
    return XSC[tok][lang]


def xs_blind(r: dict) -> bool:
    """True when the vocabulary cannot spell the script at all.

    Such a cell measures coverage, not fragmentation: an IFR of 0 there means
    "every character became <unk>", which is the opposite of a clean tokenization.
    """
    return r["unk_script_char_share"] > 0.5


_us = [(t, l) for l in XS_LANGS for t in XS_TOKS[:3]
       if not xs_blind(xsc(t, l))]
XS_CELLS = len(_us)
XS_POS = sum(1 for t, l in _us if xsc(t, l)["IFR"] > 0)
XS_ORPHAN_POS = sum(1 for t, l in _us if xsc(t, l)["IFR_orphan"] > 0)
_mt, _ml = max(_us, key=lambda tl: xsc(*tl)["IFR"])
XS_MAX = xsc(_mt, _ml)
_vals = sorted(xsc(t, l)["IFR"] for t, l in _us)
XS_MED = (_vals[(XS_CELLS - 1) // 2] + _vals[XS_CELLS // 2]) / 2
#: the same count restricted to vocabularies shipped by someone else, which is
#: what the abstract's "every deployed vocabulary" claims; the character-level
#: row of Table 6 is ours and is discussed separately
_dep = [(t, l) for t, l in _us if t in ("xlmr-base", "mbert-cased")]
XS_DEP_CELLS = len(_dep)
XS_DEP_POS = sum(1 for t, l in _dep if xsc(t, l)["IFR"] > 0)
XS_DEP_MAX = xsc(*max(_dep, key=lambda tl: xsc(*tl)["IFR"]))
#: why the atom reference row is not exactly zero everywhere
XS_RES = XS["atom_reference_residue"]
XS_RES_BAD = sum(r["illegal_atoms"] for r in XS_RES.values())
XS_RES_ATOMS = sum(r["atoms"] for r in XS_RES.values())
XS_RES_MAX = max(r["illegal_atom_rate"] for r in XS_RES.values())
XS_RES_LANGS = [l for l in XS_LANGS if XS_RES[l]["illegal_atoms"]]

DS = load("downstream.json")
DSC = DS["conditions"]
DS_ORDER = ["ws-char-32k", "atom-g-32k", "xlmr", "xlmr-acd", "xlmr-acd-mask"]
DS_LABEL = {"ws-char-32k": "character BPE 32k (NLLB recipe)",
            "atom-g-32k": "CA-BPE 32k (grapheme atoms)",
            "xlmr": "XLM-R vocabulary, vanilla",
            "xlmr-acd": "XLM-R vocabulary + ACD",
            "xlmr-acd-mask": "XLM-R vocabulary + ACD + legality mask"}
_missing = [c for c in DS_ORDER if c not in DSC]
if _missing:
    raise SystemExit(
        "results/downstream.json is missing conditions: "
        + ", ".join(_missing)
        + ". Finish scripts/11_translation.py before building the manuscript.")


def dsc(name: str) -> dict:
    return DSC[name]


def ci_str(d: dict | None, scale: float = 100.0, nd: int = 2) -> str:
    """Render a stored bootstrap interval as "[lo, hi]", or "" if absent."""
    if not d:
        return ""
    return f"[{scale * d['lo']:.{nd}f}, {scale * d['hi']:.{nd}f}]"


def ci_cell(v: float, ci: dict | None, nd: int, pct: bool = True) -> str:
    """A table cell carrying its bootstrap interval on a second line.

    ``v`` is a fraction either way; ``pct`` only decides whether the head is
    typeset with a percent sign.
    """
    head = pc(v, nd) if pct else f"{100 * v:.{nd}f}"
    tail = ci_str(ci, nd=nd)
    return head + ("\n" + tail if tail else "")


def ci_num(v: float, ci: dict | None, nd: int = 4) -> str:
    """The same, for a plain quantity that is not a percentage."""
    tail = ci_str(ci, scale=1.0, nd=nd)
    return f"{v:.{nd}f}" + ("\n" + tail if tail else "")


def overlaps(a: dict | None, b: dict | None) -> bool:
    """Do two stored intervals intersect?  False when either is absent."""
    return bool(a and b and a["lo"] <= b["hi"] and b["lo"] <= a["hi"])


#: how far apart the five tokenizer conditions actually land on chrF, in points.
#: The spread is what licenses the claim that chrF cannot detect the defect: a
#: metric that moves less than its own sampling noise across a 44-fold change in
#: teaching-signal illegality is not evidence of absence.
DS_CHRF = {c: 100 * dsc(c)["output"]["chrF"]["score"] for c in DS_ORDER}
DS_CHRF_SPREAD = max(DS_CHRF.values()) - min(DS_CHRF.values())
DS_IFR = {c: dsc(c)["target_piece_IFR"]["IFR"] for c in DS_ORDER}
DS_IFR_RATIO = DS_IFR["ws-char-32k"] / DS_IFR["atom-g-32k"]

#: seed-to-seed training variance, present only once the optional repeat has
#: been run (scripts/12_seed_variance.py); every use below degrades gracefully
SV = load_opt("seed_variance.json")
SV_SEEDS = SV.get("seeds", [])
SV_CHRF_SD = {c: v["chrF"]["sd"] for c, v in SV.get("conditions", {}).items()
              if "chrF" in v}
SV_SD_MAX = max(SV_CHRF_SD.values()) if SV_CHRF_SD else None
SV_SD_ARG = (max(SV_CHRF_SD, key=SV_CHRF_SD.get) if SV_CHRF_SD else "")
#: the repeats are artefacts in their own right, so the Data Availability
#: Statement names them -- but only the ones that actually exist
SV_EXTRA = [s for s in SV_SEEDS if s != DS.get("fingerprint", {}).get("seed")]
_SV_FILES = ", ".join(f"results/downstream_seed{s}.json" for s in SV_EXTRA)
SV_DAV_EN = (f", including the per-seed repeats of the translation ladder "
             f"({_SV_FILES}) and their reduction, results/seed_variance.json, "
             f"and the code that regenerates them."
             if SV_EXTRA else ", and the code that regenerates them.")
SV_DAV_ZH = (f"——包括翻译阶梯的逐种子重复（{_SV_FILES.replace(', ', '、')}）"
             f"及其归约结果 results/seed_variance.json"
             if SV_EXTRA else "")

#: the public companion repository; the cover letter and README quote the same
#: URL, so all three must be changed together
REPO_URL = "https://github.com/isstcn/khmer-cluster-tokenizer"

XLMR, CH, SPV = G["xlmr-base"], G["char-level"], G["xlmr-sp-vanilla"]
ACD, MB, ME5 = G["acd-g-repair"], G["mbert-cased"], G["me5-base"]
XLMR_S, ACD_S = S["xlmr-base"], S["acd-s-repair"]
VOC = XLMR["vocab"]
APR = VOC["atom_piece_rate"]


def im(cfg: str, v: int) -> dict:
    return INTR[f"{cfg}__v{v}"]


def lmrun(cfg: str) -> dict:
    return LM["runs"][cfg]


# --------------------------------------------------------------------------
# docx helpers
# --------------------------------------------------------------------------
def _trpr(row, tag: str) -> None:
    """Insert a row-level property (``w:cantSplit``, ``w:tblHeader``)."""
    tr = row._tr
    trPr = tr.get_or_add_trPr()
    if trPr.find(qn(tag)) is None:
        trPr.append(OxmlElement(tag))


def no_split(row) -> None:
    """Keep a table row on one page instead of cutting it mid-cell.

    Without this Word happily breaks a data row -- or, in the bilingual file,
    an English/Chinese pair -- across a page boundary, leaving an orphan
    fragment such as a stray "15.52]" at the top of the next page.
    """
    _trpr(row, "w:cantSplit")


def repeat_header(row) -> None:
    """Repeat the row as the table header on every page the table spans."""
    _trpr(row, "w:tblHeader")


def keep_next(p) -> None:
    """Glue a heading/caption to whatever follows it."""
    p.paragraph_format.keep_with_next = True
    return p


def _line_numbering():
    """Continuous line numbers in the left margin, one per line.

    MDPI asks for them on submission so reviewers can cite a line instead of
    describing where on the page something sits.
    """
    el = OxmlElement("w:lnNumType")
    el.set(qn("w:countBy"), "1")
    el.set(qn("w:restart"), "continuous")
    el.set(qn("w:distance"), "360")     # 0.25 inch of gutter
    return el


def _run(p, text, zh=False, size=10.5, bold=False, italic=False,
         color=None, sup=False):
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    if sup:
        r.font.superscript = True
    if color is not None:
        r.font.color.rgb = color
    r.font.name = ZH_FONT if zh else EN_FONT
    r._element.rPr.rFonts.set(qn("w:eastAsia"), ZH_FONT)
    return r


def _marked(p, parts, size, zh=False, color=None):
    """Emit (text, is_superscript) segments as one line, for author markers."""
    for text, sup in parts:
        _run(p, text, zh=zh, size=size, color=color, sup=sup)


def bi(doc, en: str, zh: str, size: float = 10.5) -> None:
    """A body paragraph in the active language(s).

    In ``both`` mode this is one borderless two-column row, English left and
    Chinese right, so the two can be revised against each other.  A
    single-language file gets an ordinary full-width paragraph instead, because
    a half-empty table is what a journal sees as a formatting defect.
    """
    if LANG != "both":
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.space_before = Pt(0)
        _run(p, zh if LANG == "zh" else en, zh=(LANG == "zh"), size=size)
        return
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    no_split(t.rows[0])
    for i in range(2):
        t.columns[i].width = COL_W
        t.rows[0].cells[i].width = COL_W
    for cell, text, is_zh in ((t.rows[0].cells[0], en, False),
                              (t.rows[0].cells[1], zh, True)):
        cell.paragraphs[0].paragraph_format.space_after = Pt(6)
        cell.paragraphs[0].paragraph_format.space_before = Pt(0)
        _run(cell.paragraphs[0], text, zh=is_zh, size=size)


def h1(doc, en: str, zh: str) -> None:
    p = doc.add_paragraph()
    keep_next(p)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    if want("en"):
        _run(p, en + ("  " if want("zh") else ""), size=13, bold=True)
    if want("zh"):
        _run(p, zh, zh=True, size=13, bold=True)


def h2(doc, en: str, zh: str) -> None:
    p = doc.add_paragraph()
    keep_next(p)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    if want("en"):
        _run(p, en + ("  " if want("zh") else ""), size=11.5, bold=True)
    if want("zh"):
        _run(p, zh, zh=True, size=11.5, bold=True)


def caption(doc, en: str, zh: str, keep: bool = True) -> None:
    """A table caption (above the table, so it must not be left behind).

    ``keep=False`` is for figure captions, which sit *below* their image: the
    image paragraph carries keep-with-next instead, and gluing the caption to
    the following body text would only drag it to the wrong page.
    """
    p = doc.add_paragraph()
    if keep:
        keep_next(p)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    if want("en"):
        _run(p, en + (" " if want("zh") else ""), size=9, bold=True)
    if want("zh"):
        _run(p, zh, zh=True, size=9, bold=True)


def data_table(doc, headers: list[str], rows: list[list[str]],
               widths: list[float] | None = None,
               nowrap: list[int] | None = None) -> None:
    """A bordered data table: unbreakable rows, repeating header, fixed widths.

    ``nowrap`` lists the zero-based columns whose cells hold identifiers that
    must never be hyphenated across lines (``ORPHAN_COENG_LEAD`` and friends);
    Word otherwise breaks a Latin word at any character once it exceeds the
    column width.
    """
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    t._tbl.tblPr.append(layout)
    no_split(t.rows[0])
    repeat_header(t.rows[0])
    for row in t.rows[1:]:
        no_split(row)
    if widths:
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
    for j, htext in enumerate(headers):
        c = t.rows[0].cells[j]
        if widths:
            c.width = Cm(widths[j])
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _run(p, htext, size=8.5, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            c = t.rows[i].cells[j]
            if widths:
                c.width = Cm(widths[j])
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else \
                WD_ALIGN_PARAGRAPH.CENTER
            if nowrap and j in nowrap:
                p.paragraph_format.word_wrap = False
            _run(p, val, size=8.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def figure(doc, fname: str, en: str, zh: str, width: float = 16.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    keep_next(p)
    p.add_run().add_picture(os.path.join(FIG, fname), width=Cm(width))
    caption(doc, en, zh, keep=False)


# --------------------------------------------------------------------------
def build(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = EN_FONT
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), ZH_FONT)
    for s in doc.sections:
        s.page_width = Cm(PAGE_W)
        s.page_height = Cm(PAGE_H)
        s.top_margin = Cm(2.2)
        s.bottom_margin = Cm(2.2)
        s.left_margin = Cm(2.4)
        s.right_margin = Cm(2.4)
        s._sectPr.append(_line_numbering())

    # ---------------- title ----------------
    if want("en"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _run(p, "Orthography-Constrained Subword Tokenization for Khmer: "
                "Eliminating Illegal Cluster Fragments and Reducing the "
                "Token Tax", size=15, bold=True)
    if want("zh"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _run(p, "面向高棉语的正字法约束子词切分：消除非法字符簇碎片并降低 token 税负",
             zh=True, size=15 if LANG == "zh" else 13.5, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _authors_en = [("Zhou Zili ", False), ("1", True),
                   (", Lu Changyu ", False), ("2", True), (",", False),
                   ("*", True)]
    _authors_zh = [("周子力 ", False), ("1", True), ("，陆昶宇 ", False),
                   ("2", True), ("，", False), ("*", True)]
    if want("en"):
        _marked(p, _authors_en, 10, color=GREY)
    if want("zh"):
        if want("en"):
            _run(p, " / ", size=10, color=GREY)
        _marked(p, _authors_zh, 10, zh=True, color=GREY)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _aff_en = [("1", True),
               (" Yunnan Normal University, Kunming, China; ", False),
               ("2", True),
               (" Yunnan ATMB Sub-bureau, Kunming, China  ", False),
               ("*", True), (" Correspondence: isstcn@126.com", False)]
    _aff_zh = [("1", True), (" 云南师范大学，中国昆明；", False),
               ("2", True), (" 云南空管分局，中国昆明  ", False),
               ("*", True), (" 通讯作者：isstcn@126.com", False)]
    if want("en"):
        _marked(p, _aff_en, 9.5, color=GREY)
    if want("zh"):
        if want("en"):
            _run(p, " / ", size=9.5, color=GREY)
        _marked(p, _aff_zh, 9.5, zh=True, color=GREY)

    # ---------------- abstract ----------------
    h1(doc, "Abstract", "摘要")
    bi(doc,
       "Khmer is an abugida written without inter-word spaces; its functional "
       "orthographic unit, the character cluster, is invisible to tokenizers "
       "that merge characters. On "
       f"{CORP['eval_sentences']:,} held-out sentences, deployed multilingual "
       "tokenizers emit illegal cluster fragments (unrenderable marks and "
       f"coengs) in {pc(XLMR['IFR'])} of Khmer tokens "
       f"(XLM-R base/large, mE5), {pc(SPV['IFR'])} under SentencePiece "
       f"and {pc(CH['IFR'])} under character-level segmentation. Three "
       "auditable metrics formalise legality. The pathology is inventory, not "
       "search: atom-constrained Viterbi "
       "decoding over the frozen XLM-R vocabulary lowers it only to "
       f"{pc(ACD['IFR'])}. CA-BPE, byte-pair encoding over orthographic "
       "atoms, cannot cut one: its illegal fragment rate is exactly "
       "zero at every vocabulary size, with no compression penalty "
       f"above 16k ({f2(im('atom-g', 32000)['bytes_per_token'])} vs. "
       f"{f2(im('ws-char', 32000)['bytes_per_token'])} bytes per token at "
       "32k). A repair for the misplaced coeng, the dominant web corruption, "
       f"removes all {CORP['misplaced_coeng_total']} instances. "
       "Khmer costs "
       f"{f2(TAX['xlmr-base']['fertility_ratio_bytes'])}× more tokens per "
       f"byte than English, shrinking a {CTX}-token context from "
       f"{f0(TAX['xlmr-base']['ctx_capacity_en_chars'])} to "
       f"{f0(TAX['xlmr-base']['ctx_capacity_km_chars'])} characters. "
       f"All {XS_DEP_CELLS} deployed tokenizer–script cells "
       "(Thai, Lao, Myanmar, Devanagari, Tibetan) fragment their script. "
       "In an en→km transformer, "
       f"{pc(DS_IFR['ws-char-32k'])} of the character recipe's targets are "
       f"illegal against {pc(DS_IFR['atom-g-32k'], 2)} for CA-BPE, a "
       f"{DS_IFR_RATIO:.0f}-fold gap invisible in the "
       f"{f2(DS_CHRF_SPREAD)}-point chrF spread. Legality must be measured "
       "directly, not inferred from translation quality; code and "
       "tokenizers are released.",
       "高棉语是一种不使用词间空格的元音附标文字（abugida），其正字法功能单位是"
       "字符簇（character cluster）——而以字符为合并单位的子词分词器对它毫无感知。"
       f"在 {CORP['eval_sentences']:,} 句留出文本上，已部署的多语分词器会输出非法"
       f"字符簇碎片（无法独立渲染的组合符号与 coeng），占高棉语 token 的 "
       f"{pc(XLMR['IFR'])}（XLM-R base 与 large、mE5），SentencePiece 词表为 "
       f"{pc(SPV['IFR'])}，字符级切分为 {pc(CH['IFR'])}。我们以三个可审计指标形式化"
       "定义合法性，并证明该病理属于词表库存问题而非搜索问题：在冻结的 XLM-R 词表上"
       f"施加原子约束 Viterbi 解码，仅能把它降至 {pc(ACD['IFR'])}。CA-BPE 在正字法"
       "原子之上训练字节对编码，不可能切断字符簇：在所有词表规模下非法碎片率恒为"
       f"零，且 16k 以上无压缩代价（32k 下每 token "
       f"{f2(im('atom-g', 32000)['bytes_per_token'])} 字节，字符配方为 "
       f"{f2(im('ws-char', 32000)['bytes_per_token'])} 字节）。针对最主要的网页损坏"
       f"——错置 coeng——的修复可消除全部 {CORP['misplaced_coeng_total']} 处留出实例。"
       f"高棉语每字节消耗的 token 是英语的 "
       f"{f2(TAX['xlmr-base']['fertility_ratio_bytes'])} 倍，使 {CTX} token 的上下文"
       f"从 {f0(TAX['xlmr-base']['ctx_capacity_en_chars'])} 个字符缩减到 "
       f"{f0(TAX['xlmr-base']['ctx_capacity_km_chars'])} 个。全部 {XS_DEP_CELLS} 个"
       f"已部署词表×文字单元（泰语、老挝语、缅甸语、天城文、藏语）都会切碎其文字。"
       f"在 en→km 变换器中，字符配方的教学目标有 "
       f"{pc(DS_IFR['ws-char-32k'])} 为非法片段，而 CA-BPE 为 "
       f"{pc(DS_IFR['atom-g-32k'], 2)}——相差 {DS_IFR_RATIO:.0f} 倍，却在 "
       f"{f2(DS_CHRF_SPREAD)} 点的 chrF 波动中完全不可见。因此合法性必须被直接度量，"
       "而不能从翻译质量推断；全部代码与分词器均已公开。")
    if want("en"):
        p = doc.add_paragraph()
        _run(p, "Keywords: ", size=10, bold=True)
        _run(p, "Khmer; subword tokenization; byte-pair encoding; orthography; "
                "Unicode grapheme clusters; abugida scripts; low-resource NLP; "
                "token tax; neural machine translation", size=10)
    if want("zh"):
        p = doc.add_paragraph()
        _run(p, "关键词：", zh=True, size=10, bold=True)
        _run(p, "高棉语；子词切分；字节对编码；正字法；Unicode 图簇；元音附标文字；"
                "低资源自然语言处理；token 税负；神经机器翻译", zh=True, size=10)

    # ---------------- 1 introduction ----------------
    h1(doc, "1. Introduction", "1. 引言")
    bi(doc,
       "Tokenization is the first and least examined decision in any neural "
       "language pipeline [1–2]. A tokenizer fixes the alphabet over which a "
       "model learns and the units over which attention operates. It also "
       "sets the deployment budget, because context window, latency and "
       "per-token price are all counted in tokens. For most high-resource "
       "languages this decision is inherited from a handful of multilingual "
       "vocabularies and never revisited. For scripts whose functional unit "
       "is not the character and not the whitespace-delimited word, the "
       "inherited decision is silently wrong.",
       "分词是任何神经语言管线中第一个、也是最缺乏审视的决策 [1–2]。分词器决定了模型"
       "学习所用的字母表，也决定了注意力运算所用的单位。它同时决定了部署预算，因为"
       "上下文窗口、时延与按 token 计价都以 token 计。对多数高资源语言而言，这一决策"
       "继承自少数几个多语词表，从未被重新审视。而对那些功能单位既非字符、也非空格"
       "分隔词的文字而言，这种继承而来的决策是隐性错误的。")
    bi(doc,
       "Khmer, the language of Cambodia and one of the earliest attested "
       "abugidas, is written without inter-word spaces. Its functional unit "
       "is the character cluster: a base consonant, optionally followed by a "
       "subscript consonant introduced by the coeng sign U+17D2, followed by "
       "a stack of dependent vowels and diacritic signs that may be rendered "
       "above, below, before or after the base [3–4]. A cluster is "
       "typographically "
       "and linguistically indivisible; cutting it produces fragments that "
       "no renderer can display and no learner can interpret in isolation.",
       "高棉语是柬埔寨的官方语言，也是最早有文字记载的元音附标文字之一，书写时不使用"
       "词间空格。其功能单位是字符簇：一个基辅音，可选后接由 coeng 符号 U+17D2 引入的"
       "下标辅音，再后接一串依赖元音与变音符号，这些符号可渲染在基字的上方、下方、"
       "前方或后方 [3–4]。字符簇在排版与语言层面均不可分割；切断它所产生的碎片，任何"
       "渲染器"
       "都无法显示，任何学习器也无法孤立地解释。")
    bi(doc,
       "Subword tokenizers (BPE and its unigram variants) learn merges over "
       "characters and therefore have no representation of this constraint "
       "[5–8]. "
       "Our first contribution is an audit: on "
       f"{CORP['eval_sentences']:,} held-out Khmer sentences, "
       f"{pc(XLMR['IFR'])} of the tokens emitted by the XLM-R tokenizer are "
       "illegal cluster fragments, and the figure rises to "
       f"{pc(CH['IFR'])} for character-level segmentation. The fragments are "
       "not exotic: they are orphan combining marks that begin a token "
       "without their base, and dangling coeng signs that end a token "
       "without their subscript.",
       "子词分词器（BPE 及其 unigram 变体）在字符之上学习合并，因而对该约束没有任何"
       f"表示 [5–8]。我们的第一项贡献是一次审计：在 {CORP['eval_sentences']:,} 句留出高棉语"
       f"句子上，XLM-R 分词器输出的 token 中有 {pc(XLMR['IFR'])} 是非法字符簇碎片，"
       f"字符级切分下该比例升至 {pc(CH['IFR'])}。这些碎片并不罕见：它们是没有基字的"
       "孤立组合符号，以及没有下标辅音的悬空 coeng 符号。")
    bi(doc,
       "Our second contribution is diagnostic. One might hope that the "
       "problem lies in the segmentation search, and that a cluster-aware "
       "decoder could fix a frozen vocabulary. We test this with "
       "atom-constrained decoding (ACD), a penalised Viterbi lattice over "
       "the existing XLM-R inventory [9] that charges a large cost for every "
       "illegal piece and every non-boundary cut. ACD improves the illegal "
       f"fragment rate from {pc(SPV['IFR'])} to {pc(ACD['IFR'])} and nothing "
       f"more: only {pc(APR['atom_type_rate'], 1)} of the Khmer vocabulary "
       "types are whole atoms, so the inventory simply does not contain the "
       "pieces a legal segmentation needs. The pathology is an inventory "
       "problem.",
       "我们的第二项贡献是诊断性的。人们或许希望问题出在切分搜索上，从而用一个簇感知"
       "的解码器修复冻结的词表。我们用原子约束解码（ACD）检验这一假设：它是在既有 "
       "XLM-R 库存 [9] 上施加惩罚的 Viterbi 格搜索，对每个非法片段与每次非边界切割"
       "收取高额"
       f"代价。ACD 仅将非法碎片率从 {pc(SPV['IFR'])} 改善到 {pc(ACD['IFR'])}：高棉语"
       f"词表类型中只有 {pc(APR['atom_type_rate'], 1)} 是完整原子，库存中根本不存在"
       "合法切分所需的片段。该病理属于库存问题。")
    bi(doc,
       "Our third contribution is the fix. CA-BPE trains byte-pair encoding "
       "[5–6] "
       "over orthographic atoms instead of characters. Because every base "
       "unit is already a whole cluster, no merge can produce a token that "
       "cuts one. On repaired text the illegal fragment rate is therefore "
       "zero by construction at every vocabulary size. There is no "
       "decoding-time cost, and the training recipe is unchanged apart from "
       "the pretokenizer. We "
       "measure what this legality costs in compression and in "
       "language-model bits per character, and find that above a 16k "
       "vocabulary it costs nothing: the atom tokenizer is marginally "
       "cheaper on both counts.",
       "我们的第三项贡献是修复方案。CA-BPE 在正字法原子（而非字符）之上训练字节对"
       "编码 [5–6]。由于每个基本单位本身已是完整字符簇，任何合并都不可能产生切断字符簇的 "
       "token。因此在修复后的文本上，非法碎片率在每一词表规模下都由构造保证为零。"
       "这既不引入解码期开销，也不改变训练流程（预分词器除外）。我们度量了这一合法性在"
       "压缩率与语言模型每字符比特上的代价，发现在 16k 词表以上并无代价：原子分词器在"
       "这两项上均略优。")
    bi(doc,
       "Our fourth contribution concerns the data itself. Real Khmer web "
       "text contains a systematic corruption in which the coeng is typed "
       f"before the vowel it should follow; {CORP['misplaced_coeng_sentences']} "
       f"of {CORP['eval_sentences']:,} held-out sentences "
       f"({pc(CORP['misplaced_coeng_sentence_rate'])}) carry "
       f"{CORP['misplaced_coeng_total']} such misplacements. UAX #29, the "
       "Unicode segmentation standard [10], cannot see the error and emits a "
       "dangling-coeng cluster for every one of them. We contribute a "
       "conservative repair that restores the canonical order and removes "
       f"all {CORP['uax29_dangling_coeng_atoms']} artefacts, while correctly "
       "leaving spurious coengs untouched.",
       "我们的第四项贡献关乎数据本身。真实的高棉语网页文本存在一种系统性损坏：coeng "
       f"被键入到其应跟随的元音之前；留出集 {CORP['eval_sentences']:,} 句中有 "
       f"{CORP['misplaced_coeng_sentences']} 句（{pc(CORP['misplaced_coeng_sentence_rate'])}）"
       f"共含 {CORP['misplaced_coeng_total']} 处此类错置。Unicode 切分标准 UAX #29 [10] "
       "无法察觉该错误，并为每一处输出一个悬空 coeng 簇。我们给出一种保守的修复算法，"
       f"恢复规范顺序并消除全部 {CORP['uax29_dangling_coeng_atoms']} 处伪影，同时正确地"
       "不改动多余的伪 coeng。")
    bi(doc,
       "Finally, we connect legality to cost. Because multilingual "
       "vocabularies devote a vanishing share of entries to Khmer [11–12] "
       f"({pc(VOC['khmer_share'], 2)} of the XLM-R vocabulary), the same "
       "payload consumes far more tokens in Khmer than in English. We "
       "quantify this token tax for deployed and proposed tokenizers and "
       "translate it into the effective context window a practitioner "
       "actually receives.",
       "最后，我们将合法性与成本联系起来。由于多语词表分配给高棉语的条目占比极小 "
       "[11–12]"
       f"（占 XLM-R 词表的 {pc(VOC['khmer_share'], 2)}），相同内容在高棉语下消耗的 "
       "token 远多于英语。我们对已部署与本文提出的分词器量化了这一 token 税负，并将"
       "其换算为实践者实际获得的有效上下文窗口。")

    # ---------------- 2 background ----------------
    h1(doc, "2. Background and Related Work", "2. 背景与相关工作")
    h2(doc, "2.1 Khmer orthography and the character cluster",
       "2.1 高棉语正字法与字符簇")
    bi(doc,
       "The Khmer block (U+1780–U+17FF) contains 33 consonant letters, 23 "
       "independent vowels, 16 dependent vowels [4,13], and a set of signs and "
       "punctuation. Dependent vowels and signs are combining marks: they "
       "carry no advance of their own and attach to a preceding base. The "
       "coeng sign U+17D2 converts the following consonant into a subscript "
       "form stacked under the base, so a single visual glyph cluster may "
       "encode five or more code points in the order base, coeng, "
       "subscript, vowels, signs. Word boundaries are not marked by spaces; "
       "spaces delimit phrases, not words.",
       "高棉文区块（U+1780–U+17FF）包含 33 个辅音字母、23 个独立元音、16 个依赖"
       "元音 [4,13]，"
       "以及一组符号与标点。依赖元音与符号是组合符号：自身不占字宽，附着于前一个"
       "基字。coeng 符号 U+17D2 将其后的辅音转换为堆叠在基字下方的下标形式，因此一个"
       "视觉字形簇可能按 基字、coeng、下标、元音、符号 的顺序编码五个或更多码点。"
       "词边界不以空格标记；空格分隔的是短语而非词。")
    bi(doc,
       "Khmer NLP has accordingly concentrated on word segmentation as a "
       "supervised sequence-labelling problem, from CRF baselines [14] to "
       "pre-trained Khmer language models and evaluation data [15]. That line of "
       "work treats the cluster as given. Our work is orthogonal and prior: "
       "we ask what the subword layer, which every modern model inserts "
       "before any word-level processing, does to the cluster.",
       "因此高棉语 NLP 一直将词切分作为有监督序列标注问题来研究，从 CRF 基线到高棉语"
       "预训练模型与评测数据 [14–15]。该研究线将字符簇视为既定前提。本文的工作与之正交"
       "且更"
       "靠前：我们追问的是子词层——现代模型在任何词级处理之前都会插入的层——对字符簇"
       "做了什么。")
    h2(doc, "2.2 Subword tokenization and its script bias",
       "2.2 子词切分及其文字偏置")
    bi(doc,
       "Byte-pair encoding learns a merge schedule over a base alphabet and "
       "applies it greedily at inference [5–6]; the unigram model of "
       "SentencePiece "
       "instead prunes a large candidate inventory by likelihood [7–8], and "
       "unsupervised morpheme discovery reaches the same units from the "
       "opposite direction [16]. Both are "
       "trained on whatever the pretokenizer emits, and for Khmer inside "
       "XLM-R [9] that is single characters. Prior work has documented the "
       "downstream cost of this choice (monolingual performance gaps [11], "
       "pruning unfairness [17], and cross-lingual token unfairness [12]), "
       "but has measured it in perplexity or fertility [1], never in "
       "orthographic legality. We argue legality is the prior quantity: a "
       "fragment that cannot be rendered cannot be a meaningful learning unit.",
       "字节对编码在基本字母表上学习合并调度并在推理时贪心应用 [5–6]；SentencePiece "
       "的 "
       "unigram 模型则按似然剪枝一个大型候选库存 [7–8]，无监督语素发现则从相反方向抵达"
       "同样的单位 [16]。二者都在预分词器输出之上训练，而"
       "对 XLM-R [9] 内的高棉语而言，预分词器输出的就是单字符。已有工作记录了这一"
       "选择的"
       "下游代价——单语性能差距 [11]、剪枝不公 [17]、跨语言 token 不公 [12]——但"
       "度量手段是困惑度或"
       "生育率（fertility）[1]，从未是正字法合法性。我们认为合法性是更在先的量：一个"
       "无法"
       "渲染的碎片不可能是有意义的学习单位。")
    h2(doc, "2.3 Unicode grapheme clusters and UAX #29",
       "2.3 Unicode 图簇与 UAX #29")
    bi(doc,
       "UAX #29 defines extended grapheme clusters as the default "
       "user-perceived character unit [10], and its rule GB9c was introduced "
       "to keep Indic consonant–coeng–consonant sequences together. "
       "The rule is a pattern match on well-formed text. On the misplaced-"
       "coeng corruption that dominates Khmer web text, the pattern fails "
       "and the standard emits a cluster ending in a dangling coeng for every "
       "occurrence. Such a cluster is unrenderable. Grapheme clusters are "
       "therefore necessary but not sufficient as a base unit: they must be "
       "paired with a repair of the input.",
       "UAX #29 [10] 将扩展图簇定义为用户感知字符的默认单位，其规则 GB9c 的引入是为了"
       "保持印度系文字中 辅音–coeng–辅音 序列的完整。该规则是对良构文本的模式匹配。"
       "在主导高棉语网页文本的错置 coeng 损坏上，模式匹配失败，标准为每一处输出一个"
       "以悬空 coeng 结尾的簇。这样的簇不可渲染。因此图簇作为基本单位是必要但不"
       "充分的：必须与输入修复配合使用。")
    h2(doc, "2.4 Research questions", "2.4 研究问题")
    bi(doc,
       "RQ1 How prevalent are illegal cluster fragments in deployed Khmer "
       "tokenizations, and what are they made of? RQ2 Can a cluster-aware "
       "search fix a frozen multilingual vocabulary, or is the problem in "
       "the inventory? RQ3 Does training BPE over atoms eliminate illegal "
       "fragments at matched vocabulary sizes, and at what compression "
       "cost? RQ4 Does legality change the tokenization-agnostic modelling "
       "cost in bits per character? RQ5 How large is the Khmer–English token "
       "tax, and does CA-BPE reduce it? RQ6 Is the illegal-fragment pathology "
       "a property of Khmer, or of deploying character-trained vocabularies on "
       "abugidas in general? RQ7 Does the legality of a tokenizer reach a "
       "trained model (its teaching signal and its output), or does it stop "
       "at the tokenization?",
       "RQ1 在已部署的高棉语分词中，非法字符簇碎片有多普遍，其构成如何？RQ2 簇感知的"
       "搜索能否修复冻结的多语词表，还是问题出在库存？RQ3 在匹配词表规模下，在原子之"
       "上训练 BPE 能否消除非法碎片，压缩代价几何？RQ4 合法性是否改变与切分无关的"
       "建模代价（每字符比特）？RQ5 高棉语—英语 token 税负有多大，CA-BPE 能否降低它？"
       "RQ6 非法碎片病理是高棉语的特性，还是把字符上训练的词表部署到元音附标文字上的"
       "普遍后果？RQ7 分词器的合法性是否会触及训练后的模型——其教学信号与其输出——"
       "还是仅止于切分本身？")

    # ---------------- 3 method ----------------
    h1(doc, "3. Method", "3. 方法")
    h2(doc, "3.1 Atoms and legality", "3.1 原子与合法性")
    bi(doc,
       "Definition 1 (atom). Given a granularity g ∈ {grapheme, syllable}, "
       "an atom of a Khmer string is a maximal run consisting of one base "
       "plus its coeng-introduced subscript and its dependent marks "
       "(grapheme granularity), or additionally its coda consonant "
       "(syllable granularity). Definition 2 (legality). A token is legal if "
       "it contains no orphan leading coeng or combining mark, no trailing "
       "dangling coeng, and no coeng applied to a non-subscriptable code "
       "point. Definition 3 (cluster boundary alignment, CBA). The fraction "
       "of token boundaries that coincide with atom boundaries. A tokenizer "
       "with CBA = 1 never cuts an atom. Figure 1 shows an atom and what a "
       "sub-atom cut does to it.",
       "定义 1（原子）。给定粒度 g ∈ {grapheme, syllable}，高棉语串的原子是如下极大"
       "连续段：一个基字加上其 coeng 引入的下标与依赖符号（grapheme 粒度），或再加上"
       "其韵尾辅音（syllable 粒度）。定义 2（合法性）。若一个 token 不含孤立的起始 "
       "coeng 或组合符号、不含结尾的悬空 coeng、且不含作用于不可下标码点的 coeng，则"
       "该 token 合法。定义 3（簇边界对齐率，CBA）。与原子边界重合的 token 边界所占"
       "比例。CBA = 1 的分词器从不切断原子。图 1 展示了一个原子，以及在原子内部切割"
       "所造成的后果。")
    bi(doc,
       "From these we derive two rates. The split atom rate (SAR) is the "
       "fraction of atoms that a tokenizer cuts into two or more tokens. The "
       "illegal fragment rate (IFR) is the fraction of Khmer tokens that "
       "violate Definition 2. SAR measures damage to the linguistic unit; "
       "IFR measures damage to renderability. A character-level tokenizer "
       f"has SAR = {f4(CH['SAR'])} and IFR = {f4(CH['IFR'])}; a perfectly "
       "cluster-aware tokenizer has both equal to zero.",
       "由此导出两个比率。原子切分率（SAR）是被分词器切成两个及以上 token 的原子所占"
       "比例。非法碎片率（IFR）是违反定义 2 的高棉语 token 所占比例。SAR 度量对语言"
       "单位的破坏，IFR 度量对可渲染性的破坏。字符级分词器的 SAR = "
       f"{f4(CH['SAR'])}、IFR = {f4(CH['IFR'])}；完全簇感知的分词器二者均为零。")
    bi(doc,
       "Definitions 1–3 are Khmer-shaped but not Khmer-bound, and RQ6 needs "
       "them elsewhere. The released implementation therefore parameterises "
       "them by script: the atom is the UAX #29 extended grapheme cluster [10] "
       "for every script except Khmer, which keeps its own definition so the "
       "two tables cannot drift apart. The legality predicate is the same "
       "two-tier test with the code-point sets swapped: an orphan leading mark "
       "or linker, a dangling linker, a linker applied to a non-subscriptable "
       "code point, or a doubled linker. The only script-dependent notion is "
       "the linker: a virama-class sign that subscripts a *following* base "
       "(Khmer U+17D2, Myanmar U+1039, Devanagari U+094D). Thai, Lao and "
       "Tibetan have none, so for them the two tiers coincide and every "
       "illegal fragment is an orphan mark. The Unicode Standard [13] assigns "
       "grapheme-break class Other to Myanmar "
       "U+102B, U+102C and U+1038, so UAX #29 breaks *before* them and "
       f"{pc(XS['uax29_caveat']['my']['illegal_atom_rate'])} of the raw "
       "Myanmar clusters begin with a mark, which is illegal before any "
       "tokenizer is involved. The atom is therefore defined as the shortest "
       "UAX #29-consistent unit that satisfies the predicate. This is the "
       "relation the coeng repair bears to UAX #29 in Khmer.",
       "定义 1–3 的形式属于高棉语，但并不局限于高棉语，而 RQ6 需要它们在别处成立。"
       "因此公开实现按文字对其参数化：除高棉语外，原子即 UAX #29 [10] 扩展图簇；高棉语"
       "保留自身定义，以免两张表漂移。合法性谓词是同一套两层检验，仅替换码点集合：孤立的"
       "起始符号或连接符、悬空连接符、作用于不可下标码点的连接符、连续两个连接符。"
       "唯一随文字变化的概念是连接符（linker）：即下标化*后接*基字的 virama 类符号"
       "（高棉语 U+17D2、缅甸语 U+1039、天城文 U+094D）。泰语、老挝语与藏语没有此类"
       "符号，故对它们而言两层检验重合，一切非法碎片皆为孤立符号。Unicode 标准 [13] "
       "将缅甸语 U+102B、U+102C、U+1038 的图簇断类赋为 Other，因而 UAX #29 "
       f"会在其*之前*断开，使原始缅甸语簇中有 {pc(XS['uax29_caveat']['my']['illegal_atom_rate'])} "
       "以符号开头，这在任何分词器介入之前即已非法。因此原子被定义为满足谓词的最短 "
       "UAX #29 相容单位。这正是高棉语中 coeng 修复相对于 UAX #29 的关系。")
    h2(doc, "3.2 Misplaced-coeng repair", "3.2 错置 coeng 修复")
    bi(doc,
       "The corruption has the surface form base vowel* COENG consonant, "
       "where canonical order is base COENG consonant vowel*. The repair "
       "walks back over the intervening marks from each coeng; it fires only "
       "when the base reached is a primary base (not itself subscripted) "
       "and the coeng is followed by a subscriptable consonant. This "
       "condition is what separates a mis-ordered coeng from a spurious one: "
       "a stray coeng before an unrelated following word is left untouched, "
       "which matters because an over-eager repair would silently rewrite "
       "correct text.",
       "该损坏的表面形式为 基字 元音* COENG 辅音，而规范顺序为 基字 COENG 辅音 元音*。"
       "修复算法从每个 coeng 出发回溯跨越其间符号；仅当回溯到的基字是主基字（自身未被"
       "下标化）且 coeng 后接可下标辅音时才触发。该条件正是区分错置 coeng 与伪 coeng "
       "的关键：无关后接词之前的游离 coeng 保持不动。这一点很重要，因为过于激进的修复"
       "会静默改写正确文本。")
    h2(doc, "3.3 CA-BPE: atom-atomic byte-pair encoding",
       "3.3 CA-BPE：原子级字节对编码")
    bi(doc,
       "CA-BPE replaces the character pretokenizer with an atom "
       "pretokenizer: each whitespace-delimited run is reduced to its "
       "repaired atoms, and BPE merges are learned over atom sequences. The "
       "merge operator concatenates two adjacent units, so the invariant "
       "'every vocabulary entry is a union of whole atoms' holds for the "
       "base units and is preserved by every merge. Encoding applies the "
       "learned merge schedule with lowest rank first, exactly as in "
       "standard BPE [5–6]; only the base alphabet changes. Spans are tracked "
       "so "
       "that every emitted token can be checked against the source string, "
       "which is how the round-trip invariant is verified in the released "
       "test suite. A run that is corrupted beyond repair, for example a "
       "coeng followed by a Latin letter, is segmented as an atom that is "
       "itself illegal and enters the vocabulary as a base unit. On repaired "
       "or well-formed text, which is what the normaliser produces, IFR is "
       "zero without further conditions.",
       "CA-BPE 用原子预分词器替换字符预分词器：每个空格分隔的连续段被归约为其修复后"
       "的原子，BPE 合并在原子序列上学习。合并算子连接两个相邻单位，因此"
       "“每个词表条目都是完整原子的并”这一不变式对基本单位成立，并被每次合并保持。"
       "编码按标准 BPE [5–6] 的方式以最低秩优先应用所学合并调度；改变的只是基本"
       "字母表。"
       "我们跟踪 span，使每个输出的 token 都能与源串核对；随附测试套件中的"
       "往返不变式正是以此验证的。超出修复能力的损坏连续段（例如 coeng 后接拉丁字母）"
       "会被切分为本身即非法的原子，并作为基本单位进入"
       "词表。在修复后或良构的文本上（即规范化器的输出），IFR 无条件为零。")
    h2(doc, "3.4 Atom-constrained decoding as a diagnostic",
       "3.4 作为诊断的原子约束解码")
    bi(doc,
       "ACD re-segments each whitespace run with a Viterbi lattice over all "
       "character positions, using every in-vocabulary substring as a "
       "candidate edge scored by its unigram log-probability [8], plus a "
       "penalty "
       "λ_boundary for edges ending off an atom boundary and λ_illegal for "
       "illegal pieces. If the inventory were rich enough, this search would "
       "recover a legal segmentation; the gap between ACD and CA-BPE "
       "therefore isolates the inventory deficit from the search deficit.",
       "ACD 在所有字符位置构成的 Viterbi 格上对每个空格连续段重新切分，以词表内所有"
       "子串为候选边，边权为其 unigram 对数概率 [8]，并对终止于非原子边界的边加收 "
       "λ_boundary、对非法片段加收 λ_illegal。若库存足够丰富，该搜索即可恢复合法"
       "切分；因此 ACD 与 CA-BPE 之间的差距，恰好把库存缺陷与搜索缺陷分离开来。")

    # ---------------- 4 setup ----------------
    h1(doc, "4. Experimental Setup", "4. 实验设置")
    h2(doc, "4.1 Data", "4.1 数据")
    bi(doc,
       f"We use the Khmer Wikipedia dump [18] ({CORP['eval_sentences']:,} "
       f"held-out "
       f"test sentences, {CORP['eval_chars']:,} characters, of which "
       f"{CORP['eval_khmer_chars']:,} are Khmer block characters), split into "
       "train/dev/test and normalised with NFC, invisible-character removal "
       "and whitespace collapsing. The raw, unnormalised test text is kept "
       "separately and is used for the corruption study. English for the "
       "token-tax comparison is sampled from the English side of the OPUS "
       "NLLB en–km release [19]; the Khmer side of that release is "
       "pre-segmented "
       "with roughly twice the space density of natural Khmer and is "
       "therefore excluded.",
       f"我们使用高棉语维基百科语料 [18]（留出测试 {CORP['eval_sentences']:,} 句、"
       f"{CORP['eval_chars']:,} 字符，其中 {CORP['eval_khmer_chars']:,} 为高棉文区块"
       "字符），划分为 train/dev/test，并以 NFC、不可见字符删除与空白折叠进行规范化。"
       "未经规范化的原始测试文本单独保留，用于损坏研究。token 税负对比所用英语采样自 "
       "OPUS NLLB en–km 发布版 [19] 的英语侧；该发布版的高棉语侧经过预切分，空格"
       "密度约为"
       "自然高棉语的两倍，故予以排除。")
    bi(doc,
       "RQ6 needs held-out text in five more scripts, and RQ7 needs a parallel "
       "corpus, whose construction for low-resource language pairs is "
       "itself a published effort [20]. For the former we sample "
       "monolingual sentences per language from the Tatoeba export "
       "(CC BY 2.0 FR) [21] for Thai, Lao, Myanmar and Devanagari; Tibetan "
       "is taken from the official Wikipedia pages-articles dump "
       "(CC BY-SA 4.0) [18] because Tatoeba holds only "
       f"{XS['genre_stability']['bo']['segments']['tatoeba']} Tibetan "
       "sentences, too few to audit. Every segment must be at least 70 % "
       "target-script characters, so the audit measures the script and not "
       "code-switching; nothing is trained on any of these corpora. Because "
       "one language changes source, the genre-stability guard re-scores "
       "Khmer and Tibetan on *both* genres with the same tokenizers "
       "(Section 5.7). For RQ7 we use the English–Khmer parallel release of NLLB "
       "(OPUS, CC BY 4.0) [19]: "
       f"{DS['data']['train']['pairs']:,} sentence pairs for training, "
       f"{DS['data']['dev']['pairs']:,} for development and "
       f"{DS['data']['test']['pairs']:,} held out for testing; the English "
       "side is the source and the Khmer side the target.",
       "RQ6 需要另外五种文字的留出文本，RQ7 需要平行语料——为低资源语对构建此类语料"
       "本身就是一项已发表的工作 [20]。前者自 Tatoeba 导出库（CC BY 2.0 FR）[21] "
       "按语言采样单语句子，用于泰语、老挝语、缅甸语与天城文；藏语则取自官方 "
       "Wikipedia pages-articles 转储（CC BY-SA 4.0）[18]，因为 Tatoeba 仅含 "
       f"{XS['genre_stability']['bo']['segments']['tatoeba']} 句藏语，不足以审计。每个片段"
       "至少 70% 为目标文字字符，故审计度量的是文字本身而非语码转换；这些语料不用于任何"
       "训练。由于有一种语言更换了来源，文体稳定性守卫用同一组分词器在*两种*文体上重新"
       "计分高棉语与藏语（第 5.7 节）。RQ7 使用 NLLB 的英—高棉平行发布版（OPUS，CC BY 4.0）[19]："
       f"训练 {DS['data']['train']['pairs']:,} 句对，开发 {DS['data']['dev']['pairs']:,} 句对，"
       f"留出测试 {DS['data']['test']['pairs']:,} 句对；英语为源，高棉语为目标。")
    h2(doc, "4.2 Tokenizers compared", "4.2 对比的分词器")
    bi(doc,
       "References: the deployed tokenizers of XLM-R base and large [9], "
       "multilingual BERT (mBERT) [22] and multilingual E5 (mE5) [23] "
       "(all WordPiece/unigram over "
       "characters, loaded through the transformers library [24]), the "
       "original XLM-R SentencePiece model [7] scored through its proto "
       "output, "
       "and a character-level reference. Ours: ACD over the frozen XLM-R "
       "SentencePiece inventory at grapheme and syllable granularity, with "
       "and without repair; and CA-BPE trained from scratch at vocabulary "
       "sizes 8k/16k/32k/64k over three base units: characters (the "
       "SentencePiece recipe), grapheme atoms and syllable atoms. The base "
       "unit is therefore the only variable.",
       "参照组：XLM-R base 与 large [9]、多语 BERT（mBERT）[22]、"
       "multilingual-E5（mE5）[23] 所部署的"
       "分词器（均为字符上的 WordPiece/unigram，经 transformers 库 [24] 加载）、"
       "通过 proto 输出计分的原始 XLM-R SentencePiece 模型 [7]，"
       "以及字符级参照。本文方法：在冻结的 XLM-R SentencePiece 库存上、grapheme 与 "
       "syllable 两种粒度、带修复与不带修复的 ACD；以及从零训练的 CA-BPE，词表规模 "
       "8k/16k/32k/64k，三种基本单位——字符（SentencePiece 配方）、grapheme 原子、"
       "syllable 原子——从而使基本单位成为唯一变量。")
    bi(doc,
       "Two additions serve RQ6 and RQ7. The cross-script audit adds an "
       "*atom-level reference*: the repaired atoms themselves, scored as if "
       "each were one token. It is the best any tokenizer could do, with "
       "CBA = 1 and IFR = 0 by construction, and it turns \"CA-BPE reaches "
       "zero\" from a claim about our method into a statement about the unit. "
       "The audit drops xlmr-large and me5-base from its figures because the "
       "released provenance record shows all three XLM-R-family models ship "
       "one byte-identical SentencePiece file; their rows are equal by "
       "construction, and drawing them would triple a single measurement. "
       "The translation probe adds five target-tokenizer conditions over one "
       "fixed English source tokenizer: character BPE at 32k under the NLLB "
       "recipe, CA-BPE at 32k over grapheme atoms, the frozen XLM-R "
       "vocabulary searched vanilla, the same vocabulary searched with ACD, "
       "and the same vocabulary with ACD plus a hard legality mask at "
       "generation time. The last two separate a search-side remedy from a "
       "mask-side one; the first two isolate the base unit at matched size.",
       "另有两处补充服务于 RQ6 与 RQ7。跨文字审计加入*原子级参照*：即修复后的原子本身，"
       "按每个原子一个 token 计分。它是任何分词器所能达到的上限——由构造保证 CBA = 1、"
       "IFR = 0——从而把“CA-BPE 达到零”从关于本文方法的主张，变为关于该单位本身的陈述。"
       "审计在图中略去 xlmr-large 与 me5-base，因为公开的溯源记录显示 XLM-R 系三个模型"
       "搭载的是同一份逐字节相同的 SentencePiece 文件；它们的行由构造而相等，画出它们"
       "等于把一次测量画三遍。翻译探针则在固定的英语源分词器之上加入五种目标分词条件："
       "NLLB 配方下 32k 的字符 BPE、grapheme 原子上 32k 的 CA-BPE、以 vanilla 方式搜索的"
       "冻结 XLM-R 词表、同一词表以 ACD 搜索、以及同一词表在生成时叠加硬性合法性掩码的 "
       "ACD。后两者把搜索侧的补救与掩码侧的补救分开；前两者在匹配规模下隔离基本单位。")
    h2(doc, "4.3 Protocol and reproducibility", "4.3 协议与可复现性")
    bi(doc,
       "Every tokenizer is evaluated through one adapter interface that "
       "returns tokens together with character spans; a shared accumulator "
       "checks that the spans tile exactly the non-whitespace characters of "
       "the source before any metric is computed, so a lossy tokenizer "
       "cannot score. Language-modelling probes share one architecture "
       "(4-layer, 384-dim transformer [25], tied embeddings) and one vocabulary "
       "size, and are reported in bits per character and bits per byte, "
       "which are tokenization-agnostic. The translation probe is a "
       "from-scratch 4-layer, 384-dim, 6-head transformer with tied target "
       "embeddings, trained identically under all five conditions so that the "
       "target tokenizer is the only variable. Quality is scored with chrF "
       "(n = 1…6, β = 2) [26] and an atom-level corpus BLEU. Every "
       "generated sentence is also re-audited for legality, so a condition can "
       "be judged on what it taught and on what it emitted. Both probes are "
       "optimised with "
       "AdamW [27] under a one-cycle learning-rate schedule [28], and every "
       "hyper-parameter they used is recorded in the released results "
       "files. Scripts 01–12 regenerate every table and figure in this "
       "paper from the released code.",
       "每个分词器都通过同一适配器接口评估，返回 token 及其字符 span；共享的累加器在"
       "计算任何指标之前检查 span 是否恰好铺满源串的非空白字符，因此有损的分词器无法"
       "得分。语言模型探针共享同一架构（4 层、384 维 transformer [25]，绑定嵌入）与"
       "同一词"
       "表规模，并以每字符比特与每字节比特报告——二者与切分方式无关。翻译探针为从零"
       "训练的 4 层、384 维、6 头 transformer，目标端嵌入绑定，在五种条件下以完全相同"
       "的方式训练，使目标分词器成为唯一变量；质量以 chrF（n = 1…6，β = 2）[26] "
       "与原子级"
       "语料 BLEU 计分，且每一句生成结果都会被重新审计合法性，因而一个条件既可依其所教"
       "评判，也可依其所发评判。两个探针均以 AdamW [27] 优化、采用 one-cycle 学习率"
       "调度 [28]，其所用的全部超参数均记录于随附的结果文件中。脚本 01–12 可由"
       "随附代码重新生成本文全部表格与图。")

    # ---------------- 5 results ----------------
    h1(doc, "5. Results", "5. 结果")
    h2(doc, "5.1 RQ1: Deployed tokenizers emit illegal fragments",
       "5.1 RQ1——已部署分词器输出非法碎片")
    figure(doc, "fig1_atom_schematic.png",
           "Figure 1. Orthographic atoms and the effect of a sub-atom cut. "
           "(a) the atoms of a Khmer word; (b) a character-based merge cuts "
           "inside an atom and produces an orphan-coeng fragment; (c) CA-BPE "
           "can only cut at atom boundaries.",
           "图 1. 正字法原子与亚原子切割的后果。(a) 某高棉语词的原子；(b) 基于字符的"
           "合并在原子内部切割，产生孤立 coeng 碎片；(c) CA-BPE 只能在原子边界切割。")
    figure(doc, "fig2_legality_references.png",
           "Figure 2. Legality of deployed Khmer tokenizations on "
           f"{CORP['eval_sentences']:,} held-out sentences (grapheme "
           "granularity). mBERT is omitted: with "
           f"{pc(MB['unk_rate'])} of its tokens being <unk> it has no Khmer "
           "segmentation to audit.",
           f"图 2. 已部署高棉语分词在 {CORP['eval_sentences']:,} 句留出集上的合法性"
           f"（grapheme 粒度）。mBERT 被省略：其 token 的 {pc(MB['unk_rate'])} 为 "
           "<unk>，不存在可供审计的高棉语切分。")
    rows = [
        ["char-level", f4(CH["IFR"]), f4(CH["SAR"]), f4(CH["CBA"]), "0.0000",
         f2(CH["tokens_per_sentence"]), f2(CH["bytes_per_token"])],
        ["XLM-R base", f4(XLMR["IFR"]), f4(XLMR["SAR"]), f4(XLMR["CBA"]),
         f4(XLMR["unk_rate"]), f2(XLMR["tokens_per_sentence"]),
         f2(XLMR["bytes_per_token"])],
        ["XLM-R large", f4(G["xlmr-large"]["IFR"]), f4(G["xlmr-large"]["SAR"]),
         f4(G["xlmr-large"]["CBA"]), f4(G["xlmr-large"]["unk_rate"]),
         f2(G["xlmr-large"]["tokens_per_sentence"]),
         f2(G["xlmr-large"]["bytes_per_token"])],
        ["mBERT-cased †", f4(MB["IFR"]), f4(MB["SAR"]), f4(MB["CBA"]),
         f4(MB["unk_rate"]), "–", "–"],
        ["mE5 base", f4(ME5["IFR"]), f4(ME5["SAR"]), f4(ME5["CBA"]),
         f4(ME5["unk_rate"]), f2(ME5["tokens_per_sentence"]),
         f2(ME5["bytes_per_token"])],
        ["XLM-R (SP proto)", f4(SPV["IFR"]), f4(SPV["SAR"]), f4(SPV["CBA"]),
         f4(SPV["unk_rate"]), f2(SPV["tokens_per_sentence"]),
         f2(SPV["bytes_per_token"])],
        ["+ ACD grapheme (ours)", f4(ACD["IFR"]), f4(ACD["SAR"]),
         f4(ACD["CBA"]), f4(ACD["unk_rate"]),
         f2(ACD["tokens_per_sentence"]), f2(ACD["bytes_per_token"])],
        ["+ ACD syllable (ours)", f4(ACD_S["IFR"]), f4(ACD_S["SAR"]),
         f4(ACD_S["CBA"]), f4(ACD_S["unk_rate"]),
         f2(ACD_S["tokens_per_sentence"]), f2(ACD_S["bytes_per_token"])],
    ]
    caption(doc, "Table 1. Legality and efficiency of deployed Khmer "
                 "tokenizations (grapheme granularity unless stated). "
                 "IFR = illegal fragment rate, SAR = split atom rate, "
                 "CBA = cluster boundary alignment. † mBERT is listed for "
                 f"completeness only: {pc(MB['unk_rate'])} of its Khmer tokens "
                 "are <unk>, so its legality scores describe the surviving "
                 "fraction and are not comparable to the other rows.",
            "表 1. 已部署高棉语分词的合法性与效率（除注明外为 grapheme 粒度）。"
            "IFR = 非法碎片率，SAR = 原子切分率，CBA = 簇边界对齐率。† mBERT 仅为"
            f"完整性列出：其高棉语 token 的 {pc(MB['unk_rate'])} 为 <unk>，因此其合法性"
            "分数只描述余下部分，与其他行不可比。")
    data_table(doc, ["tokenizer", "IFR", "SAR", "CBA", "UNK", "tok/sent",
                     "bytes/tok"], rows,
               widths=[3.6, 1.7, 1.7, 1.7, 1.7, 2.0, 2.0])
    bi(doc,
       f"Every deployed tokenizer emits illegal fragments at a double-digit "
       f"percentage (Table 1, Figure 2): {pc(XLMR['IFR'])} of Khmer tokens "
       f"under XLM-R base, "
       "large and mE5, and the three agree to four decimals because they "
       "share one character-level segmentation policy. The violation "
       "composition (Figure 3) is dominated by orphan leading marks, i.e. "
       "tokens that begin with a combining vowel or sign whose base lies in "
       "the previous token. This is the failure mode a renderer cannot "
       "hide. Under syllable granularity the damage doubles "
       f"(SAR {f4(XLMR_S['SAR'])} vs {f4(XLMR['SAR'])}), so the "
       "units being cut are linguistic rather than accidental.",
       f"所有已部署分词器都以两位数的比例输出非法碎片（表 1、图 2）：XLM-R base、"
       f"large 与 mE5 下为"
       f"高棉语 token 的 {pc(XLMR['IFR'])}，三者在小数点后四位完全一致，因为它们共享"
       "同一字符级切分策略。违规构成（图 3）以孤立起始符号为主，即 token 以组合元音或"
       "符号开头而其基字位于前一个 token——正是渲染器无法掩盖的失效模式。在 syllable "
       f"粒度下破坏加倍（SAR {f4(XLMR_S['SAR'])} 对 {f4(XLMR['SAR'])}），因此被切断的"
       "单位是语言性的而非偶然的。")
    figure(doc, "fig3_violation_breakdown.png",
           "Figure 3. Composition of the illegal fragment rate per 1000 "
           "Khmer tokens. Orphan leading marks dominate every deployed "
           "tokenizer; ACD removes most dangling-coeng and orphan-coeng "
           "fragments but cannot remove orphan marks whose base piece does "
           "not exist in the inventory.",
           "图 3. 每 1000 个高棉语 token 的非法碎片率构成。所有已部署分词器均以孤立"
           "起始符号为主；ACD 能消除多数悬空 coeng 与孤立 coeng 碎片，但无法消除那些"
           "基字片段在库存中不存在的孤立符号。")
    h2(doc, "5.2 RQ2: Search cannot fix an inventory",
       "5.2 RQ2——搜索无法修复库存")
    bi(doc,
       f"ACD reduces IFR from {pc(SPV['IFR'])} to {pc(ACD['IFR'])} and raises "
       f"CBA from {f4(SPV['CBA'])} to {f4(ACD['CBA'])}. It still forces a "
       f"split on {pc(ACD['forced_split_rate'])} of its tokens: the lattice "
       "repeatedly finds that no legal piece covers the next atom. The cause "
       "is the inventory. Only "
       f"{pc(APR['atom_type_rate'], 1)} of Khmer vocabulary types "
       f"({VOC['khmer_entries']} entries in a {VOC['vocab_size']:,}-entry "
       f"vocabulary, {pc(VOC['khmer_share'], 2)} of the total) are whole "
       f"atoms, and {VOC['illegal_khmer_entries']} of those Khmer entries are "
       "themselves illegal. Constraining the search over a character-built "
       "inventory recovers a small fraction of the achievable gain; the "
       "inventory must change.",
       f"ACD 将 IFR 从 {pc(SPV['IFR'])} 降至 {pc(ACD['IFR'])}，并将 CBA 从 "
       f"{f4(SPV['CBA'])} 提升至 {f4(ACD['CBA'])}，但其 token 中仍有 "
       f"{pc(ACD['forced_split_rate'])} 是强制切分：格搜索反复发现不存在合法片段能覆盖"
       f"下一个原子，因为高棉语词表类型中仅 {pc(APR['atom_type_rate'], 1)} 是完整原子"
       f"（{VOC['vocab_size']:,} 条词表中仅 {VOC['khmer_entries']} 条高棉语条目，占"
       f" {pc(VOC['khmer_share'], 2)}），且其中 {VOC['illegal_khmer_entries']} 条本身就"
       "非法。在字符构建的库存上约束搜索只能收回可实现增益的一小部分；必须改变库存。")
    h2(doc, "5.3 RQ3: CA-BPE eliminates illegal fragments at matched size",
       "5.3 RQ3——CA-BPE 在匹配规模下消除非法碎片")
    figure(doc, "fig4_vocab_scaling.png",
           "Figure 4. Matched-vocabulary comparison. IFR is exactly zero for "
           "both atom configurations at every vocabulary size, while the "
           "character recipe merely falls from 0.136 (8k) to 0.058 (64k) and "
           "never reaches zero. The larger base alphabet of the atom recipe "
           "costs tokens only at 8k, where just 988 merges fit inside the "
           "budget; from 32k upward it is also the cheaper tokenization.",
           "图 4. 匹配词表对比。两种原子配置在每一词表规模下 IFR 恒为零，而字符配方仅从 "
           "0.136（8k）降至 0.058（64k），始终不为零。原子配方更大的基本字母表仅在 8k "
           "处付出 token 代价（预算内只容纳 988 次合并）；自 32k 起它同时也是更省的切分。")
    rows = []
    for cfg, lab in (("ws-char", "characters (SP recipe)"),
                     ("atom-g", "grapheme atoms (CA-BPE)"),
                     ("atom-s", "syllable atoms (CA-BPE)")):
        for v in (8000, 16000, 32000, 64000):
            r = INTR.get(f"{cfg}__v{v}")
            if not r:
                continue
            rows.append([f"{lab} {v // 1000}k", f4(r["IFR"]), f4(r["SAR"]),
                         f4(r["CBA"]), f2(r["bytes_per_token"]),
                         f2(r["tokens_per_sentence"]),
                         str(r["vocab"]["illegal_khmer_entries"])])
    caption(doc, "Table 2. Intrinsic comparison at matched vocabulary size "
                 "(3000 held-out sentences). Illegal vocabulary entries are "
                 "counted over the Khmer part of each learned vocabulary.",
            "表 2. 匹配词表规模下的内在对比（3000 句留出集）。非法词表条目在每个所学"
            "词表的高棉语部分上计数。")
    data_table(doc, ["base unit / vocab", "IFR", "SAR", "CBA", "bytes/tok",
                     "tok/sent", "illegal vocab entries"], rows,
               widths=[4.4, 1.6, 1.6, 1.6, 2.0, 1.9, 2.6])
    bi(doc,
       "The claim holds exactly on the held-out text (Table 2, Figure 4): IFR "
       "and SAR are zero "
       "and CBA is one for both atom configurations at every vocabulary size "
       "that could be trained. The difference is qualitative: the character "
       "recipe accumulates "
       f"{im('ws-char', 32000)['vocab']['illegal_khmer_entries']:,} illegal "
       f"Khmer entries at 32k ({pc(im('ws-char', 32000)['vocab']['illegal_khmer_share_of_khmer'])} "
       "of its Khmer entries), whereas the atom recipe contains only "
       f"{im('atom-g', 32000)['vocab']['illegal_khmer_entries']}. Those are "
       "base units copied verbatim from unrepairable corruptions in the "
       "training text (a coeng followed by a Latin letter or a soft hyphen); "
       "no segmentation can legalise them, and they never surface in the "
       "held-out set. No merged entry is illegal, because a merge of whole "
       "atoms is "
       "a whole-atom union. The syllable-atom configuration could not be "
       f"trained below 64k. Its base alphabet "
       f"({im('atom-s', 64000)['model']['base_units']:,} distinct syllable "
       f"atoms in the training text, against "
       f"{im('atom-g', 64000)['model']['base_units']:,} grapheme atoms and "
       f"{im('ws-char', 64000)['model']['base_units']:,} characters) "
       "already exceeds smaller budgets, a consequence of the script's "
       "combinatorics. Compression is not the price either: at "
       f"32k the atom recipe covers "
       f"{f2(im('atom-g', 32000)['bytes_per_token'])} bytes per token against "
       f"{f2(im('ws-char', 32000)['bytes_per_token'])} for the character "
       f"recipe ({pc(im('atom-g', 32000)['bytes_per_token'] / im('ws-char', 32000)['bytes_per_token'] - 1)}"
       f" more) and needs {f2(im('atom-g', 32000)['tokens_per_sentence'])} "
       "tokens per sentence against "
       f"{f2(im('ws-char', 32000)['tokens_per_sentence'])}. The penalty is "
       "confined to the smallest vocabulary, where a "
       f"{im('atom-g', 8000)['model']['base_units']:,}-unit base alphabet "
       f"leaves room for only {im('atom-g', 8000)['model']['merges']:,} "
       f"merges: at 8k the atom recipe needs "
       f"{f2(im('atom-g', 8000)['tokens_per_sentence'])} tokens per sentence "
       f"against {f2(im('ws-char', 8000)['tokens_per_sentence'])} for the "
       "character recipe.",
       "在留出文本上该主张严格成立（表 2、图 4）：在所有可训练的词表规模下，两种原子"
       "配置的 IFR 与 "
       "SAR 均为零、CBA 为一。所学词表不仅更好，而且在性质上不同：字符配方在 32k 下"
       f"累积 {im('ws-char', 32000)['vocab']['illegal_khmer_entries']:,} 条非法高棉语条目"
       f"（占其高棉语条目的 {pc(im('ws-char', 32000)['vocab']['illegal_khmer_share_of_khmer'])}），"
       f"而原子配方仅含 {im('atom-g', 32000)['vocab']['illegal_khmer_entries']} 条——它们是从"
       "训练文本中不可修复的损坏（coeng 后接拉丁字母或软连字符）逐字复制而来的基本单位，"
       "任何切分都无法使其合法，且从未在留出集上出现。没有任何合并条目是非法的，因为"
       "完整原子的合并仍是完整原子的并。syllable 原子配置在 64k 以下无法训练，因为其"
       f"基本字母表（训练文本中 {im('atom-s', 64000)['model']['base_units']:,} 个不同 "
       f"syllable 原子，而 grapheme 原子为 "
       f"{im('atom-g', 64000)['model']['base_units']:,} 个、字符为 "
       f"{im('ws-char', 64000)['model']['base_units']:,} 个）已超出更小的"
       "的预算——这本身就是关于该文字组合性质的一个发现。压缩同样不是代价：32k 下原子"
       f"配方每 token 覆盖 {f2(im('atom-g', 32000)['bytes_per_token'])} 字节，字符配方为 "
       f"{f2(im('ws-char', 32000)['bytes_per_token'])} 字节（多 "
       f"{pc(im('atom-g', 32000)['bytes_per_token'] / im('ws-char', 32000)['bytes_per_token'] - 1)}），"
       f"每句需要 {f2(im('atom-g', 32000)['tokens_per_sentence'])} 个 token，字符配方为 "
       f"{f2(im('ws-char', 32000)['tokens_per_sentence'])} 个。代价只出现在最小词表处：那里 "
       f"{im('atom-g', 8000)['model']['base_units']:,} 个基本单位只为 "
       f"{im('atom-g', 8000)['model']['merges']:,} 次合并留下空间，因此 8k 下原子配方每句"
       f"需要 {f2(im('atom-g', 8000)['tokens_per_sentence'])} 个 token，而字符配方为 "
       f"{f2(im('ws-char', 8000)['tokens_per_sentence'])} 个。")
    h2(doc, "5.4 RQ4: Modelling cost is unchanged",
       "5.4 RQ4——建模代价不变")
    _nb3 = LM["runs"].get("ws-char", {}).get("bits_per_char_ci", {}).get("resamples")
    _eb5 = (f" Error bars on the two rate panels are 95 % percentile bootstrap "
            f"intervals over the {_nb3:,} resampled test sentences; tokens per "
            f"character is a ratio of counts and carries no interval." if _nb3
            else "")
    _eb5_zh = (f" 两个比率面板上的误差线为对 {_nb3:,} 个重采样测试句子的 95% 百分位 "
               f"bootstrap 置信区间；每字符 token 数是两个计数之比，不含区间。"
               if _nb3 else "")
    figure(doc, "fig5_lm_bits.png",
           "Figure 5. Identical 4-layer transformers trained on each "
           "tokenization of the same text, evaluated in bits per character "
           "and bits per byte. Legality does not cost modelling accuracy."
           + _eb5,
           "图 5. 在同一文本的不同切分上训练的同构 4 层 transformer，以每字符比特与每"
           "字节比特评估。合法性不以建模精度为代价。" + _eb5_zh)
    rows = []
    for cfg, lab in (("ws-char", "characters"), ("atom-g", "grapheme atoms")):
        r = LM["runs"].get(cfg)
        if not r:
            continue
        rows.append([lab, f"{r['vocab_size']:,}",
                     f"{r['params_total'] / 1e6:.2f}",
                     f4(r["fertility_tokens_per_char"]),
                     ci_num(r["bits_per_char"], r.get("bits_per_char_ci")),
                     ci_num(r["bits_per_byte"], r.get("bits_per_byte_ci"))])
    caption(doc, "Table 3. Tokenization-agnostic language-model cost on the "
                 "same held-out text (32k vocabulary, shared architecture)."
                 + (f" Brackets are 95 % percentile bootstrap intervals over "
                    f"the {_nb3:,} resampled test sentences." if _nb3 else ""),
            "表 3. 在同一留出文本上与切分无关的语言模型代价（32k 词表，共享架构）。"
            + (f" 方括号内为对 {_nb3:,} 个重采样测试句子的 95% 百分位 bootstrap 置信区间。"
               if _nb3 else ""))
    data_table(doc, ["base unit", "vocab", "params (M)", "tok/char",
                     "bits/char", "bits/byte"], rows,
               widths=[3.0, 1.8, 2.0, 2.0, 2.7, 2.7])
    a_bits = LM["runs"]["atom-g"]["bits_per_char"]
    c_bits = LM["runs"]["ws-char"]["bits_per_char"]
    a_fert = LM["runs"]["atom-g"]["fertility_tokens_per_char"]
    c_fert = LM["runs"]["ws-char"]["fertility_tokens_per_char"]
    _abi = LM["runs"]["atom-g"].get("bits_per_char_ci")
    _cbi = LM["runs"]["ws-char"].get("bits_per_char_ci")
    #: the claim "legality is free" rests on the probe being unable to resolve
    #: the gap, so the sentence says which of the two situations the intervals
    #: actually show rather than asserting noise in the abstract
    _ovl = overlaps(_abi, _cbi)
    _noise_en = ("the two intervals overlap, so the probe cannot resolve a "
                 "difference of this size in either direction" if _ovl else
                 "the intervals do not overlap, so the atom recipe is better "
                 "by a margin the probe can resolve. Better, rather than "
                 "worse, is the direction that matters here")
    _noise_zh = ("两个区间相互重叠，故该探针在任一方向上都无法分辨这一量级的差异"
                 if _ovl else
                 "两个区间并不重叠，故原子配方以探针可分辨的幅度更优——而更优而非更差，"
                 "正是此处关键的方向")
    bi(doc,
       f"Table 3 and Figure 5 report the probe. The atom tokenizer is "
       f"{pc(1 - a_bits / c_bits)} lower in bits per "
       f"character ({f4(a_bits)} {ci_str(_abi, scale=1.0, nd=4)} against "
       f"{f4(c_bits)} {ci_str(_cbi, scale=1.0, nd=4)}) and essentially "
       f"identical in fertility ({f4(a_fert)} against {f4(c_fert)} tokens "
       f"per character): {_noise_en}. Legality is therefore free twice over, "
       "in modelling accuracy and in token count, as long as the comparison "
       "stays inside Khmer at matched vocabulary size. The cost that remains "
       "is not internal to Khmer: it is the tax Khmer pays relative to the "
       "other languages sharing a multilingual vocabulary, which the next "
       "experiment quantifies.",
       f"表 3 与图 5 给出该探针的结果。原子分词器的每字符比特低 "
       f"{pc(1 - a_bits / c_bits)}（{f4(a_bits)} "
       f"{ci_str(_abi, scale=1.0, nd=4)} 对 {f4(c_bits)} "
       f"{ci_str(_cbi, scale=1.0, nd=4)}），生育率则几乎相同（每字符 {f4(a_fert)} 对 "
       f"{f4(c_fert)} 个 token）：{_noise_zh}。因此，只要比较停留在高棉语"
       "内部且词表规模匹配，合法性就是双重免费的——既不计入建模精度，也不计入 token "
       "数量。剩下的代价根本不来自高棉语内部：它是高棉语相对于共享多语词表的其他语言"
       "所缴纳的税负，下一实验将对其量化。")
    h2(doc, "5.5 RQ5: The token tax", "5.5 RQ5——token 税负")
    figure(doc, "fig6_token_tax.png",
           f"Figure 6. The token tax. (a) tokens per 1000 UTF-8 bytes; the "
           "English column appears only for the multilingual vocabularies, "
           "because for a Khmer-only vocabulary it would measure fallback "
           "rather than allocation. (b) characters of Khmer that fit in a "
           f"{CTX}-token context for each tokenizer, against the English "
           "reference under XLM-R.",
           f"图 6. token 税负。(a) 每 1000 UTF-8 字节所需 token 数；英语列只出现在多语"
           "词表上，因为对纯高棉语词表而言它衡量的是回退而非额度分配。(b) 各分词器在 "
           f"{CTX} token 上下文内可容纳的高棉语字符数，并与 XLM-R 下的英语参照对比。")
    rows = []
    for name, lab in (("xlmr-base", "XLM-R base"), ("me5-base", "mE5 base"),
                      ("ws-char__v32000", "char-BPE 32k"),
                      ("atom-g__v32000", "CA-BPE 32k"),
                      ("char-level", "char-level")):
        r = TAX.get(name)
        if not r:
            continue
        rows.append([lab, f2(r["km"]["bytes_per_token"]),
                     f2(r["en"]["bytes_per_token"]),
                     f2(r["fertility_ratio_bytes"]),
                     f0(r["ctx_capacity_km_chars"]),
                     f0(r["ctx_capacity_en_chars"])])
    caption(doc, f"Table 4. Token tax on {NTAX_KM:,} Khmer and {NTAX_EN:,} "
                 f"English sentences: the English side is drawn to the "
                 f"--sentences {NTAX:,} cap, the Khmer side is every "
                 "qualifying sentence the corpus snapshot holds. "
                 "tax = tokens per byte (Khmer) ÷ tokens per byte "
                 f"(English); ctx = characters fitting in {CTX} tokens. The "
                 "tax column is only comparable across the two multilingual "
                 "rows: for the monolingual tokenizers the English figure "
                 "measures out-of-domain fallback through a vocabulary that "
                 "contains almost no English, not a shared-vocabulary "
                 "allocation. For those rows read the Khmer columns.",
            f"表 4. 在 {NTAX_KM:,} 句高棉语与 {NTAX_EN:,} 句英语上的 token 税负："
            f"英语一侧按 --sentences {NTAX:,} 上限抽取，高棉语一侧则是语料快照中全部"
            "符合条件的句子。"
            "tax = 每字节 "
            "token 数（高棉语）÷ 每字节 token 数（英语）；ctx = "
            f"{CTX} token 内可容纳的字符数。tax 列只在两个多语行之间可比：对单语分词器"
            "而言，英语数字衡量的是在几乎不含英语的词表上的域外回退，而非共享词表的额度"
            "分配；这些行应只读高棉语各列。")
    data_table(doc, ["tokenizer", "km B/tok", "en B/tok", "tax ×",
                     f"ctx{CTX} km", f"ctx{CTX} en"], rows,
               widths=[3.4, 2.2, 2.2, 1.8, 2.4, 2.4])
    km_x = TAX["xlmr-base"]["km"]["bytes_per_token"]
    km_a = TAX["atom-g__v32000"]["km"]["bytes_per_token"]
    cx_x = TAX["xlmr-base"]["ctx_capacity_km_chars"]
    cx_a = TAX["atom-g__v32000"]["ctx_capacity_km_chars"]
    bi(doc,
       "Table 4 and Figure 6 quantify it. Under XLM-R, one token carries "
       f"{f2(TAX['xlmr-base']['km']['bytes_per_token'])} bytes of Khmer but "
       f"{f2(TAX['xlmr-base']['en']['bytes_per_token'])} bytes of English: a "
       f"{f2(TAX['xlmr-base']['fertility_ratio_bytes'])}× tax. A {CTX}-token "
       f"context therefore holds {f0(TAX['xlmr-base']['ctx_capacity_km_chars'])} "
       f"Khmer characters against {f0(TAX['xlmr-base']['ctx_capacity_en_chars'])} "
       "English ones. CA-BPE does not remove the tax, because a Khmer-only "
       "vocabulary is still a small vocabulary. A Khmer-dedicated 32k "
       f"inventory, however, carries {f2(km_a / km_x)}× more bytes per Khmer "
       f"token than the shared multilingual one ({f2(km_a)} against "
       f"{f2(km_x)}), which "
       f"lifts a {CTX}-token context from {f0(cx_x)} to {f0(cx_a)} Khmer "
       f"characters, {pc(cx_a / cx_x - 1)} more. The tax is a budget-"
       "allocation problem, and the allocation can be changed.",
       f"表 4 与图 6 对其量化。在 XLM-R 下，一个 token 承载 "
       f"{f2(TAX['xlmr-base']['km']['bytes_per_token'])} 字节"
       f"高棉语，却承载 {f2(TAX['xlmr-base']['en']['bytes_per_token'])} 字节英语：税负为 "
       f"{f2(TAX['xlmr-base']['fertility_ratio_bytes'])} 倍。因此 {CTX} token 的上下文可容纳 "
       f"{f0(TAX['xlmr-base']['ctx_capacity_km_chars'])} 个高棉语字符，而英语为 "
       f"{f0(TAX['xlmr-base']['ctx_capacity_en_chars'])} 个。CA-BPE 并未消除该税负——纯"
       f"高棉语词表仍然是小词表——但同等规模（32k）的专用高棉语库存，每个高棉语 token "
       f"承载的字节数是共享多语词表的 {f2(km_a / km_x)} 倍（{f2(km_a)} 对 {f2(km_x)}），"
       f"使 {CTX} token 的上下文从 {f0(cx_x)} 个高棉语字符提升到 {f0(cx_a)} 个，多出 "
       f"{pc(cx_a / cx_x - 1)}。因此税负本质上是一个额度分配问题，而分配是可以改变的。")
    h2(doc, "5.6 The misplaced coeng, and qualitative evidence",
       "5.6 错置 coeng 与定性证据")
    figure(doc, "fig7_misplaced_coeng.png",
           "Figure 7. The misplaced-coeng corruption. (a) code-point view of "
           "one instance and its repair; (b) dangling-coeng clusters before "
           "and after repair on the held-out set; (c) prevalence on raw web "
           "text.",
           "图 7. 错置 coeng 损坏。(a) 一个实例及其修复的码点视图；(b) 留出集上修复"
           "前后的悬空 coeng 簇数量；(c) 在原始网页文本中的流行率。")
    tk_x = "xlmr-base (HF)"
    tk_c = next((k for k in EX["words"][0]["tokenizers"]
                 if k.startswith("atom-g")), None)
    picks = [w for w in EX["words"] if w["tokenizers"][tk_x]["illegal"]][:2]
    rows = []
    for w in picks:
        ill = w["tokenizers"][tk_x]["illegal"]
        codes = sorted({c for x in ill for c in x["violations"]})
        rows.append([w["text"],
                     " | ".join(a["text"] for a in w["atoms_grapheme"]),
                     " | ".join(p.replace("▁", "_")
                                for p in w["tokenizers"][tk_x]["pieces"]),
                     " | ".join(p.replace("▁", "_")
                                for p in w["tokenizers"][tk_c]["pieces"])
                     if tk_c else "–",
                     f"{len(ill)} ({', '.join(codes)})"])
    caption(doc, "Table 5. Qualitative comparison on the two words that "
                 "expose both failure modes. Underscore denotes the "
                 "metaspace prefix. The XLM-R column contains fragments that "
                 "cannot be rendered alone; the CA-BPE column contains whole "
                 "atoms only.",
            "表 5. 在能同时暴露两种失效模式的两个词上的定性对比。下划线表示 metaspace "
            "前缀。XLM-R 列包含无法独立渲染的碎片；CA-BPE 列仅含完整原子。")
    data_table(doc, ["word", "grapheme atoms", "XLM-R pieces",
                     "CA-BPE pieces", "illegal pieces (XLM-R)"], rows,
               widths=[2.4, 2.8, 3.2, 2.9, 4.7], nowrap=[4])
    bi(doc,
       "The qualitative pattern is uniform, and Table 5 lists the two words "
       "that expose it: on the first, XLM-R cuts inside the coeng stack and "
       "emits both an orphan coeng and an orphan "
       "mark; on the second it emits a dangling coeng. Those are precisely "
       "the failure modes that Figure 3 shows dominating the corpus, and "
       "CA-BPE returns every atom whole. On the corruption side (Figure 7), the "
       "repair "
       "restores canonical order on all "
       f"{CORP['misplaced_coeng_total']} held-out instances and, by design, "
       "leaves the spurious-coeng control case untouched (0 repairs), which "
       "is the behaviour a production normaliser needs.",
       "定性模式是一致的，表 5 列出暴露这一模式的两个词：在第一个词上，XLM-R 在 "
       "coeng 堆叠内部切割，同时产生孤立 "
       "coeng 与孤立符号；在第二个词上产生悬空 coeng。这些正是图 3 显示主导整个语料"
       "的失效模式，而 CA-BPE 完整返回每一个原子。在损坏一侧（图 7），修复在全部 "
       f"{CORP['misplaced_coeng_total']} 处留出实例上恢复规范顺序，并且按设计不改动"
       "伪 coeng 对照例（0 次修复）——这正是生产环境规范化器所需的行为。")
    bi(doc,
       "One result is negative. Because the canonical "
       "normaliser already applies the repair, the repaired and unrepaired "
       "ACD conditions differ only on raw text. There the difference is "
       "confined to the forced-split counter: with λ_illegal = 200 the "
       "penalised search already routes around every illegal piece, so the "
       "emitted tokenization is identical with and without the repair. The "
       "repair's value is therefore not in the decoder but in the data: it "
       "removes the corruption before atoms are defined and before any "
       "tokenizer is trained, which is where a dangling coeng would "
       "otherwise be copied into the vocabulary as a base unit.",
       "有一项阴性结果。由于规范化器本身已包含该修复，带修复与不带修复的 ACD "
       "条件只在原始文本上不同。在那里，差异仅限于强制切分计数：在 λ_illegal = 200 下，受"
       "惩罚的搜索本就绕开一切非法片段，因此带修复与不带修复所输出的切分完全相同。可见"
       "修复的价值不在解码器，而在数据——它在定义原子、训练任何分词器之前就消除了损坏；"
       "否则悬空 coeng 会作为基本单位被复制进词表。")

    # ---------------- 5.7 RQ6 ----------------
    h2(doc, "5.7 RQ6: The pathology is a property of abugidas, not of Khmer",
       "5.7 RQ6——该病理属于元音附标文字，而非高棉语")
    figure(doc, "fig8_cross_script.png",
           "Figure 8. The same audit on six abugidas, held-out text, grapheme "
           "granularity. Bars are the illegal fragment rate with 95 % "
           "bootstrap intervals over segments; the XLM-R row stands for base, "
           "large and mE5, which the released provenance record shows to be "
           "one byte-identical vocabulary. Hatched cells are coverage "
           "failures: the vocabulary cannot spell the script, so its IFR is "
           "not measurable and is reported as the <unk> share instead. The "
           "dotted cell (mBERT on Tibetan) is partially blind and its rate is "
           "computed on the representable remainder.",
           "图 8. 同一审计在六种元音附标文字、留出文本、grapheme 粒度上的结果。条形为"
           "非法碎片率及按片段 bootstrap 的 95% 区间；XLM-R 一行代表 base、large 与 mE5，"
           "公开溯源记录显示三者为同一份逐字节相同的词表。斜纹单元为覆盖失败：词表无法"
           "拼写该文字，其 IFR 不可测量，故改报 <unk> 占比。点纹单元（mBERT 于藏语）部分"
           "失明，其比率只在可表示的剩余部分上计算。")
    rows = []
    for l in XS_LANGS:
        row = [f"{XS_NAME[l]} ({XS_SCRIPT[l]})",
               f"{XS['corpora'][l]['segments']:,}"]
        for t in XS_TOKS:
            r = xsc(t, l)
            if xs_blind(r):
                row.append(f"<unk> {pc(r['unk_script_char_share'], 0)}")
            else:
                ci = r["IFR_ci"]
                row.append(f"{pc(r['IFR'])} [{100 * ci['lo']:.1f}, "
                           f"{100 * ci['hi']:.1f}]")
        rows.append(row)
    caption(doc, f"Table 6. Illegal fragment rate (%, 95 % bootstrap CI) on "
                 "held-out text in six scripts. A cell marked <unk> is a "
                 "coverage failure, not a clean score: mBERT's vocabulary "
                 "contains zero Khmer and zero Lao entries, and XLM-R's three "
                 f"Tibetan entries. The atom reference is zero by "
                 f"construction; its {XS_RES_BAD} exceptions in "
                 f"{XS_RES_ATOMS:,} atoms are fragments the source text "
                 "itself contains.",
            f"表 6. 六种文字留出文本上的非法碎片率（%，95% bootstrap 区间）。标记 <unk> "
            "的单元是覆盖失败而非干净得分：mBERT 词表不含任何高棉语与老挝语条目，XLM-R "
            f"词表仅含 3 个藏语条目。原子参照由构造为零；其在 {XS_RES_ATOMS:,} 个原子中的 "
            f"{XS_RES_BAD} 个例外，是文本自身所含的碎片。")
    data_table(doc, ["script", "segments", "XLM-R family", "mBERT cased",
                     "char BPE (ours)", "atom reference (ours)"], rows,
               widths=[3.1, 1.6, 2.9, 2.9, 2.85, 2.85])
    _res_txt = "; ".join(f"{XS_RES[l]['illegal_atoms']} in {XS_NAME[l]} "
                         f"({'/'.join(XS_RES[l]['codes'])})"
                         for l in XS_RES_LANGS)
    bi(doc,
       f"The pathology is not Khmer's (Table 6, Figure 8). {XS_POS} of the "
       f"{XS_CELLS} "
       "tokenizer–script cells whose vocabulary can express the script at all "
       f"have a strictly positive illegal fragment rate; the median "
       f"is {pc(XS_MED)} and the maximum {pc(XS_MAX['IFR'])} "
       f"({XS_TOK_LABEL[_mt]} on "
       f"{XS_NAME[_ml]}). The atom-level reference is zero in "
       f"{len(XS_LANGS) - len(XS_RES_LANGS)} of the six scripts and never "
       f"exceeds {pc(XS_RES_MAX, 3)} in the others: {XS_RES_BAD} atoms in "
       f"{XS_RES_ATOMS:,} ({_res_txt}). Each is a fragment the corpus "
       "contains rather than a cut a tokenizer made, so no merge rule can "
       "reach it. That is what \"the unit, not the search, is the problem\" "
       "predicts. Restricting the predicate to orphan marks alone, the "
       "strictly unrenderable cases, leaves every one of the "
       f"{XS_CELLS} cells positive, so no ordering in the table rests on that "
       "choice. Character-level "
       "BPE, trained by us on each script with the same recipe, is the worst "
       "row in every panel ("
       + ", ".join(f"{XS_NAME[l]} {pc(xsc('char-level', l)['IFR'])}"
                   for l in XS_LANGS)
       + "), so the damage tracks the base unit rather than any vendor's "
       "choices.",
       f"该病理并不属于高棉语（表 6、图 8）。在词表至少能表达该文字的全部 {XS_CELLS} "
       f"个分词器×文字单元"
       f"中，非法碎片率严格为正的有 {XS_POS} 个；中位数为 {pc(XS_MED)}，最大为 "
       f"{pc(XS_MAX['IFR'])}（{XS_TOK_ZH[_mt]} 于{XS_ZH[_ml]}）。原子参照在六种文字中的 "
       f"{len(XS_LANGS) - len(XS_RES_LANGS)} 种上为零，在其余文字上也不超过 "
       f"{pc(XS_RES_MAX, 3)}：{XS_RES_ATOMS:,} 个原子中有 {XS_RES_BAD} 个——"
       + "；".join(f"{XS_ZH[l]} {XS_RES[l]['illegal_atoms']} 个"
                   f"（{'/'.join(XS_RES[l]['codes'])}）" for l in XS_RES_LANGS)
       + "——而每一个都是语料自身所含的碎片，而非分词器所切的切口，任何合并规则都无法"
       "触及它们。这正是“问题在单位而非搜索”所预测的。若把谓词限制为孤立符号——即严格"
       f"不可渲染的情形——则 {XS_CELLS} 个单元仍然全部为正，因此表中的任何排序都不依赖于"
       "该选择。由我们以同一配方在每种文字上训练的字符级 BPE 在每一个面板中都是最差的一行——"
       + "、".join(f"{XS_ZH[l]} {pc(xsc('char-level', l)['IFR'])}"
                   for l in XS_LANGS)
       + "——因此破坏跟随基本单位，而非任何厂商的选择。")
    bi(doc,
       f"What those {XS_RES_BAD} atoms are matters, because two of the three "
       "causes are the corpus and one is our own predicate. "
       f"{XS_RES['km']['illegal_atoms']} Khmer atom carries a doubled coeng "
       f"({'/'.join(XS_RES['km']['codes'])}), a corruption the misplaced-coeng "
       f"repair of Section 5.6 does not cover; {XS_RES['th']['illegal_atoms']} Thai "
       "segments begin "
       "with a combining mark because the sentence splitter cut mid-cluster, "
       "which no tokenizer can mend; and the "
       f"{XS_RES['hi']['illegal_atoms']} Devanagari atoms are word-final "
       "viramas of the form पश्चात्, legal orthography there, counted as "
       "dangling linkers only because the predicate is uniform across scripts. "
       "An Indic half letter does render. Recording them keeps the reference "
       "row auditable rather than merely small.",
       f"这 {XS_RES_BAD} 个原子究竟是什么很重要，因为三种成因中有两种属于语料，一种属于"
       f"我们的谓词。{XS_RES['km']['illegal_atoms']} 个高棉语原子带有重复的 coeng"
       f"（{'/'.join(XS_RES['km']['codes'])}），这是第 5.6 节的错置 coeng 修复未覆盖的损坏；"
       f"{XS_RES['th']['illegal_atoms']} 个泰语片段以组合符号开头，因为分句器在字符簇"
       "中间切断，这是任何分词器都无法修补的；而 "
       f"{XS_RES['hi']['illegal_atoms']} 个天城文原子是 पश्चात् 形式的词末 virama，"
       "在该文字中属合法正字法，只因谓词在各文字间保持统一才被计为悬空连接符——天城文的"
       "半字母确实可以渲染。把它们记录下来，使参照行是可审计的，而不仅仅是数字很小。")
    bi(doc,
       "Two cells fail earlier than fragmentation. mBERT's 119,547-entry "
       "vocabulary contains zero "
       "Khmer and zero Lao entries, so every character of those scripts maps "
       "to [UNK]; XLM-R's contains three Tibetan entries, so "
       f"{pc(xsc('xlmr-base', 'bo')['unk_script_char_share'], 0)} of Tibetan "
       "characters become <unk>. An IFR of zero on text rendered entirely as "
       "<unk> would be vacuous, which is why unrepresentable spans are "
       "excluded from the rate and reported beside it. The same discipline "
       "applies to the standard itself: "
       f"{pc(XS['uax29_caveat']['my']['illegal_atom_rate'])} of raw UAX #29 "
       "Myanmar clusters begin with a mark because Unicode assigns "
       "grapheme-break class Other to U+102B/U+102C/U+1038, so part of what a "
       "naive pipeline would blame on its tokenizer in Myanmar is Unicode's. "
       "The repaired atom absorbs it, and the atom row is zero nonetheless.",
       "有两个单元在碎片化之前就已失败。mBERT 的 119,547 条目词表不含任何"
       "高棉语与老挝语条目，故这些文字的每个字符都映射为 [UNK]；XLM-R 词表仅含 3 个藏语"
       f"条目，故 {pc(xsc('xlmr-base', 'bo')['unk_script_char_share'], 0)} 的藏语字符成为 "
       "<unk>。在完全渲染为 <unk> 的文本上，IFR 为零是空洞的，因此不可表示的 span 被排除"
       "在比率之外并另行报告。同样的纪律也施于标准本身：由于 Unicode 将 U+102B/U+102C/"
       f"U+1038 的图簇断类赋为 Other，原始 UAX #29 缅甸语簇中有 "
       f"{pc(XS['uax29_caveat']['my']['illegal_atom_rate'])} 以符号开头，因而朴素流程在缅甸语"
       "上归咎于分词器的部分破坏实为 Unicode 所致。修复后的原子吸收了它，而原子行依然为零。")
    _gk = XS["genre_stability"]["km"]["tokenizers"]["xlmr-base"]
    _gb = XS["genre_stability"]["bo"]["tokenizers"]["xlmr-base"]
    _gck = XS["genre_stability"]["km"]["tokenizers"]["char-level"]
    _gcb = XS["genre_stability"]["bo"]["tokenizers"]["char-level"]
    #: the genre claim is comparative, so both sides of the comparison are
    #: computed from the released JSON rather than asserted as "small"
    _gr_dev = max(abs(v["ratio_secondary_over_primary"] - 1)
                  for v in (_gk, _gb, _gck, _gcb))
    _gk_fac = _gck["wikipedia"]["IFR"] / _gk["wikipedia"]["IFR"]
    bi(doc,
       "A genre guard closes the last confound: Khmer enters the main tables "
       "from Wikipedia and this one from Tatoeba, and Tibetan is the one "
       "language whose source differs from the rest. Re-scoring both "
       "languages on both genres with the same tokenizers, the secondary-over-"
       f"primary IFR ratio is {f2(_gk['ratio_secondary_over_primary'])} for "
       f"XLM-R on Khmer and {f2(_gb['ratio_secondary_over_primary'])} on "
       f"Tibetan (character BPE: {f2(XS['genre_stability']['km']['tokenizers']['char-level']['ratio_secondary_over_primary'])} "
       f"and {f2(XS['genre_stability']['bo']['tokenizers']['char-level']['ratio_secondary_over_primary'])}). "
       "Genre moves the rate by at most "
       f"{pc(_gr_dev, 0)} of its primary value, against a factor of "
       f"{f2(_gk_fac)} between the character recipe and XLM-R on the same "
       "Khmer text, so the cross-script ordering is a property of the "
       "scripts.",
       "文体守卫消除了最后一个混杂：高棉语在主表中来自 Wikipedia，在本表中来自 Tatoeba；"
       "藏语则是唯一来源与其他语言不同的语言。用同一组分词器在两种文体上重新计分这两种"
       f"语言，次源对主源的 IFR 比值为：XLM-R 于高棉语 {f2(_gk['ratio_secondary_over_primary'])}、"
       f"于藏语 {f2(_gb['ratio_secondary_over_primary'])}（字符 BPE："
       f"{f2(XS['genre_stability']['km']['tokenizers']['char-level']['ratio_secondary_over_primary'])} 与 "
       f"{f2(XS['genre_stability']['bo']['tokenizers']['char-level']['ratio_secondary_over_primary'])}）。"
       "文体对比率的扰动至多为其主源值的 "
       f"{pc(_gr_dev, 0)}，而在同一高棉语文本上字符配方与 XLM-R 相差 {f2(_gk_fac)} 倍，"
       "故跨文字的排序属于文字本身的性质。")

    # ---------------- 5.8 RQ7 ----------------
    h2(doc, "5.8 RQ7: Legality reaches the model, not just the tokenization",
       "5.8 RQ7——合法性触及模型，而不止于切分")
    _eb = all(dsc(c)["output"]["chrF"].get("ci") for c in DS_ORDER)
    _eb_en = (" Error bars in (a) are 95 % percentile bootstrap intervals over "
              "the resampled test pairs." if _eb else "")
    _eb_zh = ("(a) 中的误差棒为重采样测试句对上的 95% 百分位 bootstrap 置信区间。"
              if _eb else "")
    figure(doc, "fig9_downstream.png",
           "Figure 9. The en→km probe. (a) test chrF of the identically "
           "trained transformer under each target tokenizer; (b) illegal "
           "fragment rate of the pieces the model is *taught* to emit; (c) "
           "illegal fragment rate of the pieces it actually emits under "
           "greedy decoding. Panels (b) and (c) are log-scaled; a rate of "
           "exactly zero is drawn at the floor and labelled with its true "
           "value." + _eb_en,
           "图 9. en→km 探针。(a) 同一训练配置下各目标分词器的测试 chrF；(b) 模型*被教*"
           "输出的片段中的非法碎片率；(c) 贪心解码下模型实际输出的片段中的非法碎片率。"
           "(b)、(c) 为对数坐标；严格为零的比率画在下限处并标注真实值。" + _eb_zh)
    rows = []
    for c in DS_ORDER:
        r = dsc(c)
        o = r["output"]
        rows.append([DS_LABEL[c],
                     f"{r['params_total'] / 1e6:.1f}",
                     ci_cell(r["target_piece_IFR"]["IFR"],
                             r["target_piece_IFR"].get("ci"), 2),
                     ci_cell(o["emitted_piece_IFR"],
                             o.get("emitted_piece_IFR_ci"), 3),
                     ci_cell(o["chrF"]["score"], o["chrF"].get("ci"), 2,
                             pct=False),
                     ci_cell(o["atom_bleu"]["bleu"],
                             o["atom_bleu"].get("ci"), 2, pct=False),
                     f1(o["tokens_per_output"])])
    _nb = dsc(DS_ORDER[0])["output"]["chrF"].get("ci", {}).get("resamples")
    _bt = (" Brackets are 95 % percentile bootstrap intervals over the "
           f"{_nb:,} resampled test pairs." if _nb else "")
    _bt_zh = (f" 方括号内为对 {_nb:,} 个重采样测试句对的 95% 百分位 bootstrap 置信区间。"
              if _nb else "")
    caption(doc, "Table 7. The translation ladder. target IFR = illegal share "
                 "of the Khmer pieces in the training targets; emitted IFR = "
                 "illegal share of the Khmer pieces in the generated output; "
                 "chrF uses n = 1…6, β = 2 and atom-BLEU scores atom "
                 "sequences, both computed on the held-out pairs. All five "
                 "rows share one architecture, one seed and one source "
                 "tokenizer." + _bt,
            "表 7. 翻译阶梯。target IFR = 训练目标中高棉语片段的非法占比；emitted IFR = "
            "生成输出中高棉语片段的非法占比；chrF 取 n = 1…6、β = 2，atom-BLEU 在原子序列"
            "上计分，二者均在留出句对上计算。五行共享同一架构、同一随机种子与同一源分词器。"
            + _bt_zh)
    data_table(doc, ["target tokenizer", "params M", "target IFR",
                     "emitted IFR", "chrF", "atom-BLEU", "tok/out"], rows,
               widths=[3.5, 1.4, 2.1, 2.4, 2.0, 2.0, 1.4])
    _cw, _ca = dsc("ws-char-32k"), dsc("atom-g-32k")
    _x, _xa = dsc("xlmr"), dsc("xlmr-acd")
    _dtok = 100 * (_xa["output"]["tokens_per_output"]
                   / _x["output"]["tokens_per_output"] - 1)
    _dill = 100 * (_x["target_piece_IFR"]["IFR"]
                   - _xa["target_piece_IFR"]["IFR"])
    bi(doc,
       "Legality reaches the teaching signal, and by a wide margin (Table 7, "
       "Figure 9). "
       f"{pc(_cw['target_piece_IFR']['IFR'])} of the Khmer pieces the "
       "character recipe asks the model to emit are illegal fragments; for "
       f"CA-BPE the figure is {pc(_ca['target_piece_IFR']['IFR'], 2)}. Under "
       f"the frozen XLM-R vocabulary it is "
       f"{pc(_x['target_piece_IFR']['IFR'])} vanilla and "
       f"{pc(_xa['target_piece_IFR']['IFR'])} with ACD. The search moves the "
       "number little: ACD re-segments every sentence and still cannot remove "
       "illegal targets, because the targets are drawn from an inventory that "
       "contains illegal pieces. Only changing the "
       "inventory removes them. Nor is the attempt free: the atom-aligned "
       f"targets ACD produces need "
       f"{f2(_xa['output']['tokens_per_output'])} tokens per output against "
       f"{f2(_x['output']['tokens_per_output'])} for the vanilla "
       f"segmentation, {_dtok:.0f} % more of the context budget, and they buy "
       f"{_dill:.1f} points of target illegality.",
       "合法性触及教学信号，且幅度很大（表 7、图 9）。字符配方要求模型输出的高棉语"
       "片段中，有 "
       f"{pc(_cw['target_piece_IFR']['IFR'])} 是非法碎片；CA-BPE 则为 "
       f"{pc(_ca['target_piece_IFR']['IFR'], 2)}。在冻结的 XLM-R 词表下，vanilla 为 "
       f"{pc(_x['target_piece_IFR']['IFR'])}，ACD 为 "
       f"{pc(_xa['target_piece_IFR']['IFR'])}，而要点在于搜索对该数字的改变之小："
       "ACD 对每一句重新切分，却依然无法消除非法目标，因为目标取自一个包含非法片段的库存。"
       "唯有更换库存才能消除它们。这一尝试也并非没有代价：ACD 产生的原子对齐目标每句"
       f"输出需要 {f2(_xa['output']['tokens_per_output'])} 个 token，而 vanilla 切分为 "
       f"{f2(_x['output']['tokens_per_output'])} 个，即多占用 {_dtok:.0f}% 的上下文预算，"
       f"换来的只是 {_dill:.1f} 个百分点的目标非法率下降。")
    _carry = (_x["output"]["emitted_piece_IFR"]
              / max(_x["target_piece_IFR"]["IFR"], 1e-12))
    _xm = dsc("xlmr-acd-mask")
    _cw_ci = ci_str(_cw["output"]["chrF"].get("ci"))
    _ca_ci = ci_str(_ca["output"]["chrF"].get("ci"))
    #: the seed repeat bounds the variance the held-out brackets cannot see;
    #: absent until scripts/12_seed_variance.py has been run.  The stored
    #: intervals are fractions and the standard deviations are points, so the
    #: half-width is scaled before the two are compared.
    _sv_ci = _cw["output"]["chrF"].get("ci")
    _sv_hw = 100.0 * (_sv_ci["hi"] - _sv_ci["lo"]) / 2 if _sv_ci else None
    _sv_seeds = ", ".join(str(s) for s in SV_SEEDS)
    _sv_en = (f" A {len(SV_SEEDS)}-seed repeat of the whole ladder (seeds "
              f"{_sv_seeds}) bounds the part of the variance the brackets "
              f"cannot see: the largest seed-to-seed SD of chrF is "
              f"{SV_SD_MAX:.2f} points ({SV_SD_ARG}), of the same order as the "
              f"±{_sv_hw:.2f}-point test-set interval quoted above, while the "
              f"teaching-signal ratios are properties of the targets and carry "
              f"no training variance at all."
              if SV_SD_MAX is not None and _sv_hw else "")
    _sv_zh = (f"对整条阶梯的 {len(SV_SEEDS)} 次种子重复（种子 {_sv_seeds}）限定了"
              f"方括号所看不见的那部分方差：chrF 的最大种子间标准差为 "
              f"{SV_SD_MAX:.2f} 点（{SV_SD_ARG}），与上面 ±{_sv_hw:.2f} 点的测试集"
              f"区间同量级；而教学信号之比是目标本身的性质，完全不含训练方差。"
              if SV_SD_MAX is not None and _sv_hw else "")
    #: the same standard deviations read as an addition to the brackets the paper
    #: quotes, for the Limitations paragraph; ``(hw, hw+seed in quadrature, name)``
    _lim7 = None
    for _n, _c in DSC.items():
        _ci, _sd = _c["output"]["chrF"].get("ci"), SV_CHRF_SD.get(_n)
        if not _ci or _sd is None:
            continue
        _hw = 100.0 * (_ci["hi"] - _ci["lo"]) / 2
        _tot = (_hw ** 2 + _sd ** 2) ** 0.5
        if _lim7 is None or _tot - _hw > _lim7[1] - _lim7[0]:
            _lim7 = (_hw, _tot, _n)
    _lim7_en = (f" The seed repeat sizes that omission: adding the seed-to-seed "
                f"SD of chrF in quadrature to the test-set bracket of the same "
                f"statistic widens it from ±{_lim7[0]:.2f} to ±{_lim7[1]:.2f} "
                f"points at most ({_lim7[2]}), and the teaching-signal ratios "
                f"that carry the argument are deterministic given a tokenizer, "
                f"so no seed touches them."
                if _lim7 else "")
    _lim7_zh = (f"种子重复给出了这一遗漏的量级：把 chrF 的种子间标准差按平方和开方"
                f"并入同一统计量的测试集方括号，至多把它从 ±{_lim7[0]:.2f} 点加宽到 "
                f"±{_lim7[1]:.2f} 点（{_lim7[2]}）；而支撑论证的教学信号之比在给定"
                f"分词器时是确定的，任何种子都不影响它。"
                if _lim7 else "")
    #: the mask's two costs behave differently under repetition -- the chrF cost
    #: replicates across seeds, the output-lengthening does not -- so only the
    #: first may be stated as a property of masking rather than of this run
    _sv_a = SV.get("conditions", {}).get("xlmr-acd", {})
    _sv_m = SV.get("conditions", {}).get("xlmr-acd-mask", {})
    _sv_dch = _sv_dtk = None
    if all("chrF" in c and "tokens_per_output" in c for c in (_sv_a, _sv_m)):
        _sv_dch = [a - b for a, b in zip(_sv_a["chrF"]["values"],
                                         _sv_m["chrF"]["values"])]
        _sv_dtk = [b - a for a, b in zip(_sv_a["tokens_per_output"]["values"],
                                         _sv_m["tokens_per_output"]["values"])]
    _sv_tkm = sum(_sv_dtk) / len(_sv_dtk) if _sv_dtk else 0.0
    _mk_en = (f" That chrF cost replicates: across the {len(SV_SEEDS)} seeds it "
              f"is {min(_sv_dch):.2f} to {max(_sv_dch):.2f} points. The "
              f"accompanying lengthening does not replicate: it runs "
              f"{min(_sv_dtk):.2f} "
              f"to {max(_sv_dtk):.2f} tokens, mean {_sv_tkm:.2f}. The two "
              f"lengths above therefore belong to this run and not to masking "
              f"as such."
              if _sv_dch else "")
    _mk_zh = (f"该 chrF 代价可以复现：在 {len(SV_SEEDS)} 个种子之间为 "
              f"{min(_sv_dch):.2f} 至 {max(_sv_dch):.2f} 点。随之而来的长度增加则"
              f"不能——各种子之间为 {min(_sv_dtk):.2f} 至 {max(_sv_dtk):.2f} 个 "
              f"token，均值 {_sv_tkm:.2f}——因此上面引用的两个长度属于本次运行，"
              f"而不属于掩码本身。"
              if _sv_dch else "")
    #: whether chrF can even separate the two Khmer recipes decides how strong
    #: the "measure it directly" claim may be, so the sentence is chosen from
    #: the intervals rather than asserting a result
    _ovl7 = overlaps(_cw["output"]["chrF"].get("ci"),
                     _ca["output"]["chrF"].get("ci"))
    _so_en = ("The two intervals overlap, so on this test set chrF cannot even "
              "separate the character recipe from CA-BPE, still less detect the "
              "defect; the defect has to be measured directly."
              if _ovl7 else
              "chrF does separate the two, but it moves "
              f"{DS_CHRF_SPREAD:.2f} points where the teaching signal moves by "
              f"a factor of {DS_IFR_RATIO:.0f}: it is not a legality detector, "
              "so the defect has to be measured directly.")
    _so_zh = ("两个区间相互重叠，故在本测试集上 chrF 甚至无法把字符配方与 CA-BPE 区分"
              "开来，更谈不上检出该缺陷；缺陷必须被直接度量。"
              if _ovl7 else
              f"chrF 确能区分二者，但它在教学信号相差 {DS_IFR_RATIO:.0f} 倍之处只移动 "
              f"{DS_CHRF_SPREAD:.2f} 点：它不是合法性探测器，故缺陷必须被直接度量。")
    bi(doc,
       "It also reaches the output. Greedy decoding under the frozen XLM-R "
       f"vocabulary emits illegal pieces at "
       f"{pc(_x['output']['emitted_piece_IFR'], 3)}: the model reproduces "
       f"{pc(_carry, 0)} of the illegality it was taught "
       f"({pc(_x['target_piece_IFR']['IFR'])} in the targets), against "
       f"{pc(_cw['output']['emitted_piece_IFR'], 3)} for the character recipe "
       f"and {pc(_ca['output']['emitted_piece_IFR'], 3)} for CA-BPE. Training "
       "does not absorb the defect; it passes it on. Quality does not rank "
       f"the conditions the way legality does: test chrF spans "
       f"{DS_CHRF_SPREAD:.2f} points across all five "
       f"({f2(DS_CHRF['ws-char-32k'])}{_cw_ci and ' ' + _cw_ci} "
       f"for the character recipe against "
       f"{f2(DS_CHRF['atom-g-32k'])}{_ca_ci and ' ' + _ca_ci} for CA-BPE) "
       f"while the teaching signal differs by a factor of {DS_IFR_RATIO:.0f}. "
       + _so_en + " The masked condition completes the argument: "
       "forbidding illegal pieces at generation time does drive the emitted "
       f"rate to {pc(_xm['output']['emitted_piece_IFR'], 3)}. The price is "
       "measurable. Against identical targets, chrF falls from "
       f"{f2(100 * _xa['output']['chrF']['score'])} to "
       f"{f2(100 * _xm['output']['chrF']['score'])} and outputs lengthen from "
       f"{f2(_xa['output']['tokens_per_output'])} to "
       f"{f2(_xm['output']['tokens_per_output'])} tokens, because the mask "
       "deletes probability mass the model was trained to use." + _mk_en +
       " This is a patch on the symptom, which is why the unmasked "
       "ACD row is reported beside it." + _sv_en,
       "它也触及输出。在冻结的 XLM-R 词表下，贪心解码输出非法片段的比率为 "
       f"{pc(_x['output']['emitted_piece_IFR'], 3)}：模型复现了它所被教的非法性的 "
       f"{pc(_carry, 0)}（目标中为 {pc(_x['target_piece_IFR']['IFR'])}），"
       f"而字符配方为 {pc(_cw['output']['emitted_piece_IFR'], 3)}，CA-BPE 为 "
       f"{pc(_ca['output']['emitted_piece_IFR'], 3)}。训练并未吸收该缺陷，而是把它"
       f"传递下去。质量对五种条件的排序并不与合法性一致：测试 chrF 的全距为 "
       f"{DS_CHRF_SPREAD:.2f} 点（字符配方 {f2(DS_CHRF['ws-char-32k'])}"
       f"{_cw_ci and ' ' + _cw_ci} 对 CA-BPE "
       f"{f2(DS_CHRF['atom-g-32k'])}{_ca_ci and ' ' + _ca_ci}），"
       f"而教学信号相差 {DS_IFR_RATIO:.0f} 倍。"
       + _so_zh +
       "掩码条件补全了论证：在生成时禁止非法片段确实能把输出比率压至 "
       f"{pc(_xm['output']['emitted_piece_IFR'], 3)}，而其代价清晰可读——在训练目标"
       f"完全相同的情况下，chrF 由 {f2(100 * _xa['output']['chrF']['score'])} 降至 "
       f"{f2(100 * _xm['output']['chrF']['score'])}，输出长度由 "
       f"{f2(_xa['output']['tokens_per_output'])} 个 token 增至 "
       f"{f2(_xm['output']['tokens_per_output'])} 个，因为掩码删除了模型曾被训练去"
       "使用的概率质量。" + _mk_zh + "这是对症状的补丁；正因如此，"
       "未加掩码的 ACD 行被并列报告。" + _sv_zh)

    # ---------------- 6 discussion ----------------
    h1(doc, "6. Discussion", "6. 讨论")
    bi(doc,
       "The same script-parameterised audit (spans, tiling check, legality "
       "predicates, three metrics) applies to five further abugidas. Every "
       "deployed vocabulary that can express a script fragments it: "
       f"{XS_DEP_POS} of {XS_DEP_CELLS} measurable deployed cells are "
       f"nonzero, with a maximum of {pc(XS_DEP_MAX['IFR'])}. The character "
       f"recipe trained as a control is the worst row of every panel "
       f"({XS_POS} of {XS_CELLS} measurable cells nonzero overall, median "
       f"{pc(XS_MED)}), while the atom reference stays within "
       f"{XS_RES_BAD} source-text atoms in {XS_RES_ATOMS:,}. "
       "The scripts differ in whether they have a forward-linking sign at all "
       "(Khmer, Myanmar, Devanagari do; Thai, Lao, Tibetan do not), in space "
       "usage, and in cluster depth, yet the character-trained inventory "
       "fails in all of them and the atom unit fails in none. Sinhala and the "
       "remaining Indic scripts share both structural features and are "
       "covered by the same released predicates; we expect the same result "
       "there, and the released audit can test it with one further command.",
       "同一套按文字参数化的审计（span、铺满检查、"
       f"合法性谓词、三个指标）适用于另外五种元音附标文字。凡能表达某文字的已部署词表都会"
       f"切碎它：{XS_DEP_CELLS} 个可测量的已部署单元中 {XS_DEP_POS} 个非零，最大 "
       f"{pc(XS_DEP_MAX['IFR'])}；作为对照而训练的字符配方在每个面板中都是最差的一行"
       f"（全部 {XS_CELLS} 个可测量单元中 {XS_POS} 个非零，中位数 {pc(XS_MED)}），而原子"
       f"参照在 {XS_RES_ATOMS:,} 个原子中仅偏离 {XS_RES_BAD} 个源文本原子。"
       "这些文字在是否具有前向连接"
       "符号（高棉语、缅甸语、天城文有；泰语、老挝语、藏语无）、空格使用与字符簇深度上"
       "各不相同，然而字符上训练的库在全部文字上失败，原子单位在全部文字上不失败。僧伽罗"
       "文及其余印度系文字同样具备这两项结构特征，并为同一套公开谓词所覆盖；我们预期那里"
       "结果相同，而公开的审计只需再执行一条命令即可检验。")
    bi(doc,
       "The downstream probe adds the practical corollary. A tokenizer's "
       "illegality is usually discussed as an aesthetic or rendering concern; "
       "here it is a property of the training signal. A model taught on the "
       f"character recipe spends {pc(_cw['target_piece_IFR']['IFR'])} of its "
       "Khmer teaching targets on pieces that cannot be rendered alone, and "
       "the same architecture taught on atoms spends "
       f"{pc(_ca['target_piece_IFR']['IFR'], 2)}. Under the frozen XLM-R "
       "vocabulary the corruption is not absorbed by training but passed "
       f"through it: {pc(_x['target_piece_IFR']['IFR'])} of the teaching "
       f"targets are illegal and {pc(_x['output']['emitted_piece_IFR'], 3)} of "
       "the generated pieces are. That chrF barely moves is not evidence "
       "that the damage is harmless. At probe scale a model can learn to "
       "reassemble fragments. It means the cost is paid elsewhere, in "
       "vocabulary entries, context budget and every downstream artefact "
       "that inherits the segmentation.",
       "下游探针补充了实践层面的推论。分词器的非法性通常被当作美学或渲染问题讨论；而在"
       f"这里它是训练信号的属性。在字符配方下被训练的模型，其高棉语教学目标中有 "
       f"{pc(_cw['target_piece_IFR']['IFR'])} 花在无法独立渲染的片段上，而同一架构在"
       f"原子下被训练则为 {pc(_ca['target_piece_IFR']['IFR'], 2)}。在冻结的 XLM-R 词表"
       f"下，损坏并未被训练吸收，而是被训练传递：教学目标中 "
       f"{pc(_x['target_piece_IFR']['IFR'])} 非法，生成片段中 "
       f"{pc(_x['output']['emitted_piece_IFR'], 3)} 非法。chrF 几乎不变，并不证明该"
       "破坏无害——在探针规模上，模型可以学会重新拼装碎片——而是证明代价在别处支付：在"
       "词表条目、上下文预算，以及每一个继承该切分的下游产物之中。")
    bi(doc,
       "Limitations. First, CA-BPE is monolingual; integrating atoms into a "
       "multilingual vocabulary requires re-balancing entry allocation "
       "across scripts, which is future work. Second, both probes are small "
       "by necessity: a marginally better bits-per-character, or an unchanged "
       "chrF, at probe scale does not guarantee the same at pre-training "
       "scale, although nothing in the mechanism suggests a divergence; "
       "re-running the probe on a standardised low-resource benchmark such "
       "as FLORES-101 [29] is the obvious next step. "
       "Third, the repair is "
       "conservative by design: misplacements whose base is itself "
       "subscripted are left for downstream handling rather than guessed. "
       "Fourth, the cross-script corpora are not genre-uniform: Tibetan "
       "comes from Wikipedia while the other five come from Tatoeba. This "
       "is why the genre-stability guard exists; its ratios bound the "
       "confound but do not eliminate it. Fifth, mBERT's zero Khmer and zero "
       "Lao coverage means those two cells measure allocation, not "
       "segmentation, and should not be read as tokenizer-quality results. "
       "Sixth, the legality predicate is uniform across scripts: it counts a "
       "Devanagari word-final virama as a dangling linker even though an Indic "
       "half letter renders, so the Devanagari rates bound unrenderable "
       "fragmentation from above. The orphan-only variant released with every "
       "cell (IFR_orphan) is the strict reading, and the ordering of the table "
       "is the same under both. Seventh, every interval in this paper "
       "resamples the held-out set only: each condition is trained once, so "
       "seed-to-seed training variance is not inside the brackets. The "
       "comparisons therefore rest on the conditions sharing one seed, one "
       "architecture and one draw of the resampled sentences, and on the "
       "teaching-signal ratios, which are deterministic given a tokenizer."
       + _lim7_en,
       "局限性。其一，CA-BPE 是单语的；将原子整合进多语词表需要跨文字重新平衡条目"
       "分配，这属于未来工作。其二，两个探针受条件所限规模较小：探针规模上略优的每字符"
       "比特、或不变的 chrF，并不保证预训练规模上同样如此，尽管机制上不存在导致分歧的"
       "因素；在诸如 FLORES-101 [29] 这样的标准化低资源基准上重跑该探针，是显而易见的"
       "下一步。其三，修复按设计是保守的：基字自身被下标化的错置留给下游处理，而不作"
       "猜测。"
       "其四，跨文字语料在文体上并不统一——藏语来自 Wikipedia，其余五种来自 Tatoeba——"
       "这正是文体稳定性守卫存在的原因；其比值限定了该混杂，但并未消除它。其五，mBERT "
       "对高棉语与老挝语的零覆盖意味着那两个单元度量的是额度分配而非切分，不应被读作"
       "分词器质量的结果。其六，合法性谓词在各文字间保持统一：它把天城文的词末 virama "
       "计为悬空连接符，尽管天城文的半字母可以渲染，因此天城文的比率是不可渲染碎片化的"
       "上界。与每个单元一同发布的仅孤立符号变体（IFR_orphan）是严格读法，而表格的排序"
       "在两者之下相同。其七，本文的每一个区间都只对留出集重采样：每个条件仅训练一次，"
       "故种子间的训练方差不在方括号之内。因此条件间的比较依赖于各条件共享同一种子、"
       "同一架构与同一次重采样句子的抽取，以及教学信号之比——后者在给定分词器时是"
       "确定的。" + _lim7_zh)

    # ---------------- 7 conclusions ----------------
    h1(doc, "7. Conclusions", "7. 结论")
    bi(doc,
       "Subword tokenizers cut Khmer character clusters because they are "
       "trained on characters; we measured the damage "
       f"({pc(XLMR['IFR'])} illegal tokens under XLM-R), localised its cause "
       "to the vocabulary inventory rather than the segmentation search, and "
       "removed it by changing the base unit of BPE to the orthographic "
       "atom. CA-BPE yields an illegal fragment rate of exactly zero on the "
       "held-out text at every matched vocabulary size, with no compression "
       "penalty above 16k and marginally better bits per character. Two "
       "extensions bound the scope of that result. The same audit on Thai, "
       "Lao, Myanmar, Devanagari and Tibetan finds every expressible "
       f"deployed vocabulary fragmenting its script ({XS_DEP_POS}/"
       f"{XS_DEP_CELLS} deployed cells "
       f"nonzero, maximum {pc(XS_DEP_MAX['IFR'])}), while the atom reference "
       f"stays at {XS_RES_BAD} illegal atoms in {XS_RES_ATOMS:,} across the "
       "six. Each of those atoms is a fragment the source text itself "
       "contains, so the finding is a property of abugidas rather than of "
       "Khmer. A from-scratch en→km transformer shows the corruption entering "
       "the training signal "
       f"({pc(_cw['target_piece_IFR']['IFR'])} of the character recipe's "
       f"targets illegal, {pc(_ca['target_piece_IFR']['IFR'], 2)} for CA-BPE) "
       f"while chrF moves only {f2(DS_CHRF_SPREAD)} points across all five "
       "conditions. The field's standard quality metric cannot see the "
       "defect, so legality has to be audited directly. Together "
       "with the misplaced-coeng repair and the token-tax accounting, this "
       "gives practitioners a measured account of what "
       "tokenization does to an abugida, and a one-line change that fixes "
       "it.",
       "子词分词器切断高棉语字符簇，是因为它们在字符上训练；我们度量了这一破坏"
       f"（XLM-R 下 {pc(XLMR['IFR'])} 的非法 token），将其成因定位到词表库存而非切分"
       "搜索，并通过把 BPE 的基本单位改为正字法原子予以消除。CA-BPE 在每一个匹配的"
       "词表规模下、在留出文本上使非法碎片率严格为零；16k 以上不再有压缩代价，且每"
       "字符比特略优。两处延伸界定了该结论的适用范围。同一审计在泰语、老挝语、缅甸语、"
       f"天城文与藏语上发现：凡可表达的已部署词表都会切碎其文字（{XS_DEP_POS}/"
       f"{XS_DEP_CELLS} 个已部署单元非零，最大 {pc(XS_DEP_MAX['IFR'])}），而原子参照在"
       f"全部六种文字上于 {XS_RES_ATOMS:,} 个原子中仅有 {XS_RES_BAD} 个非法原子。这"
       "些原子每一个都是源文本自身所含的碎片，故该发现属于元音附标文字整体，而非高棉语"
       "特有。从零训练的 en→km 变换器则显示损坏进入训练信号（字符"
       f"配方的目标中 {pc(_cw['target_piece_IFR']['IFR'])} 非法，CA-BPE 为 "
       f"{pc(_ca['target_piece_IFR']['IFR'], 2)}），而五种条件的 chrF 总共仅相差 "
       f"{f2(DS_CHRF_SPREAD)} 点。本领域的标准质量指标看不见该缺陷，因此合法性"
       "必须被直接审计。连同错置 coeng 修复与 "
       "token 税负核算，本文为实践者提供了关于分词对元音附标文字所做之事的、有实测"
       "依据的说明，以及一处即可修复的改动。")

    # ---------------- back matter ----------------
    # Applied Sciences requires these headings whether or not they apply, and
    # they precede the reference list. A missing Data Availability Statement
    # is a desk-review finding, so the repository contents are enumerated here
    # rather than left to the cover letter.
    h1(doc, "Author Contributions", "作者贡献")
    bi(doc,
       "Conceptualization, Z.Z. and L.C.; methodology, Z.Z. and L.C.; software, "
       "Z.Z. and L.C.; validation, Z.Z. and L.C.; formal analysis, Z.Z. and "
       "L.C.; investigation, Z.Z. and L.C.; data curation, Z.Z. and L.C.; "
       "writing\u2014original draft preparation, Z.Z. and L.C.; "
       "writing\u2014review and editing, Z.Z. and L.C.; visualization, Z.Z. and "
       "L.C.; supervision, Z.Z. and L.C.; project administration, Z.Z. and "
       "L.C.; funding acquisition, Z.Z. and L.C. All authors have "
       "read and agreed to the published version of the manuscript.",
       "概念化，Z.Z. 与 L.C.；方法，Z.Z. 与 L.C.；软件，Z.Z. 与 L.C.；验证，"
       "Z.Z. 与 L.C.；形式分析，Z.Z. 与 L.C.；调查，Z.Z. 与 L.C.；数据整理，"
       "Z.Z. 与 L.C.；初稿撰写，Z.Z. 与 L.C.；审阅与修改，Z.Z. 与 L.C.；可视化，"
       "Z.Z. 与 L.C.；监督，Z.Z. 与 L.C.；项目管理，Z.Z. 与 L.C.；资金获取，"
       "Z.Z. 与 L.C.。全体作者均已阅读并同意稿件的发表版本。")

    h1(doc, "Funding", "资助")
    bi(doc,
       "This research received no external funding.",
       "本研究未获得外部资助。")

    h1(doc, "Institutional Review Board Statement", "伦理审查声明")
    bi(doc,
       "Not applicable. The study analyses publicly released text corpora and "
       "publicly released pretrained models; it involves no human "
       "participants, no animals and no personal data.",
       "不适用。本研究分析的是公开发布的文本语料与公开的预训练模型，不涉及人类被试、"
       "动物或个人数据。")

    h1(doc, "Informed Consent Statement", "知情同意声明")
    bi(doc, "Not applicable.", "不适用。")

    h1(doc, "Data Availability Statement", "数据可用性声明")
    bi(doc,
       "Everything needed to reproduce every number in this paper is released "
       "alongside it. The companion repository "
       f"({REPO_URL}) commits the Khmer "
       "corpus snapshot (data/articles.jsonl), the six cross-script corpora "
       "(data/multiscript/), every results/*.json artefact that the tables "
       "and the figures are read from" + SV_DAV_EN + " "
       "scripts/08_manuscript.py builds this document from those artefacts "
       "alone, so a number that is not in a committed JSON file cannot appear "
       "in the paper. The provenance and licence of each corpus are recorded "
       "in data/DATA_CARD.md. The pretrained reference models (XLM-R base and "
       "large, mBERT, mE5) are not redistributed; scripts/01_diagnose.py "
       "downloads them on first use. The OPUS NLLB en–km release, the Tatoeba "
       "exports and the Tibetan Wikipedia dump are fetched by "
       "scripts/09_prepare_multiscript.py and scripts/11_translation.py under "
       "their own licences, and the splits they produce are deterministic "
       "under a fixed seed.",
       "复现本文每一个数字所需的全部内容均随文发布。配套仓库"
       f"（{REPO_URL}）"
       "已提交高棉语语料快照（data/articles.jsonl）、六种跨文字语料"
       "（data/multiscript/）、表格与图形所读取的全部 results/*.json 产物"
       + SV_DAV_ZH + "，以及重新"
       "生成它们的代码。scripts/08_manuscript.py 仅由这些产物构建本文档，因此凡未出现"
       "在已提交 JSON 文件中的数字都无法进入论文。各语料的来源与许可记录于 "
       "data/DATA_CARD.md。预训练参照模型（XLM-R base 与 large、mBERT、mE5）不再分发，"
       "由 scripts/01_diagnose.py 在首次使用时下载。OPUS NLLB en–km 发布版、Tatoeba "
       "导出库与藏语 Wikipedia 转储由 scripts/09_prepare_multiscript.py 与 "
       "scripts/11_translation.py 按其各自许可获取，其所产生的数据划分在固定随机种子"
       "下是确定的。")

    h1(doc, "Acknowledgments", "致谢")
    bi(doc,
       "The authors thank the contributors of Tatoeba, of Wikimedia and of the "
       "OPUS collection for releasing the corpora this study audits, and the "
       "maintainers of the Hugging Face tokenizers and transformers libraries.",
       "作者感谢 Tatoeba、Wikimedia 与 OPUS 的贡献者发布本文所审计的语料，并感谢 "
       "Hugging Face tokenizers 与 transformers 库的维护者。")

    h1(doc, "Conflicts of Interest", "利益冲突")
    bi(doc, "The authors declare no conflict of interest.",
       "作者声明不存在利益冲突。")

    h1(doc, "Abbreviations", "缩略语")
    abbr = [
        ("ACD", "Atom-Constrained Decoding (this work)", "原子约束解码（本文）"),
        ("BLEU", "bilingual evaluation understudy", "双语评估替代指标"),
        ("BPE", "Byte-Pair Encoding", "字节对编码"),
        ("CA-BPE", "Cluster-Atom BPE (this work)", "字符簇原子 BPE（本文）"),
        ("CBA", "Cluster Boundary Alignment", "簇边界对齐率"),
        ("CC BY-SA", "Creative Commons Attribution–ShareAlike licence",
         "知识共享署名—相同方式共享许可"),
        ("chrF", "character n-gram F-score", "字符 n 元组 F 值"),
        ("CI", "confidence interval", "置信区间"),
        ("CRF", "Conditional Random Field", "条件随机场"),
        ("IFR", "Illegal Fragment Rate", "非法碎片率"),
        ("JSON", "JavaScript Object Notation", "JavaScript 对象表示法"),
        ("mBERT", "multilingual BERT", "多语 BERT"),
        ("mE5", "multilingual E5 text-embedding model", "多语 E5 文本嵌入模型"),
        ("NFC", "Unicode Normalization Form C", "Unicode 规范化形式 C"),
        ("NLLB", "No Language Left Behind (OPUS parallel-data release)",
         "No Language Left Behind（OPUS 平行语料发布）"),
        ("NLP", "Natural Language Processing", "自然语言处理"),
        ("RQ", "research question", "研究问题"),
        ("SAR", "Split Atom Rate", "原子切分率"),
        ("SD", "standard deviation", "标准差"),
        ("SP", "SentencePiece", "SentencePiece 分词框架"),
        ("UAX #29", "Unicode Standard Annex #29, Text Segmentation",
         "Unicode 标准附件 #29：文本切分"),
        ("URL", "Uniform Resource Locator", "统一资源定位符"),
        ("UTF-8", "Unicode Transformation Format, 8-bit",
         "Unicode 转换格式（8 位）"),
        ("XLM-R", "Cross-lingual Language Model, RoBERTa-based",
         "基于 RoBERTa 的跨语言模型"),
        ("<unk>, [UNK]",
         "the unknown-token symbol of a subword vocabulary: <unk> in "
         "SentencePiece vocabularies, [UNK] in WordPiece vocabularies",
         "子词词表的未知符：SentencePiece 词表作 <unk>，WordPiece 词表作 [UNK]"),
    ]
    data_table(doc,
               [bi_join("Abbreviation", "缩略语"), bi_join("Meaning", "含义")],
               [[a, bi_join(e, z)] for a, e, z in abbr],
               widths=[3.2, 12.8])

    # ---------------- references ----------------
    h1(doc, "References", "参考文献")
    refs = [
        "Mielke, S.J.; Alyafeai, Z.; Salesky, E.; Raffel, C.; Dey, M.; Rheault, M.; et al. Between Words and Characters: A Brief History of Open-Vocabulary Modeling and Tokenization in NLP. arXiv preprint arXiv:2112.10508, 2021.",
        "Zouhar, V.; Muñoz, C.M.; Gale, T.; Mielke, S.J.; Pimentel, T.; Vieira, R.; et al. Tokenization and the Noiseless Channel. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics, Toronto, Canada, 2023; pp. 5434–5457.",
        "Huffman, F.E. Modern Spoken Cambodian; Yale University Press: New Haven, CT, USA, 1970.",
        "Wikipedia contributors. Khmer alphabet. In Wikipedia, The Free Encyclopedia. Available online: https://en.wikipedia.org/wiki/Khmer_alphabet (accessed on 28 October 2026).",
        "Gage, P. A New Algorithm for Data Compression. C Users J. 1994, 12, 23–38.",
        "Sennrich, R.; Haddow, B.; Birch, A. Neural Machine Translation of Rare Words with Subword Units. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics, Berlin, Germany, 2016; pp. 1715–1725.",
        "Kudo, T.; Richardson, J. SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, Brussels, Belgium, 2018; pp. 66–71.",
        "Kudo, T. Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics, Melbourne, Australia, 2018; pp. 36–45.",
        "Conneau, A.; Khandelwal, K.; Goyal, N.; Chaudhary, V.; Wenzek, G.; Guzmán, F.; Grave, E.; Ott, M.; Zettlemoyer, L.; Stoyanov, V. Unsupervised Cross-lingual Representation Learning at Scale. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, Online, 2020; pp. 8440–8451.",
        "Davis, M.; Whistler, K. Unicode Standard Annex #29: Unicode Text Segmentation. Unicode Consortium, 2024. Available online: https://www.unicode.org/reports/tr29/ (accessed on 28 October 2026).",
        "Rust, P.; Pfeiffer, J.; Vulić, I.; Ruder, S.; Gurevych, I. How Good Is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models. In Proceedings of ACL-IJCNLP 2021, Online; pp. 3118–3135.",
        "Petrov, A.; La Malfa, E.; Torr, P.; Bibi, A. Language Model Tokenizers Introduce Unfairness Between Languages. In Proceedings of NeurIPS 2023, New Orleans, LA, USA.",
        "The Unicode Consortium. The Unicode Standard, Version 16.0.0. 2024. Available online: https://www.unicode.org/versions/Unicode16.0.0/ (accessed on 28 October 2026).",
        "Chea, V.; Thu, Y.K. Khmer Word Segmentation Using Conditional Random Fields. In Proceedings of the Workshop on Khmer Language Processing (KhNLP), Kyoto, Japan, 2015.",
        "Jiang, S.; Fu, S.; Lin, N.; Fu, Y. Pretrained Models and Evaluation Data for the Khmer Language. Tsinghua Sci. Technol. 2022, 27, 709–718.",
        "Creutz, M.; Lagus, K. Unsupervised Discovery of Morphemes. In Proceedings of the ACL-02 Workshop on Morphological and Phonological Learning, Philadelphia, PA, USA, 2002; pp. 21–30.",
        "Ahia, O.; Svirschevski, R.; May, V.; Hovy, M.; Tiedemann, J.; Östling, R.; Goldberg, Y. The Low-Resource Double Bind: An Empirical Study of Pruning for Low-Resource Machine Translation. In Findings of the Association for Computational Linguistics: EMNLP 2023, Singapore; pp. 12290–12306.",
        "Wikimedia Foundation. Wikipedia database dumps. Available online: https://dumps.wikimedia.org (accessed on 28 October 2026).",
        "NLLB Team; Costa-jussà, M.R.; Cross, J.; et al. No Language Left Behind: Scaling Human-Centered Machine Translation. arXiv preprint arXiv:2207.04672, 2022.",
        "Kunchukuttan, A.; Mehta, V.; Bhattacharyya, P. The IIT Bombay English-Hindi Parallel Corpus. In Proceedings of the 16th EACL Workshop on Building and Using Comparable Corpora, Valencia, Spain, 2018; pp. 73–84.",
        "Tatoeba contributors. Tatoeba: Collection of sentences and translations. Available online: https://tatoeba.org (accessed on 28 October 2026).",
        "Devlin, J.; Chang, M.-W.; Lee, K.; Toutanova, K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In Proceedings of NAACL-HLT 2019, Minneapolis, MN, USA; pp. 4171–4186.",
        "Wang, L.; Yang, N.; Huang, X.; Jiao, B.; Yang, L.; Jiang, D.; Majumder, R.; Wei, F. Text Embeddings by Weakly-Supervised Contrastive Pre-training. arXiv preprint arXiv:2212.03533, 2022.",
        "Wolf, T.; Debut, L.; Sanh, V.; Chaumond, J.; Delangue, C.; Moi, A.; et al. Transformers: State-of-the-Art Natural Language Processing. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, Online; pp. 38–45.",
        "Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A.N.; Kaiser, Ł.; Polosukhin, I. Attention Is All You Need. In Proceedings of NeurIPS 2017, Long Beach, CA, USA; pp. 5998–6008.",
        "Popović, M. chrF: character n-gram F-score for automatic MT evaluation. In Proceedings of the Tenth Workshop on Statistical Machine Translation, Lisbon, Portugal, 2015; pp. 392–395.",
        "Loshchilov, I.; Hutter, F. Decoupled Weight Decay Regularization. In Proceedings of ICLR 2019, New Orleans, LA, USA.",
        "Smith, L.N.; Topin, N. Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates. In Proceedings of SPIE 10636, Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications, Orlando, FL, USA, 2018.",
        "Goyal, N.; Gao, C.; Chaudhary, V.; Chen, P.-J.; Wenzek, G.; Ju, D.; Krishnan, S.; Ranzato, M.; Guzmán, F. The FLORES-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation. arXiv preprint arXiv:2106.03193, 2021.",
    ]
    for i, r in enumerate(refs, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        _run(p, f"{i}. {r}", size=9)


def f0(x): return f"{x:.0f}"


def main() -> int:
    global LANG
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=("both", "en", "zh"), default="both",
                    help="both: English and Chinese side by side, for revision. "
                         "en: the single-language file to submit -- a journal "
                         "will not take a two-column bilingual manuscript. "
                         "zh: Chinese only")
    ap.add_argument("--out", default=None,
                    help="defaults to paper/manuscript_<lang>.docx")
    args = ap.parse_args()
    LANG = args.lang
    out = args.out or os.path.join(
        ROOT, "paper",
        "manuscript_bilingual.docx" if LANG == "both"
        else f"manuscript_{LANG}.docx")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    doc = Document()
    build(doc)
    doc.save(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
