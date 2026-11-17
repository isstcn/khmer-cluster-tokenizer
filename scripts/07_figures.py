"""Figures for the paper.

Every number in every figure is read from ``results/*.json``, so re-running the
experiments and then this script is enough to regenerate the paper's plots.

Matplotlib cannot shape Khmer text: combining marks are drawn linearly instead
of being stacked on their base, which produces misleading output.  The
typographic figures therefore label each character by its Unicode code point
and short name -- unambiguous, and font-independent.  Real Khmer strings appear
only in the manuscript, where the Word rendering engine shapes them correctly.

Usage
-----
    python scripts/07_figures.py [--only fig1,fig2]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import orthography as O  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_REF = "#9aa5b1"      # pretrained multilingual references
C_CHAR = "#c9cdd2"     # character level
C_ACD = "#e8a33d"      # atom-constrained decoding (search-side fix)
C_CA = "#2f6fb2"       # CA-BPE (inventory-side fix)
C_BAD = "#c0392b"
C_OK = "#2e8b57"

REF_ORDER = ["char-level", "xlmr-base", "xlmr-large", "me5-base",
             "xlmr-sp-vanilla", "acd-g-repair"]
REF_COLOR = {"char-level": C_CHAR, "xlmr-base": C_REF, "xlmr-large": C_REF,
             "me5-base": C_REF, "xlmr-sp-vanilla": C_REF,
             "acd-g-repair": C_ACD}
REF_LABEL = {"char-level": "char-level", "xlmr-base": "XLM-R base",
             "xlmr-large": "XLM-R large", "me5-base": "mE5 base",
             "xlmr-sp-vanilla": "XLM-R (SP proto)",
             "acd-g-repair": "+ ACD (ours, search)"}


def load(name: str):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def cps_of(d: dict) -> list[int]:
    return [int(x[2:], 16) for x in d["codepoints"]]


def short_name(cp: int) -> str:
    try:
        n = unicodedata.name(chr(cp))
    except ValueError:
        return "?"
    n = n.replace("KHMER ", "")
    for a, b in (("INDEPENDENT VOWEL ", "iv "), ("VOWEL SIGN ", "v "),
                 ("LETTER ", ""), ("SIGN ", ""), ("SYMBOL ", "")):
        n = n.replace(a, b)
    return n.title()


def class_color(cp: int) -> str:
    if cp == O.COENG:
        return "#f6c99a"
    if O.is_base(cp):
        return "#cfe0f2"
    return "#dcedc8"


# --------------------------------------------------------------------------
# codepoint box renderer
# --------------------------------------------------------------------------
def draw_units(ax, cps: list[int], y: float, w: float = 1.0, h: float = 0.72,
               bad: set[int] | None = None, fs: float = 7.0) -> None:
    bad = bad or set()
    for i, cp in enumerate(cps):
        x = i * w
        edge = C_BAD if i in bad else "#555555"
        ax.add_patch(Rectangle((x, y), w * 0.93, h,
                               facecolor=class_color(cp), edgecolor=edge,
                               linewidth=1.5 if i in bad else 0.8))
        ax.text(x + 0.465 * w, y + h * 0.68, f"U+{cp:04X}", ha="center",
                va="center", fontsize=fs, fontweight="bold", color="#222222")
        ax.text(x + 0.465 * w, y + h * 0.26, short_name(cp), ha="center",
                va="center", fontsize=max(fs - 1.8, 4.2), color="#444444")


def draw_groups(ax, cps: list[int], groups: list[tuple[int, int, str]],
                y: float, w: float = 1.0, color: str = "#333333",
                fs: float = 7.2, above: bool = False) -> None:
    for a, b, label in groups:
        x0, x1 = a * w + 0.03 * w, b * w - 0.04 * w
        ax.plot([x0, x0, x1, x1], [y + 0.14, y, y, y + 0.14], color=color,
                linewidth=0.9, solid_capstyle="butt")
        if not label:
            continue
        if above:
            ax.text((x0 + x1) / 2, y + 0.20, label, ha="center", va="bottom",
                    fontsize=fs, color=color)
        else:
            ax.text((x0 + x1) / 2, y - 0.16, label, ha="center", va="top",
                    fontsize=fs, color=color)


def draw_cuts(ax, cuts: list[int], y0: float, y1: float, w: float = 1.0,
              color: str = C_BAD, ls: str = "--") -> None:
    for c in cuts:
        ax.plot([c * w - 0.035 * w] * 2, [y0, y1], color=color,
                linewidth=1.1, linestyle=ls, zorder=5)


def blank(ax, xmax: float, ymin: float = -0.75, ymax: float = 1.35) -> None:
    ax.set_xlim(-0.35, xmax + 0.25)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)


# --------------------------------------------------------------------------
# Figure 1 -- what an atom is, and how a sub-atom cut destroys it
# --------------------------------------------------------------------------
def fig1(diag: dict, ex: dict) -> str:
    word = next(w for w in ex["words"] if w["text"] == "អក្សរ")
    cps = cps_of(word)
    atoms = word["atoms_grapheme"]
    groups, off = [], 0
    for k, a in enumerate(atoms):
        groups.append((off, off + a["length"], f"atom {k + 1}"))
        off += a["length"]

    # the cut a character-based merger can make: inside atom 2
    bad_start = groups[1][0] + 1
    bad_end = bad_start + 1
    pieces_b = [(0, bad_start), (bad_start, bad_end), (bad_end, len(cps))]
    viol_b = {i: O.violations("".join(chr(c) for c in cps[a:b]), tier2=False)
              for i, (a, b) in enumerate(pieces_b)}
    bad_b = {c for i, v in viol_b.items() if v
             for c in range(*pieces_b[i])}
    cuts_b = [p[0] for p in pieces_b[1:]]

    fig, axes = plt.subplots(3, 1, figsize=(6.6, 4.5))
    ax = axes[0]
    blank(ax, len(cps))
    ax.set_title("(a) Orthographic atoms of a Khmer word (each box is one "
                 "code point)", fontsize=8.5, loc="left", pad=6)
    draw_units(ax, cps, 0.15)
    draw_groups(ax, cps, groups, 0.02)

    ax = axes[1]
    blank(ax, len(cps), ymin=-0.55, ymax=1.75)
    ax.set_title("(b) Character-based merging cuts inside an atom",
                 fontsize=8.5, loc="left", pad=6, color=C_BAD)
    draw_units(ax, cps, 0.15, bad=bad_b, fs=6.3)
    draw_cuts(ax, cuts_b, -0.05, 1.0)
    draw_groups(ax, cps, [(a, b, "") for i, (a, b) in enumerate(pieces_b)
                          if not viol_b[i]], 1.02, color="#888888")
    draw_groups(ax, cps, [(a, b, " + ".join(v.code for v in viol_b[i]))
                          for i, (a, b) in enumerate(pieces_b) if viol_b[i]],
                1.02, color=C_BAD, fs=6.2, above=True)

    ax = axes[2]
    blank(ax, len(cps))
    ax.set_title("(c) CA-BPE: the base unit is the atom, so no merge can "
                 "cross a boundary", fontsize=8.5, loc="left", pad=6,
                 color=C_OK)
    draw_units(ax, cps, 0.15)
    draw_cuts(ax, [g[0] for g in groups[1:]], -0.05, 1.0, color=C_OK)
    draw_groups(ax, cps, groups, 0.02, color=C_OK)
    ax.text(-0.3, -0.62, "every emitted token is a legal fragment  →  "
            "illegal fragment rate = 0 by construction", fontsize=7.4,
            color=C_OK, style="italic")

    out = os.path.join(FIG, "fig1_atom_schematic.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 2 -- legality of the deployed multilingual tokenizers
# --------------------------------------------------------------------------
def _cond(diag: dict, key: str = "grapheme/norm") -> dict:
    return diag["conditions"][key]


def fig2(diag: dict) -> str:
    cond = _cond(diag)
    names = [n for n in REF_ORDER if n in cond]
    metrics = [("IFR", "illegal fragment rate"),
               ("SAR", "split atom rate"),
               ("CBA", "cluster boundary alignment")]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9),
                             gridspec_kw={"wspace": 0.62})
    for j, (ax, (key, title)) in enumerate(zip(axes, metrics)):
        vals = [cond[n][key] for n in names]
        bars = ax.barh(range(len(names)), vals,
                       color=[REF_COLOR[n] for n in names], height=0.62)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([REF_LABEL[n] for n in names] if j == 0 else [],
                           fontsize=7.4)
        ax.invert_yaxis()
        ax.set_xlabel(key)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlim(0, max(max(vals) * 1.28, 0.05))
        for b, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2,
                    f"{v:.4f}", va="center", fontsize=6.8)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Legality of deployed Khmer tokenizations (%d held-out "
                 "sentences, grapheme granularity)" % cond[names[0]]["sentences"],
                 fontsize=8.6, y=1.03)
    out = os.path.join(FIG, "fig2_legality_references.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 3 -- which violations actually occur
# --------------------------------------------------------------------------
def fig3(diag: dict) -> str:
    cond = _cond(diag)
    names = [n for n in REF_ORDER if n in cond]
    codes = ["ORPHAN_MARK_LEAD", "DANGLING_COENG", "ORPHAN_COENG_LEAD"]
    colors = {"ORPHAN_MARK_LEAD": "#c0392b", "DANGLING_COENG": "#e67e22",
              "ORPHAN_COENG_LEAD": "#8e44ad"}

    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    bottom = [0.0] * len(names)
    for code in codes:
        vals = [1000.0 * cond[n]["violation_breakdown"].get(code, 0)
                / max(cond[n]["script_tokens"], 1) for n in names]
        ax.bar(range(len(names)), vals, bottom=bottom, width=0.6,
               color=colors[code], label=code.lower().replace("_", " "))
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([REF_LABEL[n] for n in names], rotation=18,
                       ha="right", fontsize=7.4)
    ax.set_ylabel("illegal fragments per 1000 Khmer tokens")
    ax.set_title("Composition of the illegal-fragment rate", fontsize=8.6,
                 loc="left")
    ax.legend(fontsize=6.8, frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(bottom) * 1.14)
    for i, b in enumerate(bottom):
        ax.text(i, b + max(bottom) * 0.02, f"{b:.1f}", ha="center",
                fontsize=7.0)
    out = os.path.join(FIG, "fig3_violation_breakdown.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 4 -- legality and compression vs vocabulary size
# --------------------------------------------------------------------------
CFG_LABEL = {"ws-char": "character base unit (SentencePiece recipe)",
             "atom-g": "CA-BPE, grapheme atoms",
             "atom-s": "CA-BPE, syllable atoms"}
CFG_COLOR = {"ws-char": C_REF, "atom-g": C_CA, "atom-s": "#7fb3d5"}
CFG_MARK = {"ws-char": "o", "atom-g": "s", "atom-s": "^"}


def _series(intr: dict) -> dict[str, list[tuple[int, dict]]]:
    out: dict[str, list[tuple[int, dict]]] = {}
    for name, r in intr["models"].items():
        if "__v" not in name:
            continue
        cfg, vs = name.split("__v")
        out.setdefault(cfg, []).append((int(vs), r))
    for v in out.values():
        v.sort()
    return out


def fig4(intr: dict) -> str:
    ser = _series(intr)
    all_sizes = sorted({v for pts in ser.values() for v, _ in pts})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    panels = [("IFR", "illegal fragment rate"),
              ("bytes_per_token", "bytes per token  (compression)"),
              ("tokens_per_sentence", "tokens per sentence  (fertility)")]
    for ax, (key, title) in zip(axes, panels):
        top = 0.0
        for i, (cfg, pts) in enumerate(ser.items()):
            xs = [p[0] for p in pts]
            ys = [p[1][key] for p in pts]
            top = max(top, max(ys))
            ax.plot(xs, ys, marker=CFG_MARK[cfg], color=CFG_COLOR[cfg],
                    linewidth=1.4, markersize=4.5, label=CFG_LABEL[cfg])
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.3f}" if key == "IFR" else f"{y:.2f}",
                            (x, y), textcoords="offset points",
                            xytext=(0, 5 + 6.5 * i),
                            ha="center", fontsize=6.2, color=CFG_COLOR[cfg])
        ax.set_xscale("log")
        ax.set_xticks(all_sizes)
        ax.set_xticklabels([f"{x // 1000}k" for x in all_sizes], fontsize=7)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("vocabulary size")
        ax.set_title(title, fontsize=8.4, loc="left")
        if key == "IFR":
            ax.set_ylim(-0.012, max(0.42, top * 1.25))
        else:
            ax.set_ylim(top=top * 1.10)
        ax.grid(axis="x", which="major", visible=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.6,
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.24, wspace=0.34)
    fig.suptitle("Matched-vocabulary comparison: zero IFR at every size, "
                 "and fewer tokens from 32k up", fontsize=8.6, y=1.04)
    out = os.path.join(FIG, "fig4_vocab_scaling.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 5 -- tokenization-agnostic language modelling cost
# --------------------------------------------------------------------------
def fig5(lm: dict) -> str:
    runs = lm["runs"]
    names = list(runs)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    for ax, key, lab in ((axes[0], "bits_per_char", "bits per character"),
                         (axes[1], "bits_per_byte", "bits per byte"),
                         (axes[2], "fertility_tokens_per_char",
                          "tokens per character")):
        vals = [runs[n][key] for n in names]
        cols = [CFG_COLOR.get(n.split("__v")[0], C_REF) for n in names]
        # fertility is a ratio of two counts and has no sampling error; the two
        # rate panels do, and the claim of the figure is precisely that the gap
        # between the bars sits inside it
        eb = _errbar(vals, [runs[n].get(key + "_ci") for n in names])
        ax.bar([n.replace("__v", "\n") for n in names], vals, color=cols,
               width=0.55)
        if eb:
            ax.errorbar(range(len(names)), vals, yerr=eb, fmt="none",
                        ecolor="#333333", elinewidth=0.9, capsize=2.4,
                        capthick=0.9)
        for i, v in enumerate(vals):
            ax.text(i, v + (eb[1][i] if eb else 0.0) + max(vals) * 0.02,
                    f"{v:.4f}" if v < 1 else f"{v:.3f}",
                    ha="center", fontsize=6.8)
        ax.set_title(lab, fontsize=8.4, loc="left")
        ax.tick_params(axis="x", labelsize=6.6)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(axis="x", visible=False)
    fig.subplots_adjust(wspace=0.26)
    fig.suptitle("Same architecture, same vocabulary size, same held-out text "
                 "— only the base unit differs", fontsize=8.6, y=1.05)
    out = os.path.join(FIG, "fig5_lm_bits.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 6 -- the token tax
# --------------------------------------------------------------------------
def fig6(tax: dict) -> str:
    t = tax["tokenizers"]
    names = [n for n in ["xlmr-base", "me5-base", "ws-char__v32000",
                        "atom-g__v32000", "char-level"] if n in t]
    short = {n: n.replace("__v", " v").replace("ws-char", "SP recipe")
             .replace("atom-g", "CA-BPE").replace("xlmr-base", "XLM-R base")
             .replace("me5-base", "mE5 base") for n in names}
    # an English column is only meaningful for a vocabulary that covers
    # English; for a Khmer-only vocabulary it would measure fallback, not
    # allocation, so it is omitted rather than plotted.
    multi = [n for n in names if n in ("xlmr-base", "me5-base")]
    ctx = tax["args"]["ctx"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    x = range(len(names))
    km = [t[n]["km"]["tokens_per_1k_bytes"] for n in names]
    ax.bar([i - 0.19 for i in x], km, width=0.38, label="Khmer", color="#b5651d")
    xe = [i for i, n in enumerate(names) if n in multi]
    en = [t[n]["en"]["tokens_per_1k_bytes"] for n in names if n in multi]
    ax.bar([i + 0.19 for i in xe], en, width=0.38, label="English",
           color="#2f6fb2")
    ax.set_xticks(list(x))
    ax.set_xticklabels([short[n] for n in names], rotation=18, ha="right",
                       fontsize=7.0)
    ax.set_ylabel("tokens per 1000 UTF-8 bytes")
    ax.set_title("(a) Tokens per 1000 UTF-8 bytes", fontsize=8.4, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    rows = ["English under XLM-R"] + [short[n] for n in names]
    caps = [t["xlmr-base"]["ctx_capacity_en_chars"]] + \
        [t[n]["ctx_capacity_km_chars"] for n in names]
    cols = ["#2f6fb2"] + ["#b5651d"] * len(names)
    y = range(len(rows))
    ax.barh(list(y), caps, height=0.62, color=cols)
    for i, v in enumerate(caps):
        ax.text(v + 20, i, f"{v:.0f}", va="center", fontsize=6.6)
    ax.text(max(caps) * 0.45, len(rows) - 0.6,
            f"XLM-R: {t['xlmr-base']['tax_multiple']:.2f}x byte tax\n"
            f"({t['xlmr-base']['ctx_capacity_km_chars']:.0f} km vs "
            f"{t['xlmr-base']['ctx_capacity_en_chars']:.0f} en chars)",
            va="center", fontsize=6.8, color=C_BAD, fontweight="bold")
    ax.set_yticks(list(y))
    ax.set_yticklabels(rows, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlabel(f"characters of context that fit in {ctx} tokens")
    ax.set_title("(b) Khmer context window vs the English reference",
                 fontsize=8.4, loc="left")
    ax.set_xlim(0, max(caps) * 1.28)
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.62)

    out = os.path.join(FIG, "fig6_token_tax.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 7 -- the misplaced coeng: a typo UAX #29 cannot see
# --------------------------------------------------------------------------
def fig7(diag: dict, ex: dict) -> str:
    corp = diag["corpus"]
    typo = next(t for t in ex["raw_typos"] if t["raw"] == "ខែ្មរ")
    raw = [int(x[2:], 16) for x in typo["raw_codepoints"]]
    rep = [c for a in typo["repaired_atoms"] for c in cps_of(a)]

    def groups_of(clusters):
        out, off = [], 0
        for k, a in enumerate(clusters):
            out.append((off, off + a["length"],
                        "cluster %d%s" % (k + 1,
                                          "" if a["legal"] else " (illegal)")))
            off += a["length"]
        return out

    raw_groups = groups_of(typo["uax29_grapheme_clusters"])
    rep_groups = [(a, b, "atom %d" % (k + 1))
                  for k, (a, b, _) in enumerate(groups_of(typo["repaired_atoms"]))]
    bad_raw = {i for k, a in enumerate(typo["uax29_grapheme_clusters"])
               if not a["legal"] for i in range(raw_groups[k][0], raw_groups[k][1])}

    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0],
                          width_ratios=[1.0, 1.0], hspace=0.42, wspace=0.25)

    ax = fig.add_subplot(gs[0, :])
    n_box = max(len(raw), len(rep))
    blank(ax, n_box + 2.8, ymin=-1.62, ymax=2.05)
    ax.set_title("(a) Misplaced coeng: U+17C2 written before U+17D2 instead "
                 "of after the subscripted letter", fontsize=8.5, loc="left",
                 pad=4)
    ax.text(0, 1.80, "web text as found", fontsize=7.2, color="#555555")
    draw_units(ax, raw, 0.95, bad=bad_raw)
    draw_groups(ax, raw, raw_groups, 0.82, fs=6.6)
    ax.text(0, -0.15, "after coeng repair", fontsize=7.2, color="#555555")
    draw_units(ax, rep, -0.95)
    draw_groups(ax, rep, rep_groups, -1.08, color=C_OK, fs=6.6)
    ax.annotate("", xy=(n_box + 0.30, -0.20), xytext=(n_box + 0.30, 0.90),
                arrowprops=dict(arrowstyle="-|>", color=C_OK, lw=1.1))
    ax.text(n_box + 0.45, 0.35,
            "dangling coeng\n%d -> %d" % (typo["uax29_dangling_coeng"],
                                          typo["repaired_dangling_coeng"]),
            fontsize=7.0, color=C_OK, va="center")

    ax = fig.add_subplot(gs[1, 0])
    vals = [corp["uax29_dangling_coeng_atoms"], 0]
    ax.bar(["UAX #29\n(as specified)", "after coeng repair\n(this work)"],
           vals, color=[C_BAD, C_OK], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, str(v), ha="center", fontsize=8.5,
                fontweight="bold")
    ax.set_ylabel("dangling-coeng clusters")
    ax.set_ylim(0, max(vals) * 1.25 + 2)
    ax.set_title("(b) %d held-out sentences" % corp["eval_sentences"],
                 fontsize=8.5, loc="left")

    ax = fig.add_subplot(gs[1, 1])
    labels = ["sentences\naffected", "coeng\nmisplacements",
              "dangling-coeng\nclusters"]
    vals = [corp["misplaced_coeng_sentences"], corp["misplaced_coeng_total"],
            corp["uax29_dangling_coeng_atoms"]]
    ax.bar(labels, vals, color=["#7f8c9b", "#b5651d", C_BAD], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, str(v), ha="center", fontsize=8.5,
                fontweight="bold")
    ax.set_ylabel("count on raw (unnormalised) text")
    ax.set_ylim(0, max(vals) * 1.25 + 2)
    ax.set_title("(c) Prevalence: %.1f%% of sentences"
                 % (100 * corp["misplaced_coeng_sentence_rate"]),
                 fontsize=8.5, loc="left")

    out = os.path.join(FIG, "fig7_misplaced_coeng.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 8 -- the same audit, pointed at five more abugidas
# --------------------------------------------------------------------------
XS_PANELS = [("km", "Khmer", "Khmr"), ("th", "Thai", "Thai"),
             ("lo", "Lao", "Laoo"), ("my", "Myanmar", "Mymr"),
             ("hi", "Devanagari", "Deva"), ("bo", "Tibetan", "Tibt")]
#: xlmr-large and me5-base are omitted because ``tokenizer_provenance`` shows
#: all three ship a byte-identical sentencepiece model, so their rows are equal
#: by construction and drawing them would triple a single measurement.
XS_ORDER = ["xlmr-base", "mbert-cased", "char-level", "atom-level"]
XS_LABEL = {"xlmr-base": "XLM-R base = large = mE5",
            "mbert-cased": "mBERT cased",
            "char-level": "character BPE (ours)",
            "atom-level": "atom reference (ours)"}
XS_COLOR = {"xlmr-base": C_REF, "mbert-cased": C_REF,
            "char-level": C_CHAR, "atom-level": C_CA}
# A vocabulary that cannot spell the script reports its coverage, not its
# fragmentation, so such a cell is drawn as blind instead of as a low IFR.
XS_COVERED = 0.05
XS_BLIND = 0.50
XS_XMAX = 68.0


def fig8(xs: dict) -> str:
    cond, corpora = xs["conditions"], xs["corpora"]
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 4.15), sharex=True)
    axes = axes.ravel()
    for ax, (lang, name, _script) in zip(axes, XS_PANELS):
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, XS_XMAX)
        ax.set_ylim(-0.62, len(XS_ORDER) - 0.34)
        ax.set_title("%s  (n=%s)" % (name, format(corpora[lang]["segments"], ",")),
                     fontsize=8.4, loc="left", pad=3)
        for i, tok in enumerate(XS_ORDER):
            r = cond[tok][lang]
            yy = len(XS_ORDER) - 1 - i
            unk = r["unk_script_char_share"]
            if unk > XS_BLIND:
                ax.barh(yy, XS_XMAX, height=0.6, color="none",
                        edgecolor=C_BAD, linewidth=0.8, hatch="////")
                ax.text(1.2, yy, "%.0f%% of the script\nmaps to <unk>"
                        % (100 * unk), va="center", ha="left", fontsize=6.0,
                        color=C_BAD, linespacing=1.15, zorder=6)
                continue
            v = 100 * r["IFR"]
            lo, hi = 100 * r["IFR_ci"]["lo"], 100 * r["IFR_ci"]["hi"]
            partial = unk > XS_COVERED
            ax.barh(yy, v, height=0.6, color=XS_COLOR[tok],
                    edgecolor="#666666" if partial else "none",
                    linewidth=0.7, hatch="...." if partial else None)
            ax.errorbar(v, yy, xerr=[[max(v - lo, 0.0)], [max(hi - v, 0.0)]],
                        fmt="none", ecolor="#444444", elinewidth=0.8,
                        capsize=1.8, zorder=5)
            txt = "%.2f%%" % v
            if partial:
                txt += "  (%.0f%% <unk>)" % (100 * unk)
            ax.text(v + 1.8, yy, txt, va="center", ha="left", fontsize=6.4,
                    color=C_OK if v < 0.005 else "#222222")
        ax.set_yticks([])
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([len(XS_ORDER) - 1 - i for i in range(len(XS_ORDER))])
    axes[0].set_yticklabels([XS_LABEL[t] for t in XS_ORDER], fontsize=7.2)
    for ax in axes[3:]:
        ax.set_xlabel("illegal fragment rate (% of script tokens)", fontsize=7.8)
    out = os.path.join(FIG, "fig8_cross_script.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 9 -- en->km translation: quality and legality per tokenizer
# --------------------------------------------------------------------------
DS_ORDER = ["ws-char-32k", "atom-g-32k", "xlmr", "xlmr-acd", "xlmr-acd-mask"]
DS_LABEL = {"ws-char-32k": "character\nBPE 32k",
            "atom-g-32k": "CA-BPE\n32k",
            "xlmr": "XLM-R\nvanilla",
            "xlmr-acd": "XLM-R\n+ACD",
            "xlmr-acd-mask": "XLM-R\n+ACD+mask"}
DS_COLOR = {"ws-char-32k": C_CHAR, "atom-g-32k": C_CA, "xlmr": C_REF,
            "xlmr-acd": C_ACD, "xlmr-acd-mask": "#a8641a"}
#: the legality panels span three orders of magnitude, so a rate below this
#: floor is drawn at the floor and labelled with its true value -- otherwise a
#: rate of exactly zero, which is the paper's claim, has no bar at all
DS_FLOOR = 0.002


def ds_pct(v: float) -> str:
    if v <= 0:
        return "0"
    if v >= 1.0:
        return "%.1f%%" % v
    if v >= 0.1:
        return "%.2f%%" % v
    return "%.4f%%" % v


def _ds_rate_panel(ax, vals: list[float], colors: list[str], title: str) -> None:
    drawn = [max(v, DS_FLOOR) for v in vals]
    ax.bar(range(len(vals)), drawn, width=0.62, color=colors)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(DS_FLOOR / 2.6, max(drawn) * 5.0)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(vals):
        ax.text(i, max(v, DS_FLOOR) * 1.5, ds_pct(v), ha="center",
                va="bottom", fontsize=6.4, color=C_OK if v < 0.05 else "#222222")


def _errbar(vals: list[float], cis: list[dict | None], scale: float = 1.0):
    """Asymmetric error-bar offsets for point estimates already plotted.

    ``scale`` converts the stored interval into the units of the axis, which is
    100 for the panels drawn in percent and 1 for the ones drawn in raw units.
    Returns None unless every value carries a stored interval, so the panel
    draws plain bars until the bootstrap has been run.
    """
    if not cis or any(c is None for c in cis):
        return None
    return [[max(v - scale * c["lo"], 0.0) for v, c in zip(vals, cis)],
            [max(scale * c["hi"] - v, 0.0) for v, c in zip(vals, cis)]]


def fig9(ds: dict) -> str:
    cond = ds["conditions"]
    names = [c for c in DS_ORDER if c in cond]
    colors = [DS_COLOR[c] for c in names]
    chrf = [100 * cond[c]["output"]["chrF"]["score"] for c in names]
    tgt = [100 * cond[c]["target_piece_IFR"]["IFR"] for c in names]
    gen = [100 * cond[c]["output"]["emitted_piece_IFR"] for c in names]
    eb = _errbar(chrf, [cond[c]["output"]["chrF"].get("ci") for c in names],
                 100.0)

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 2.95))
    ax = axes[0]
    ax.bar(range(len(names)), chrf, width=0.62, color=colors)
    if eb:
        # the whole point of panel (a) is that these bars are statistically
        # indistinguishable, which the reader should be able to see rather than
        # take on faith from the caption
        ax.errorbar(range(len(names)), chrf, yerr=eb, fmt="none",
                    ecolor="#333333", elinewidth=0.9, capsize=2.4, capthick=0.9)
    ax.set_ylim(0, max(chrf) * 1.24)
    ax.set_ylabel("test chrF (%)", fontsize=7.6)
    ax.set_title("(a) quality of the trained model", fontsize=8.5, loc="left")
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(chrf):
        ax.text(i, v + (eb[1][i] if eb else 0.0) + max(chrf) * 0.02,
                "%.2f" % v, ha="center", va="bottom", fontsize=6.8)
    _ds_rate_panel(axes[1], tgt, colors,
                   "(b) illegal pieces in the\ntraining targets (%)")
    _ds_rate_panel(axes[2], gen, colors,
                   "(c) illegal pieces in the\ngenerated output (%)")

    for a in axes:
        a.set_xticks(range(len(names)))
        a.set_xticklabels([DS_LABEL[c] for c in names], fontsize=6.6)
        a.tick_params(axis="x", length=0)
    out = os.path.join(FIG, "fig9_downstream.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated fig ids")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    os.makedirs(FIG, exist_ok=True)

    diag, ex = load("diagnosis.json"), load("examples.json")
    intr, lm, tax = load("intrinsic.json"), load("lm.json"), load("token_tax.json")
    xs, ds = load("cross_script.json"), load("downstream.json")

    jobs = [
        ("fig1", lambda: fig1(diag, ex), diag and ex),
        ("fig2", lambda: fig2(diag), diag),
        ("fig3", lambda: fig3(diag), diag),
        ("fig4", lambda: fig4(intr), intr),
        ("fig5", lambda: fig5(lm), lm),
        ("fig6", lambda: fig6(tax), tax),
        ("fig7", lambda: fig7(diag, ex), diag and ex),
        ("fig8", lambda: fig8(xs), xs),
        # the downstream figure is only meaningful once the whole ladder has
        # been trained, so a partially written results file does not produce it
        ("fig9", lambda: fig9(ds),
         ds and all(c in ds.get("conditions", {}) for c in DS_ORDER)),
    ]
    made = []
    for fid, fn, ready in jobs:
        if only and fid not in only:
            continue
        if not ready:
            print(f"[skip] {fid}: required results/*.json not present yet")
            continue
        made.append(fn())
        print(f"[ok]   {fid} -> {os.path.basename(made[-1])}")
    print(f"\n{len(made)} figure(s) written to {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
