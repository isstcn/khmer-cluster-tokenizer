"""Experiment 6 -- does orthographic legality matter for a downstream task?

Experiments 1-5 measure tokenizers.  A reviewer can reasonably ask whether the
illegal fragments they document cost anything a reader would notice.  This
script answers with the task Khmer NLP is usually evaluated on -- English to
Khmer translation -- using a small transformer trained from scratch, so that
nothing between the tokenizer and the score is a black box and the whole
comparison fits on one GPU.

Five conditions, three contrasts:

    ws-char-32k    BPE whose base unit is the character.  This is what
                   SentencePiece does for Khmer inside XLM-R.
    atom-g-32k     BPE whose base unit is the orthographic atom, i.e. CA-BPE.
    xlmr           the frozen XLM-R unigram vocabulary (250k), vanilla encode.
    xlmr-acd       the same frozen vocabulary with the training targets encoded
                   by Atom-Constrained Decoding, decoded without constraint.
    xlmr-acd-mask  ACD targets again, but every illegal piece is additionally
                   forbidden at generation time -- the strongest search-side
                   fix available without touching the vocabulary.

The first pair holds the vocabulary size, the training data and the architecture
fixed and varies only the base unit.  The last three hold the vocabulary fixed
and walk up the strength of the search-side remedy, from none, to ACD's soft
penalty, to a hard mask.  If the illegal fragments were an artefact of search
the ladder should reach zero; it does not, because a soft penalty can only
choose among pieces that exist and a hard mask can only refuse them.

The English source tokenizer is the same 32k BPE in all five conditions, so the
only thing that differs is how Khmer is represented.

Every score is computed on *text*, not on tokens, so the conditions are
comparable: chrF (character n-gram F-score) and atom-level BLEU measure
translation quality; the output violation rate measures the share of hypotheses
that are not well-formed Khmer, which is what a reader or a renderer would see.
chrF and BLEU are implemented here because ``sacrebleu`` is not a dependency of
this project, and both are reported with their sub-scores so they can be checked.

Two properties of the comparison are worth stating before the numbers.  The
250k conditions carry roughly six times the embedding parameters of the 32k
ones, so any advantage of the atom-based tokenizer is conservative.  And the
models are small: absolute quality is far below a production system, which does
not matter because the conditions share every other choice.

Usage
-----
    python scripts/11_translation.py --quick
    python scripts/11_translation.py --train-pairs 80000 --epochs 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import metrics as M, orthography as O  # noqa: E402
from khmertok.bpe import (METASPACE, SPECIAL_TOKENS, AtomPretokenizer,  # noqa: E402
                          WhitespaceCharPretokenizer, build_vocab, load_encoder,
                          train_bpe)

PRETRAINED = os.environ.get("PRETRAINED_DIR", os.path.join(ROOT, "_models"))
NLLB_DIR = os.environ.get("NLLB_DIR", os.path.join(ROOT, "data", "nllb"))
# its own subdirectory: ``03_intrinsic.py`` globs ``models/*__v*.json`` and
# evaluates everything it finds on the Khmer Wikipedia test split, which would
# put this experiment's English source tokenizer in the paper's Khmer table
MODEL_DIR = os.path.join(ROOT, "models", "nllb")
OUT = os.path.join(ROOT, "results", "downstream.json")
SP_MODEL = os.path.join(PRETRAINED, "xlm-roberta-base", "sentencepiece.bpe.model")

#: condition -> (target tokenizer spec, legality-masked generation)
CONDITIONS = [
    ("ws-char-32k", "bpe:nllb-km-ws-char__v{V}.json", False),
    ("atom-g-32k", "bpe:nllb-km-atom-g__v{V}.json", False),
    ("xlmr", "sp:vanilla", False),
    ("xlmr-acd", "sp:acd", False),
    ("xlmr-acd-mask", "sp:acd", True),
]

PRETOKENIZERS = {
    "ws-char": WhitespaceCharPretokenizer,
    "atom-g": lambda: AtomPretokenizer("grapheme", True),
}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_pairs(train_n: int, dev_n: int, test_n: int) -> dict:
    """One pass over the filtered NLLB cache.

    Training takes the head of the file and evaluation the tail, so the
    tokenizer, the model and the reported scores never see the same pair.
    """
    cache = os.path.join(NLLB_DIR, "en-km.filtered.jsonl")
    if not os.path.exists(cache):
        from khmertok import data as D
        print(f"building {cache} from the OPUS archive ...", flush=True)
        D.load_nllb(NLLB_DIR)
    train: list[tuple[str, str]] = []
    tail: deque[tuple[str, str]] = deque(maxlen=dev_n + test_n)
    with open(cache, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            rec = json.loads(line)
            if i < train_n:
                train.append((rec["en"], rec["km"]))
            else:
                tail.append((rec["en"], rec["km"]))
    tail = list(tail)
    if len(tail) < dev_n + test_n:
        raise RuntimeError(f"only {len(tail)} pairs after the training slice; "
                           f"need {dev_n + test_n}")
    return {"train": train, "dev": tail[:dev_n], "test": tail[dev_n:]}


def collect_sequences(sentences: list[str], pretokenizer) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    for s in sentences:
        for p in pretokenizer(s):
            out.append(tuple(p.units))
    return out


def ensure_bpe(name: str, pretokenizer_name: str, sentences: list[str],
               vocab_size: int, force: bool) -> str:
    """Train (once) and return the path to a matched-vocabulary BPE model."""
    path = os.path.join(MODEL_DIR, f"{name}__v{vocab_size}.json")
    if os.path.exists(path) and not force:
        print(f"  [skip] {os.path.basename(path)} exists", flush=True)
        return path
    pt = PRETOKENIZERS[pretokenizer_name]()
    t0 = time.time()
    seqs = collect_sequences(sentences, pt)
    base_units = {u for s in seqs for u in s}
    merges = train_bpe(seqs, vocab_size, min_freq=2)
    vocab = build_vocab(set(seqs), merges)
    rec = {"config": name, "pretokenizer": pt.name,
           "vocab_size_target": vocab_size, "vocab_size_actual": len(vocab),
           "base_units": len(base_units), "merges": len(merges),
           "train_sentences": len(sentences), "min_freq": 2,
           "seconds": round(time.time() - t0, 2),
           "vocab": vocab, "merge_list": [list(m) for m in merges]}
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False)
    print(f"  [ok]   {os.path.basename(path)}: {len(vocab):,} entries, "
          f"{len(merges):,} merges ({rec['seconds']}s)", flush=True)
    return path


# --------------------------------------------------------------------------
# target tokenizers
# --------------------------------------------------------------------------
@dataclass
class Target:
    """Everything the seq2seq needs from a Khmer tokenizer.

    ``legal_ids`` is the generation-side form of ACD's illegal-fragment
    penalty: a boolean mask over the vocabulary that is ``True`` for every piece
    a renderer can draw on its own.  It is ``None`` when generation is
    unconstrained.
    """
    name: str
    vocab_size: int
    pad_id: int
    bos_id: int
    eos_id: int
    unk_id: int
    legal_ids: torch.Tensor | None
    encode: object
    pieces: object
    decode: object
    meta: dict


def bpe_target(name: str, path: str) -> Target:
    enc = load_encoder(path)
    inv = {i: t for t, i in enc.vocab.items()}
    pad, bos, eos, unk = (enc.vocab[s] for s in ("<pad>", "<s>", "</s>", "<unk>"))
    meta = {k: v for k, v in enc.meta.items() if k not in ("vocab", "merge_list")}
    return Target(
        name=name, vocab_size=len(enc.vocab), pad_id=pad, bos_id=bos, eos_id=eos,
        unk_id=unk, legal_ids=None,
        encode=lambda text: enc.encode(text).ids,
        pieces=lambda ids: [inv.get(i, "") for i in ids],
        decode=lambda ids: "".join(inv.get(i, "") for i in ids)
                          .replace(METASPACE, " ").strip(),
        meta=meta,
    )


def legality_mask(pieces: list[str], blocked: set[int]) -> torch.Tensor:
    """``True`` where a piece can be emitted without breaking the orthography.

    Special tokens and pieces that hold no Khmer character are always allowed;
    a Khmer-bearing piece is allowed only if it is a legal fragment, which is
    exactly the predicate the whole paper measures.  The mask is computed once
    per vocabulary.
    """
    mask = torch.ones(len(pieces), dtype=torch.bool)
    for i, p in enumerate(pieces):
        if i in blocked:
            mask[i] = False
            continue
        body = M.strip_markers(p)
        if body and O.contains_khmer(body) and O.violations(body, tier2=False):
            mask[i] = False
    return mask


def sp_target(name: str, acd: bool) -> Target:
    import sentencepiece as spm
    from khmertok.constrained import AtomConstrainedDecoder, VanillaSentencePiece
    sp = spm.SentencePieceProcessor()
    sp.Load(SP_MODEL)
    impl = AtomConstrainedDecoder(sp, "grapheme", True) if acd \
        else VanillaSentencePiece(sp)
    n = sp.GetPieceSize()
    pieces = [sp.IdToPiece(i) for i in range(n)]
    unk, bos, eos = sp.unk_id(), sp.bos_id(), sp.eos_id()
    # the SentencePiece model has no padding piece, so one row is appended
    pad = n
    mask = legality_mask(pieces + ["<pad>"], blocked={unk, pad})
    meta = {"tokenizer": "xlm-roberta-base sentencepiece unigram",
            "native_pieces": n, "encoder": "acd" if acd else "vanilla",
            "illegal_pieces_in_inventory": int((~mask).sum())}
    return Target(
        name=name, vocab_size=n + 1, pad_id=pad, bos_id=bos, eos_id=eos,
        unk_id=unk, legal_ids=mask,
        encode=lambda text: impl.encode(text).ids,
        pieces=lambda ids: [pieces[i] if i < n else "<pad>" for i in ids],
        decode=lambda ids: sp.DecodeIds([i for i in ids if i < n]),
        meta=meta,
    )


def build_targets(vocab_size: int) -> dict[str, Target]:
    """One target per condition; conditions sharing a spec share its encoder.

    ``replace`` rather than mutation, because ``xlmr-acd`` and
    ``xlmr-acd-mask`` are the same tokenizer searched two ways and must not
    end up sharing the mask.
    """
    out: dict[str, Target] = {}
    cache: dict[str, Target] = {}
    for name, spec, masked in CONDITIONS:
        if spec not in cache:
            cache[spec] = (bpe_target(name, os.path.join(
                               MODEL_DIR, spec[4:].format(V=vocab_size)))
                           if spec.startswith("bpe:")
                           else sp_target(name, acd=spec.endswith("acd")))
        base = cache[spec]
        out[name] = replace(
            base, name=name,
            legal_ids=base.legal_ids if masked else None,
            meta={**base.meta, "condition": name, "masked_generation": masked})
    return out


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class EncBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask,
                         need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.ln2(x)))


class DecBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout,
                                               batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, heads, dropout=dropout,
                                                batch_first=True)
        self.ln3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, causal, mem, mem_pad):
        h = self.ln1(x)
        a, _ = self.self_attn(h, h, h, attn_mask=causal,
                              need_weights=False)
        x = x + self.drop(a)
        h = self.ln2(x)
        a, _ = self.cross_attn(h, mem, mem, key_padding_mask=mem_pad,
                               need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.ln3(x)))


class TinySeq2Seq(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, d: int, layers: int,
                 heads: int, ctx: int, dropout: float):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, d)
        self.src_pos = nn.Embedding(ctx, d)
        self.enc = nn.ModuleList(EncBlock(d, heads, dropout) for _ in range(layers))
        self.enc_ln = nn.LayerNorm(d)
        self.tgt_emb = nn.Embedding(tgt_vocab, d)
        self.tgt_pos = nn.Embedding(ctx, d)
        self.dec = nn.ModuleList(DecBlock(d, heads, dropout) for _ in range(layers))
        self.dec_ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, tgt_vocab, bias=False)
        self.head.weight = self.tgt_emb.weight          # tied
        self.ctx = ctx
        # ``nn.Embedding`` defaults to N(0, 1).  With a tied output head that
        # puts the initial logits at O(d) and the initial cross-entropy near
        # 150 nats -- two orders of magnitude above ln(V) -- so fp16 scaling
        # saturates and the model never trains.  All four tables are therefore
        # initialised at the conventional std=0.02, and the token embedding is
        # not amplified by sqrt(d).
        for e in (self.src_emb, self.src_pos, self.tgt_emb, self.tgt_pos):
            nn.init.normal_(e.weight, mean=0.0, std=0.02)

    def encode(self, src, src_pad):
        t = src.size(1)
        x = self.src_emb(src) \
            + self.src_pos(torch.arange(t, device=src.device))[None]
        for b in self.enc:
            x = b(x, src_pad)
        return self.enc_ln(x)

    def decode(self, ys, mem, mem_pad):
        t = ys.size(1)
        causal = torch.triu(torch.full((t, t), float("-inf"), device=ys.device), 1)
        x = self.tgt_emb(ys) \
            + self.tgt_pos(torch.arange(t, device=ys.device))[None]
        for b in self.dec:
            x = b(x, causal, mem, mem_pad)
        return self.dec_ln(x)

    def project(self, x):
        return self.head(x)


def loss_chunk(batch: int, vocab: int, budget_bytes: float = 3e8) -> int:
    """Sequence positions per logits block, so peak memory is vocab-independent.

    The output projection is ``batch x T x V``; with the frozen 250k vocabulary
    an unchunked loss would not fit on an 11 GB card.  The budget covers one
    block of fp32 logits and leaves room for the log-softmax intermediate.
    """
    return max(1, int(budget_bytes / 4.0 / max(batch * vocab, 1)))


# --------------------------------------------------------------------------
# metrics, all computed on text so that conditions are comparable
# --------------------------------------------------------------------------
def _char_ngrams(s: str, n: int) -> Counter:
    s = "".join(s.split())
    return Counter(s[i:i + n] for i in range(max(len(s) - n + 1, 0)))


def chrf_stats(hyps: list[str], refs: list[str], n_max: int = 6) -> np.ndarray:
    """Per-sentence sufficient statistics for corpus chrF, shape (S, n_max, 3).

    chrF is a corpus-level ratio of n-gram totals, not a mean of sentence
    scores, so a bootstrap has to resample these counts and re-derive the
    ratio; averaging per-sentence F-scores would measure something else.
    """
    out = np.zeros((len(hyps), n_max, 3), dtype=np.int64)
    for i, (h, r) in enumerate(zip(hyps, refs)):
        for j, n in enumerate(range(1, n_max + 1)):
            ch, cr = _char_ngrams(h, n), _char_ngrams(r, n)
            out[i, j] = (sum((ch & cr).values()), sum(ch.values()),
                         sum(cr.values()))
    return out


def chrf_from_sums(sums: np.ndarray, beta: float = 2.0) -> np.ndarray:
    """chrF of each row of ``sums``, i.e. of ``(R, n_max, 3)`` n-gram totals."""
    hit = sums[:, :, 0].astype(np.float64)
    p = hit / np.maximum(sums[:, :, 1], 1)
    r = hit / np.maximum(sums[:, :, 2], 1)
    f = (1 + beta ** 2) * p * r / np.maximum(beta ** 2 * p + r, 1e-9)
    return f.mean(axis=1)


def chrf_from_stats(stats: np.ndarray, beta: float = 2.0) -> dict:
    """Corpus-level chrF: the mean over n of the character n-gram F-score."""
    sums = stats.sum(axis=0)
    n_max = sums.shape[0]
    per_n = []
    for j, n in enumerate(range(1, n_max + 1)):
        hit = int(sums[j, 0])
        p = hit / max(int(sums[j, 1]), 1)
        r = hit / max(int(sums[j, 2]), 1)
        f = (1 + beta ** 2) * p * r / max(beta ** 2 * p + r, 1e-9)
        per_n.append({"n": n, "precision": p, "recall": r, "f": f})
    return {"score": sum(x["f"] for x in per_n) / len(per_n), "per_n": per_n,
            "n_max": n_max, "beta": beta}


def chrf(hyps: list[str], refs: list[str], n_max: int = 6,
         beta: float = 2.0) -> dict:
    return chrf_from_stats(chrf_stats(hyps, refs, n_max), beta)


def atom_tokens(text: str) -> list[str]:
    return [t for t in O.repair_segment(text, "grapheme") if t.strip()]


def bleu_stats(hyps: list[str], refs: list[str],
               max_n: int = 4) -> np.ndarray:
    """Per-sentence sufficient statistics for atom BLEU, shape (S, 2*max_n+2).

    Layout is clipped counts, candidate counts, then the hypothesis and
    reference atom lengths, which is everything the corpus score and its
    brevity penalty are built from.
    """
    out = np.zeros((len(hyps), 2 * max_n + 2), dtype=np.int64)
    for i, (h, r) in enumerate(zip(hyps, refs)):
        ht, rt = atom_tokens(h), atom_tokens(r)
        out[i, 2 * max_n] = len(ht)
        out[i, 2 * max_n + 1] = len(rt)
        for n in range(1, max_n + 1):
            avail = Counter(tuple(rt[k:k + n]) for k in range(len(rt) - n + 1))
            for k in range(len(ht) - n + 1):
                g = tuple(ht[k:k + n])
                out[i, max_n + n - 1] += 1
                if avail[g] > 0:
                    avail[g] -= 1
                    out[i, n - 1] += 1
    return out


def bleu_from_sums(sums: np.ndarray, max_n: int = 4) -> np.ndarray:
    """Atom BLEU of each row of ``sums``, matching :func:`atom_bleu` exactly."""
    clipped = sums[:, :max_n].astype(np.float64)
    total = sums[:, max_n:2 * max_n].astype(np.float64)
    hyp_len = sums[:, 2 * max_n].astype(np.float64)
    ref_len = sums[:, 2 * max_n + 1].astype(np.float64)
    prec = clipped / np.maximum(total, 1.0)
    with np.errstate(divide="ignore"):
        geo = np.exp(np.log(prec).mean(axis=1))
    geo = np.where(prec.min(axis=1) <= 0, 0.0, geo)
    bp = np.where(hyp_len > ref_len, 1.0,
                  np.exp(1 - ref_len / np.maximum(hyp_len, 1.0)))
    return bp * geo


def atom_bleu_from_stats(stats: np.ndarray, max_n: int = 4) -> dict:
    """Corpus BLEU over orthographic atoms instead of whitespace words.

    Khmer writes no spaces, so word-level BLEU would need a segmenter and would
    then measure that segmenter.  Atoms are defined by the orthography alone.
    """
    sums = stats.sum(axis=0)
    clipped = [int(sums[i]) for i in range(max_n)]
    total = [int(sums[max_n + i]) for i in range(max_n)]
    hyp_len, ref_len = int(sums[2 * max_n]), int(sums[2 * max_n + 1])
    prec = [clipped[i] / max(total[i], 1) for i in range(max_n)]
    if min(prec) <= 0:
        return {"bleu": 0.0, "precisions": prec, "brevity_penalty": 0.0,
                "hyp_atoms": hyp_len, "ref_atoms": ref_len}
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return {"bleu": bp * math.exp(sum(math.log(p) for p in prec) / max_n),
            "precisions": prec, "brevity_penalty": bp,
            "hyp_atoms": hyp_len, "ref_atoms": ref_len}


def atom_bleu(hyps: list[str], refs: list[str], max_n: int = 4) -> dict:
    return atom_bleu_from_stats(bleu_stats(hyps, refs, max_n), max_n)


#: the intervals live in ``metrics.bootstrap_ci`` so that the language-model
#: probe and this one draw them the same way and can be compared
bootstrap_ci = M.bootstrap_ci


def output_legality(stats: np.ndarray, codes: Counter, n_words: int) -> dict:
    """Is the hypothesis well-formed Khmer *text*?

    Measured per whitespace-delimited word of the detokenised output, so it is
    independent of the tokenizer that produced it.  ``ORPHAN_*`` codes are the
    ones a renderer shows as a dotted circle, which is the failure a reader
    actually sees.  Aggregates a :func:`legality_scan`.
    """
    n = max(stats.shape[0], 1)
    return {
        "sentences": int(stats.shape[0]),
        "words": int(n_words),
        "violation_rate": float(stats[:, 0].sum()) / n,
        "orphan_rate": float(stats[:, 1].sum()) / n,
        "violations_per_1k_words": 1000.0 * sum(codes.values()) / max(n_words, 1),
        "breakdown": dict(codes.most_common()),
    }


def legality_scan(hyps: list[str]) -> tuple[np.ndarray, Counter, int]:
    """Per-sentence (violated, orphaned) indicators, the codes, and word count.

    One pass, because the point estimate and the bootstrap over it are built
    from the same walk: the rates are means of these indicators, so resampling
    sentences is resampling rows.
    """
    stats = np.zeros((len(hyps), 2), dtype=np.int64)
    codes: Counter = Counter()
    n_words = 0
    for i, h in enumerate(hyps):
        words = h.split()
        n_words += len(words)
        vs = [v for w in words for v in O.violations(w, tier2=False)]
        if not vs:
            continue
        stats[i, 0] = 1
        for v in vs:
            codes[v.code] += 1
        if any(v.code in O.ORPHAN_CODES for v in vs):
            stats[i, 1] = 1
    return stats, codes, n_words


def piece_scan(sequences: list[list[str]]) -> tuple[np.ndarray, Counter]:
    """Per-sequence (illegal, Khmer) piece counts and the violation codes.

    Shared by the teaching targets and the emitted outputs, which are both lists
    of piece strings: the IFR of each is a ratio of two per-sequence totals, so
    one scan serves the point estimate and its bootstrap.
    """
    stats = np.zeros((len(sequences), 2), dtype=np.int64)
    codes: Counter = Counter()
    for i, pieces in enumerate(sequences):
        for p in pieces:
            body = M.strip_markers(p)
            if not body or not O.contains_khmer(body):
                continue
            stats[i, 1] += 1
            vs = O.violations(body, tier2=False)
            if vs:
                stats[i, 0] += 1
                for v in vs:
                    codes[v.code] += 1
    return stats, codes


def piece_legality(stats: np.ndarray, codes: Counter) -> dict:
    """IFR of the token sequences the model is trained to emit."""
    n_khmer = int(stats[:, 1].sum())
    return {"khmer_pieces": n_khmer,
            "IFR": int(stats[:, 0].sum()) / max(n_khmer, 1),
            "breakdown": dict(codes.most_common())}


def piece_ifr_from_sums(sums: np.ndarray) -> np.ndarray:
    """Illegal share of Khmer pieces for each row of :func:`piece_scan`."""
    return sums[:, 0] / np.maximum(sums[:, 1], 1)


# --------------------------------------------------------------------------
# training and generation
# --------------------------------------------------------------------------
def pad_batch(seqs: list[list[int]], pad_id: int,
              device: str) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    out = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device)


def prepare(pairs, src, tgt, max_src: int, max_tgt: int):
    """Encode and drop pairs that would not fit the context window."""
    out = []
    for en, km in pairs:
        s = src.encode(en)
        t = [tgt.bos_id] + tgt.encode(km) + [tgt.eos_id]
        if 1 < len(s) <= max_src and 2 < len(t) <= max_tgt:
            out.append((s, t, en, km))
    return out


#: how many leading pairs of each split are re-encoded to validate a cached
#: encoding before it is trusted
CACHE_CHECK = 150


def enc_cache_key(name: str, tgt, src, data: dict, args) -> str:
    """Everything that can change the prepared splits, except the seed.

    The targets are a function of the tokenizers and the data alone -- the
    training seed only touches initialisation and shuffle order -- which is
    what makes an encoding cache sound for a seed repeat.
    """
    key = {
        "condition": name,
        "src": src.meta, "src_vocab": src.vocab_size,
        "tgt": tgt.meta, "tgt_vocab": tgt.vocab_size,
        "pad": tgt.pad_id, "bos": tgt.bos_id, "eos": tgt.eos_id,
        "max_src": args.max_src, "max_tgt": args.max_tgt,
        "data": {k: [len(v), sum(len(a) for a, _ in v), sum(len(b) for _, b in v)]
                 for k, v in data.items()},
    }
    blob = json.dumps(key, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def load_enc_cache(path: str, splits: dict, src, tgt, args) -> dict | None:
    """Return the cached splits, or None unless they re-encode identically."""
    try:
        with open(path, encoding="utf-8") as fh:
            cached = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if set(cached) != set(splits):
        return None
    for split, pairs in splits.items():
        rows = cached[split]
        if len(rows) > len(pairs):
            return None
        for row, (en, km) in zip(rows[:CACHE_CHECK], pairs):
            s = src.encode(en)
            t = [tgt.bos_id] + tgt.encode(km) + [tgt.eos_id]
            if not (1 < len(s) <= args.max_src and 2 < len(t) <= args.max_tgt):
                return None
            if row[0] != s or row[1] != t or row[2] != en or row[3] != km:
                return None
    return {k: [tuple(r) for r in v] for k, v in cached.items()}


def prepared_splits(name: str, tgt, src, data: dict, args) -> dict:
    """The encoded splits, from the cache directory when one is given.

    Encoding the ACD targets is the expensive half of a 250k condition and is
    identical for every training seed, so a seed repeat reads it back instead
    of paying for it again.  Off by default: without ``--encode-cache`` this is
    exactly the loop it has always been.
    """
    splits = {k: v for k, v in data.items()}
    if not args.encode_cache:
        return {k: prepare(v, src, tgt, args.max_src, args.max_tgt)
                for k, v in splits.items()}
    os.makedirs(args.encode_cache, exist_ok=True)
    path = os.path.join(args.encode_cache,
                        f"{name}__{enc_cache_key(name, tgt, src, data, args)}.json")
    t0 = time.time()
    hit = load_enc_cache(path, splits, src, tgt, args)
    if hit is not None:
        print(f"  encode cache hit ({time.time() - t0:.0f}s): {path}", flush=True)
        return hit
    enc = {k: prepare(v, src, tgt, args.max_src, args.max_tgt)
           for k, v in splits.items()}
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({k: [list(r) for r in v] for k, v in enc.items()},
                  fh, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, path)
    print(f"  encode cache written ({time.time() - t0:.0f}s): {path}", flush=True)
    return enc


@torch.no_grad()
def generate(model, batch_src, src_pad_id, tgt: Target, max_new: int,
             device: str) -> list[list[int]]:
    src_pad = batch_src == src_pad_id
    mem = model.encode(batch_src, src_pad)
    b = batch_src.size(0)
    ys = torch.full((b, 1), tgt.bos_id, dtype=torch.long, device=device)
    done = torch.zeros(b, dtype=torch.bool, device=device)
    legal = None if tgt.legal_ids is None else tgt.legal_ids.to(device)
    for _ in range(max_new):
        # the decoder is causal, so only the final position is projected; a
        # full ``b x T x V`` projection does not fit at V=250k
        logits = model.project(model.decode(ys, mem, src_pad)[:, -1])
        if legal is not None:
            logits = logits.masked_fill(~legal, float("-inf"))
        nxt = logits.argmax(-1, keepdim=True)
        nxt = torch.where(done[:, None], torch.full_like(nxt, tgt.pad_id), nxt)
        ys = torch.cat([ys, nxt], 1)
        done |= nxt.squeeze(1) == tgt.eos_id
        if bool(done.all()):
            break
    return [row[1:] for row in ys.tolist()]


def run_condition(name: str, tgt: Target, src, data: dict, args,
                  device: str) -> dict:
    print(f"\n=== condition {name} (vocab {tgt.vocab_size:,}) ===", flush=True)
    t_start = time.time()
    enc = prepared_splits(name, tgt, src, data, args)
    print("  encoded " + " ".join(f"{k}={len(enc[k])}" for k in enc)
          + f" ({time.time() - t_start:.0f}s)", flush=True)

    model = TinySeq2Seq(src.vocab_size, tgt.vocab_size, args.dim, args.layers,
                        args.heads, args.ctx, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_emb = model.src_emb.weight.numel() + model.tgt_emb.weight.numel()
    print(f"  params {n_params / 1e6:.2f}M "
          f"(embedding {n_emb / 1e6:.2f}M, rest {(n_params - n_emb) / 1e6:.2f}M)",
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98),
                            weight_decay=0.01)
    train = enc["train"]
    steps_per_epoch = max(1, math.ceil(len(train) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps_per_epoch * args.epochs,
        pct_start=0.15)
    chunk = loss_chunk(args.batch, tgt.vocab_size)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device == "cuda")
    print(f"  loss chunk {chunk} positions, fp16={args.fp16 and device == 'cuda'}",
          flush=True)

    dev_src = [s for s, _, _, _ in enc["dev"]]
    dev_ref = [km for _, _, _, km in enc["dev"]]
    best = {"chrF": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        tot_loss = tot_pos = 0
        t0 = time.time()
        for i in range(0, len(train), args.batch):
            bx = train[i:i + args.batch]
            s = pad_batch([p[0] for p in bx], src.pad_id, device)
            t = pad_batch([p[1] for p in bx], tgt.pad_id, device)
            inp, out = t[:, :-1], t[:, 1:]
            n_pos = (out != tgt.pad_id).sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=args.fp16 and device == "cuda"):
                mem = model.encode(s, s == src.pad_id)
                dec = model.decode(inp, mem, s == src.pad_id)
            # Chunking the projection bounds the *forward* peak, but a single
            # backward would still retain every chunk's logits, so the retained
            # total is batch x T x V whatever the chunk size is -- 6 GB at
            # V=250k.  Each chunk is therefore back-propagated on its own,
            # which leaves the gradient at ``dec``, and one second pass carries
            # it into the encoder and decoder.
            dec.retain_grad()
            loss = dec.new_zeros(())
            for k in range(0, dec.size(1), chunk):
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=args.fp16 and device == "cuda"):
                    lg = model.project(dec[:, k:k + chunk])
                    lc = F.cross_entropy(
                        lg.reshape(-1, lg.size(-1)),
                        out[:, k:k + chunk].reshape(-1),
                        ignore_index=tgt.pad_id, reduction="sum") / n_pos
                scaler.scale(lc).backward(retain_graph=True)
                loss = loss + lc.detach()
            torch.autograd.backward(dec, dec.grad)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss) * int(n_pos)
            tot_pos += int(n_pos)
        gen = generate_batches(model, enc["dev"], src, tgt, args, device)
        dev = chrf([t for _, t in gen], dev_ref)["score"]
        print(f"  epoch {epoch}/{args.epochs} loss={tot_loss / max(tot_pos, 1):.4f} "
              f"dev chrF={100 * dev:.2f} ({time.time() - t0:.0f}s)", flush=True)
        if dev > best["chrF"]:
            best = {"chrF": dev, "epoch": epoch,
                    "state": {k: v.detach().to("cpu")
                              for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    train_seconds = round(time.time() - t_start, 1)

    t0 = time.time()
    gen = generate_batches(model, enc["test"], src, tgt, args, device)
    gen_seconds = round(time.time() - t0, 1)
    hyp_ids = [i for i, _ in gen]
    hyps = [t for _, t in gen]
    refs = [km for _, _, _, km in enc["test"]]
    srcs = [en for _, _, en, _ in enc["test"]]

    emitted = [tgt.pieces([tgt.bos_id] + ids) for ids in hyp_ids]
    out_stats, out_codes = piece_scan(emitted)
    leg_stats, leg_codes, leg_words = legality_scan(hyps)
    tgt_stats, tgt_codes = piece_scan([tgt.pieces(ids)
                                       for _, ids, _, _ in enc["test"]])
    chrf_s = chrf_stats(hyps, refs)
    bleu_s = bleu_stats(hyps, refs)

    #: every interval resamples the same sentences with the same seed, so the
    #: conditions in a table are compared against a common set of draws
    def ci(stats, fn):
        return bootstrap_ci(stats, fn, args.bootstrap, args.bootstrap_seed)

    res = {
        "condition": name,
        "target_tokenizer": tgt.meta,
        "vocab_size": tgt.vocab_size,
        "params_total": n_params,
        "params_embedding": n_emb,
        "params_non_embedding": n_params - n_emb,
        "legality_masked_pieces": (int((~tgt.legal_ids).sum())
                                   if tgt.legal_ids is not None else None),
        "epochs_run": args.epochs,
        "best_epoch": best["epoch"],
        "dev_chrF": best["chrF"],
        "train_seconds": train_seconds,
        "generate_seconds": gen_seconds,
        "eval_pairs": len(refs),
        "target_piece_IFR": {**piece_legality(tgt_stats, tgt_codes),
                             "ci": ci(tgt_stats, piece_ifr_from_sums)},
        "output": {
            "chrF": {**chrf_from_stats(chrf_s),
                     "ci": ci(chrf_s, chrf_from_sums)},
            "atom_bleu": {**atom_bleu_from_stats(bleu_s),
                          "ci": ci(bleu_s, bleu_from_sums)},
            "legality": {**output_legality(leg_stats, leg_codes, leg_words),
                         "violation_rate_ci": ci(
                             leg_stats,
                             lambda s: s[:, 0] / max(s.shape[0], 1)),
                         "orphan_rate_ci": ci(
                             leg_stats,
                             lambda s: s[:, 1] / max(s.shape[0], 1))},
            "emitted_piece_IFR": piece_ifr_from_sums(
                out_stats.sum(axis=0)[None, :])[0].item(),
            "emitted_piece_IFR_ci": ci(out_stats, piece_ifr_from_sums),
            "emitted_khmer_pieces": int(out_stats[:, 1].sum()),
            "tokens_per_output": sum(len(i) for i in hyp_ids) / max(len(hyp_ids), 1),
            "atoms_per_output": sum(len(atom_tokens(h)) for h in hyps)
                                / max(len(hyps), 1),
        },
        "examples": [{"src": s, "ref": r, "hyp": h}
                     for s, r, h in list(zip(srcs, refs, hyps))[:6]],
    }
    o = res["output"]
    _c = o["chrF"]["ci"]
    _i = o["emitted_piece_IFR_ci"]
    print(f"  -> chrF={100 * o['chrF']['score']:.2f} "
          f"[{100 * _c.get('lo', float('nan')):.2f}, "
          f"{100 * _c.get('hi', float('nan')):.2f}] "
          f"atomBLEU={100 * o['atom_bleu']['bleu']:.2f} "
          f"viol={100 * o['legality']['violation_rate']:.2f}% "
          f"orphan={100 * o['legality']['orphan_rate']:.2f}% "
          f"pieceIFR={100 * o['emitted_piece_IFR']:.2f}% "
          f"[{100 * _i.get('lo', float('nan')):.2f}, "
          f"{100 * _i.get('hi', float('nan')):.2f}] "
          f"tok/out={o['tokens_per_output']:.1f} "
          f"(train {train_seconds}s, gen {gen_seconds}s)", flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def generate_batches(model, encoded, src, tgt: Target, args,
                     device: str) -> list[tuple[list[int], str]]:
    """Greedy decoding, batched by source length so ``max_new`` stays tight.

    Returns ``(ids, text)`` per example: the ids are needed to audit the pieces
    the model actually emitted, which is the point of the legality columns.
    """
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    out: list[tuple[list[int], str]] = [([], "")] * len(encoded)
    model.eval()
    for i in range(0, len(order), args.gen_batch):
        idx = order[i:i + args.gen_batch]
        s = pad_batch([encoded[j][0] for j in idx], src.pad_id, device)
        longest = max(len(encoded[j][1]) for j in idx)
        max_new = min(args.ctx - 1, int(longest * args.gen_length_factor) + 4)
        for j, ids in zip(idx, generate(model, s, src.pad_id, tgt, max_new, device)):
            ids = [x for x in ids if x != tgt.pad_id]
            if tgt.eos_id in ids:
                ids = ids[:ids.index(tgt.eos_id)]
            out[j] = (ids, tgt.decode(ids))
    return out


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--train-pairs", type=int, default=80000)
    ap.add_argument("--dev-pairs", type=int, default=2000)
    ap.add_argument("--test-pairs", type=int, default=2000)
    ap.add_argument("--tokenizer-pairs", type=int, default=100000,
                    help="pairs whose Khmer/English side the BPE models are "
                         "trained on, taken from the head of the training "
                         "split and so clamped to --train-pairs; never dev or "
                         "test")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--max-src", type=int, default=128)
    ap.add_argument("--max-tgt", type=int, default=192)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--gen-length-factor", type=float, default=1.5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="sentence resamples behind each confidence interval; "
                         "0 stores the point estimates only")
    ap.add_argument("--bootstrap-seed", type=int, default=20261029,
                    help="distinct from --seed on purpose: the intervals must "
                         "not share a stream with the training draw")
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--conditions", default=",".join(c[0] for c in CONDITIONS))
    ap.add_argument("--force", action="store_true",
                    help="retrain the BPE tokenizers and redo every condition "
                         "instead of reusing stored runs with a matching "
                         "fingerprint")
    ap.add_argument("--quick", action="store_true",
                    help="tiny run used to check the pipeline end to end")
    ap.add_argument("--out", default=None, metavar="PATH",
                    help="write the results here instead of "
                         "results/downstream.json; a seed repeat must not "
                         "overwrite the primary artefact")
    ap.add_argument("--encode-cache", default=None, metavar="DIR",
                    help="store and reuse the seed-independent encoded splits "
                         "here; off by default")
    args = ap.parse_args()
    if args.quick:
        # a flag passed on the command line wins over the tiny-run default
        base = ap.parse_args([])
        for k, v in {"train_pairs": 2000, "dev_pairs": 200, "test_pairs": 200,
                     "tokenizer_pairs": 20000, "epochs": 1, "batch": 32,
                     "gen_batch": 32}.items():
            if getattr(args, k) == getattr(base, k):
                setattr(args, k, v)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  torch={torch.__version__}", flush=True)

    want = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in want if c not in {x[0] for x in CONDITIONS}]
    if unknown:
        print(f"unknown condition(s) {unknown}", file=sys.stderr)
        return 2

    print("loading parallel data ...", flush=True)
    data = load_pairs(args.train_pairs, args.dev_pairs, args.test_pairs)
    print(f"  train={len(data['train'])} dev={len(data['dev'])} "
          f"test={len(data['test'])}", flush=True)
    stats = {k: {"pairs": len(v),
                 "en_chars": sum(len(a) for a, _ in v),
                 "km_chars": sum(len(b) for _, b in v)}
             for k, v in data.items()}

    print("training the tokenizers ...", flush=True)
    tok_pairs = data["train"][:args.tokenizer_pairs]
    en_path = ensure_bpe("nllb-en-ws-char", "ws-char",
                         [a for a, _ in tok_pairs], args.vocab_size, args.force)
    km_paths = {}
    for cfg in ("ws-char", "atom-g"):
        km_paths[cfg] = ensure_bpe(
            f"nllb-km-{cfg}", cfg, [b for _, b in tok_pairs],
            args.vocab_size, args.force)

    src = bpe_target("nllb-en", en_path)
    print(f"  source tokenizer: {src.vocab_size:,} entries, fixed for every "
          f"condition", flush=True)
    targets = build_targets(args.vocab_size)

    results: dict = {"args": vars(args), "data": stats, "source_tokenizer": {
        "path": os.path.relpath(en_path, ROOT).replace(os.sep, "/"),
        "vocab_size": src.vocab_size,
        "meta": src.meta}, "conditions": {}}

    # A full five-condition run takes hours, so a stored condition whose
    # configuration still matches is reused rather than retrained.  ``quick``
    # is excluded because it only rewrites the other values, and ``conditions``
    # because selecting a subset must not invalidate the rest.  The bootstrap
    # settings are *not* excluded: they change the intervals stored alongside
    # each point estimate, so a run made with different ones must not be reused.
    # ``out`` and ``encode_cache`` are excluded because they move artefacts
    # around without changing a single number in them.
    fingerprint = {k: v for k, v in vars(args).items()
                   if k not in ("conditions", "force", "quick", "out",
                                "encode_cache")}
    results["fingerprint"] = fingerprint
    out_path = args.out if os.path.isabs(args.out or "") else \
        os.path.join(ROOT, args.out) if args.out else OUT
    prior: dict = {}
    if os.path.exists(out_path) and not args.force:
        try:
            with open(out_path, encoding="utf-8") as fh:
                old = json.load(fh)
        except (json.JSONDecodeError, OSError):
            old = {}
        if old.get("fingerprint") == fingerprint:
            prior = old.get("conditions", {})

    def save() -> None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1, ensure_ascii=False)

    for name in want:
        if name in prior:
            print(f"\n=== condition {name}: reusing the stored run "
                  f"(--force to redo) ===", flush=True)
            results["conditions"][name] = prior[name]
            continue
        results["conditions"][name] = run_condition(
            name, targets[name], src, data, args, device)
        save()      # checkpoint, so an interrupted run resumes where it stopped

    save()          # also covers a run in which every condition was reused
    print(f"\nwrote {out_path}")
    print("\n" + "=" * 118)
    print(f"{'condition':14s} {'vocab':>8s} {'params':>9s} {'tgtIFR':>8s} "
          f"{'chrF':>7s} {'atBLEU':>7s} {'viol%':>7s} {'orph%':>7s} "
          f"{'pcIFR%':>7s} {'tok/out':>8s} {'ep':>3s}")
    print("-" * 118)
    for name, r in results["conditions"].items():
        o = r["output"]
        print(f"{name:14s} {r['vocab_size']:8,d} {r['params_total'] / 1e6:8.2f}M "
              f"{100 * r['target_piece_IFR']['IFR']:8.2f} "
              f"{100 * o['chrF']['score']:7.2f} "
              f"{100 * o['atom_bleu']['bleu']:7.2f} "
              f"{100 * o['legality']['violation_rate']:7.2f} "
              f"{100 * o['legality']['orphan_rate']:7.2f} "
              f"{100 * o['emitted_piece_IFR']:7.2f} "
              f"{o['tokens_per_output']:8.2f} {r['best_epoch']:3d}")
    print("=" * 118)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
