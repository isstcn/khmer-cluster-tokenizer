"""Experiment 4 -- does orthographic legality help a language model?

Perplexity is not comparable across tokenizations because a token does not carry
the same amount of text in each.  Every configuration is therefore reported in
**bits per character** and **bits per byte** on the same held-out test text,
which is tokenization-agnostic.

All models share one architecture and one vocabulary size, so the embedding
matrix -- the part of the parameter budget that depends on the tokenizer -- is
identical across conditions.  Only the base unit differs.

Usage
-----
    python scripts/04_lm.py --vocab-size 32000 --epochs 6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import data, metrics as M  # noqa: E402
from khmertok.bpe import load_encoder  # noqa: E402

WIKI = os.environ.get("WIKI_JSONL", os.path.join(ROOT, "data", "articles.jsonl"))
MODEL_DIR = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "results", "lm.json")


# --------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.ln2(x)))


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int, d: int = 384, layers: int = 4,
                 heads: int = 6, ctx: int = 512, dropout: float = 0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok.weight          # tied embeddings
        self.ctx = ctx

    def forward(self, idx, targets=None):
        t, n = idx.shape
        pos = torch.arange(n, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        mask = torch.triu(torch.full((n, n), float("-inf"), device=idx.device), 1)
        for b in self.blocks:
            x = b(x, mask)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
            reduction="sum")
        return logits, loss


def pack(ids: list[int], ctx: int) -> torch.Tensor:
    """Concatenate a token stream and cut it into non-overlapping blocks."""
    usable = (len(ids) // ctx) * ctx
    return torch.tensor(ids[:usable], dtype=torch.long).view(-1, ctx)


def evaluate(model, blocks, device, batch: int = 16) -> tuple[np.ndarray, int]:
    """Cross-entropy in nats of every predicted position, in block order.

    The point estimate only needs the total, but a sentence-level bootstrap has
    to resample units, so the loss is returned per position and attributed to
    the sentence that owns each predicted token by :func:`sentence_nats`.
    """
    model.eval()
    per_pos: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(blocks), batch):
            xb = blocks[i:i + batch].to(device)
            inp, tgt = xb[:, :-1], xb[:, 1:]
            logits, _ = model(inp, tgt)
            logp = F.log_softmax(logits.float(), dim=-1)
            per_pos.append(-logp.gather(-1, tgt[..., None]).squeeze(-1)
                           .reshape(-1).cpu())
    model.train()
    out = (torch.cat(per_pos).numpy().astype(np.float64) if per_pos
           else np.zeros(0, dtype=np.float64))
    return out, out.size


def sentence_nats(per_pos: np.ndarray, token_lens: list[int],
                  ctx: int) -> np.ndarray:
    """Attribute per-position nats to the sentence each predicted token is in.

    ``pack`` cuts the concatenated stream into non-overlapping ``ctx`` windows,
    so position ``j`` of block ``b`` predicts global token ``b*ctx + j + 1``;
    that mapping is what makes the attributed total equal the corpus total.  A
    position that crosses a sentence boundary is charged to the sentence being
    predicted, which is also how the corpus figure charges it.
    """
    owner = np.repeat(np.arange(len(token_lens)), token_lens)
    pos = np.arange(len(per_pos))
    idx = (pos // (ctx - 1)) * ctx + pos % (ctx - 1) + 1
    out = np.zeros(len(token_lens), dtype=np.float64)
    np.add.at(out, owner[idx], per_pos)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--configs", default="ws-char,atom-g")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="sentence resamples behind each confidence interval; "
                         "0 stores the point estimates only")
    ap.add_argument("--bootstrap-seed", type=int, default=20261029,
                    help="distinct from --seed on purpose: the intervals must "
                         "not share a stream with the training draw")
    ap.add_argument("--max-train-sentences", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}", flush=True)

    split = data.load_khmer_wiki(WIKI)
    train_s = split.train[:args.max_train_sentences] if args.max_train_sentences \
        else split.train
    test_s = split.test
    test_chars = sum(len(s) for s in test_s)
    test_bytes = sum(len(s.encode("utf-8")) for s in test_s)
    sent_chars = np.array([len(s) for s in test_s], dtype=np.float64)
    sent_bytes = np.array([len(s.encode("utf-8")) for s in test_s],
                          dtype=np.float64)
    print(f"train sentences={len(train_s)}  test sentences={len(test_s)} "
          f"test chars={test_chars} test bytes={test_bytes}", flush=True)

    results: dict = {"args": vars(args), "test_chars": test_chars,
                     "test_bytes": test_bytes, "runs": {}}

    for cfg in [c.strip() for c in args.configs.split(",") if c.strip()]:
        path = os.path.join(MODEL_DIR, f"{cfg}__v{args.vocab_size}.json")
        if not os.path.exists(path):
            print(f"[skip] {path} missing", flush=True)
            continue
        enc = load_encoder(path)
        vocab_size = len(enc.vocab)

        train_ids: list[int] = []
        for s in train_s:
            train_ids.extend(enc.encode(s).ids)
        test_ids: list[int] = []
        test_lens: list[int] = []
        for s in test_s:
            ids = enc.encode(s).ids
            test_ids.extend(ids)
            test_lens.append(len(ids))

        train_blocks = pack(train_ids, args.ctx)
        test_blocks = pack(test_ids, args.ctx)
        print(f"\n[{cfg}] vocab={vocab_size} train_tokens={len(train_ids)} "
              f"test_tokens={len(test_ids)} "
              f"fertility={len(test_ids) / test_chars:.4f} tok/char", flush=True)

        model = TinyLM(vocab_size, args.dim, args.layers, args.heads,
                       args.ctx).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_nonemb = n_params - model.tok.weight.numel()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                betas=(0.9, 0.95), weight_decay=0.01)
        steps_per_epoch = math.ceil(len(train_blocks) / args.batch)
        total_steps = steps_per_epoch * args.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)

        t0 = time.time()
        model.train()
        order = torch.randperm(len(train_blocks))
        step = 0
        for ep in range(args.epochs):
            ep_loss = ep_n = 0
            for i in range(0, len(train_blocks), args.batch):
                xb = train_blocks[order[i:i + args.batch]].to(device)
                inp, tgt = xb[:, :-1], xb[:, 1:]
                _, loss = model(inp, tgt)
                cnt = tgt.numel()
                (loss / cnt).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                ep_loss += float(loss)
                ep_n += cnt
                step += 1
            print(f"  epoch {ep + 1}/{args.epochs} train_nats_per_token="
                  f"{ep_loss / max(ep_n, 1):.4f} ({time.time() - t0:.0f}s)",
                  flush=True)

        per_pos, n_pred = evaluate(model, test_blocks, device, args.batch)
        nats = float(per_pos.sum())
        seconds = round(time.time() - t0, 1)
        bpc = M.bits_per_char(nats, test_chars)
        bpb = nats / math.log(2.0) / max(test_bytes, 1)
        ppl_token = math.exp(nats / max(n_pred, 1))

        # One row per held-out sentence: nats, characters, bytes.  Both reported
        # figures are ratios of corpus totals, so the bootstrap resamples rows
        # and re-derives the ratio instead of averaging per-sentence scores.
        sent = np.column_stack(
            [sentence_nats(per_pos, test_lens, args.ctx), sent_chars, sent_bytes])
        ln2 = math.log(2.0)
        bpc_ci = M.bootstrap_ci(
            sent, lambda s: s[:, 0] / ln2 / np.maximum(s[:, 1], 1),
            args.bootstrap, args.bootstrap_seed)
        bpb_ci = M.bootstrap_ci(
            sent, lambda s: s[:, 0] / ln2 / np.maximum(s[:, 2], 1),
            args.bootstrap, args.bootstrap_seed)

        rec = {
            "vocab_size": vocab_size,
            "params_total": n_params,
            "params_non_embedding": n_nonemb,
            "train_tokens": len(train_ids),
            "test_tokens": len(test_ids),
            "fertility_tokens_per_char": len(test_ids) / test_chars,
            "test_predicted_positions": n_pred,
            "test_total_nats": nats,
            "bits_per_char": bpc,
            "bits_per_char_ci": bpc_ci,
            "bits_per_byte": bpb,
            "bits_per_byte_ci": bpb_ci,
            "perplexity_per_token": ppl_token,
            "train_seconds": seconds,
        }
        results["runs"][cfg] = rec
        iv = f" [{bpc_ci['lo']:.4f}, {bpc_ci['hi']:.4f}]" if bpc_ci else ""
        print(f"  -> bits/char={bpc:.4f}{iv} "
              f"bits/byte={bpb:.4f} ppl/token={ppl_token:.2f} "
              f"params={n_params / 1e6:.2f}M ({seconds}s)", flush=True)

        del model, opt, train_blocks, test_blocks
        if device == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, ensure_ascii=False)
    print(f"\nwrote {OUT}")

    print("\n" + "=" * 88)
    print(f"{'config':12s} {'vocab':>7s} {'params':>9s} {'tok/char':>9s} "
          f"{'bits/char':>10s} {'bits/byte':>10s} {'ppl/tok':>9s}")
    print("-" * 88)
    for cfg, r in results["runs"].items():
        print(f"{cfg:12s} {r['vocab_size']:7d} {r['params_total'] / 1e6:8.2f}M "
              f"{r['fertility_tokens_per_char']:9.4f} {r['bits_per_char']:10.4f} "
              f"{r['bits_per_byte']:10.4f} {r['perplexity_per_token']:9.2f}")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
