"""Pretokenisation and byte-pair encoding over orthographic atoms.

Two pretokenisation strategies are provided so the effect of the *base unit* can
be isolated while everything else is held constant:

``WhitespaceCharPretokenizer``
    Splits on whitespace and reduces each pretoken to individual characters.
    This reproduces what SentencePiece does for Khmer inside XLM-R and serves as
    the controlled baseline.

``AtomPretokenizer``
    Splits on whitespace, then reduces each pretoken to orthographic atoms.
    Because every base unit is a whole atom, no merge can ever produce a token
    that cuts an atom in half: cluster legality holds by construction.

Both feed the same BPE implementation, the same corpus and the same target
vocabulary size, so any difference in the measurements is attributable to the
base unit alone.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from . import orthography as O

METASPACE = "\u2581"

SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>", "<mask>"]


# --------------------------------------------------------------------------
# Pretokenisation
# --------------------------------------------------------------------------
@dataclass
class Pretoken:
    """A whitespace-delimited run with its unit decomposition and spans."""
    start: int
    end: int
    units: list[str]
    unit_spans: list[tuple[int, int]]


def _is_space(ch: str) -> bool:
    """Whitespace that Metaspace absorbs.

    Khmer punctuation (U+17D4..U+17DB) is deliberately *not* a delimiter here:
    dropping it would make tokenization lossy, so it stays inside the run and is
    encoded as an ordinary atom.
    """
    return ch in _SPACE_CHARS


is_space = _is_space


_SPACE_CHARS = frozenset(
    {" ", "\t", "\n", "\r", "\u00a0",
     chr(O.ZWSP), chr(O.ZWNJ), chr(O.ZWJ)}
)


def whitespace_runs(text: str) -> list[tuple[int, int]]:
    """Maximal runs of non-space characters as ``(start, end)`` spans."""
    runs: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        if _is_space(text[i]):
            i += 1
            continue
        j = i
        while j < n and not _is_space(text[j]):
            j += 1
        runs.append((i, j))
        i = j
    return runs


def tiling_is_exact(spans, text: str) -> bool:
    """Check the span invariant every tokenizer in this project must satisfy.

    Word separation is carried by a boundary marker rather than by a token, so
    whitespace characters are covered by no span.  The invariant is therefore
    that the spans cover *exactly* the non-whitespace characters of ``text``, in
    order and without overlap.  This holds for Metaspace-based SentencePiece
    tokenizers, for the Hugging Face equivalents and for the encoders here, and
    it is what makes the comparison lossless.
    """
    expected: set[int] = set()
    for a, b in whitespace_runs(text):
        expected.update(range(a, b))
    seen: set[int] = set()
    prev_end = -1
    for a, b in spans:
        if b <= a or a < prev_end:
            return False
        for k in range(a, b):
            if k in seen:
                return False
            seen.add(k)
        prev_end = b
    return seen == expected


class WhitespaceCharPretokenizer:
    """Baseline: single characters as base units (SentencePiece-equivalent)."""

    name = "ws-char"

    def __call__(self, text: str) -> list[Pretoken]:
        out: list[Pretoken] = []
        for s, e in whitespace_runs(text):
            units = list(text[s:e])
            spans = [(s + k, s + k + 1) for k in range(len(units))]
            units[0] = METASPACE + units[0]
            out.append(Pretoken(s, e, units, spans))
        return out


class AtomPretokenizer:
    """Proposed: orthographic atoms as base units.

    Parameters
    ----------
    granularity
        ``"grapheme"`` for UAX #29-equivalent atoms, ``"syllable"`` for atoms
        that additionally absorb coda consonants.
    repair
        When true, :func:`orthography.repair_atoms` is used so that no emitted
        unit ends in a dangling coeng or begins with an orphan mark -- the case
        UAX #29 itself gets wrong on misplaced-coeng input.
    """

    def __init__(self, granularity: str = "grapheme", repair: bool = True):
        if granularity not in ("grapheme", "syllable"):
            raise ValueError(f"unknown granularity {granularity!r}")
        self.granularity = granularity
        self.repair = repair
        self.name = f"atom-{granularity[:1]}{'-rep' if repair else '-norep'}"

    def __call__(self, text: str) -> list[Pretoken]:
        out: list[Pretoken] = []
        for s, e in whitespace_runs(text):
            run = text[s:e]
            if self.repair:
                rel = O.repair_atoms(run, self.granularity)
            else:
                rel = O.atom_spans(run, self.granularity)
            if not rel:
                continue
            units = [run[a:b] for a, b in rel]
            units[0] = METASPACE + units[0]
            out.append(Pretoken(s, e, units, [(s + a, s + b) for a, b in rel]))
        return out


# --------------------------------------------------------------------------
# BPE training
# --------------------------------------------------------------------------
def train_bpe(sequences: list[tuple[str, ...]], vocab_size: int,
              min_freq: int = 2, verbose: bool = False) -> list[tuple[str, str]]:
    """Learn BPE merges over unit sequences.

    Sequences are deduplicated and weighted by multiplicity, which keeps memory
    bounded by the number of *distinct* pretokens rather than the corpus size.
    """
    uniq = Counter(sequences)
    items = list(uniq.items())
    words = [list(s) for s, _ in items]
    freqs = [f for _, f in items]

    base_units = {u for s, _ in items for u in s}
    budget = vocab_size - len(SPECIAL_TOKENS) - len(base_units)
    if budget <= 0:
        raise ValueError(
            f"vocab_size={vocab_size} cannot hold {len(base_units)} base units "
            f"plus {len(SPECIAL_TOKENS)} special tokens"
        )

    pair_counts: Counter = Counter()
    pair_words: dict[tuple[str, str], set[int]] = defaultdict(set)
    for i, (s, f) in enumerate(items):
        for a, b in zip(s, s[1:]):
            pair_counts[(a, b)] += f
            pair_words[(a, b)].add(i)

    def drop(pair: tuple[str, str], f: int) -> None:
        c = pair_counts.get(pair)
        if c is None:
            return
        c -= f
        if c <= 0:
            pair_counts.pop(pair, None)
            pair_words.pop(pair, None)
        else:
            pair_counts[pair] = c

    def add(pair: tuple[str, str], f: int, i: int) -> None:
        pair_counts[pair] = pair_counts.get(pair, 0) + f
        pair_words[pair].add(i)

    merges: list[tuple[str, str]] = []
    while len(merges) < budget and pair_counts:
        (a, b), freq = pair_counts.most_common(1)[0]
        if freq < min_freq:
            break
        merges.append((a, b))
        new = a + b
        for i in list(pair_words.get((a, b), ())):
            w = words[i]
            f = freqs[i]
            j = 0
            while j < len(w) - 1:
                if w[j] == a and w[j + 1] == b:
                    if j > 0:
                        drop((w[j - 1], a), f)
                    if j + 2 < len(w):
                        drop((b, w[j + 2]), f)
                    w[j:j + 2] = [new]
                    if j > 0:
                        add((w[j - 1], new), f, i)
                    if j + 1 < len(w):
                        add((new, w[j + 1]), f, i)
                j += 1
        pair_counts.pop((a, b), None)
        pair_words.pop((a, b), None)
        if verbose and len(merges) % 2000 == 0:
            print(f"  merge {len(merges)}/{budget}", flush=True)
    return merges


def build_vocab(sequences: list[tuple[str, ...]],
                merges: list[tuple[str, str]]) -> dict[str, int]:
    """Vocabulary = special tokens, then base units, then merged units."""
    vocab: dict[str, int] = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
    for u in sorted({u for seq in sequences for u in seq}):
        vocab[u] = len(vocab)
    for a, b in merges:
        m = a + b
        if m not in vocab:
            vocab[m] = len(vocab)
    return vocab


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------
@dataclass
class Encoding:
    ids: list[int]
    tokens: list[str]
    spans: list[tuple[int, int]]


class BPEEncoder:
    """Deterministic lowest-rank-first BPE encoder with span tracking."""

    def __init__(self, vocab: dict[str, int], merges: list[tuple[str, str]],
                 pretokenizer):
        self.vocab = vocab
        self.merges = merges
        self.pretokenizer = pretokenizer
        self.unk = vocab["<unk>"]
        self.rank = {a + b: i for i, (a, b) in enumerate(merges)}

    @lru_cache(maxsize=1 << 20)
    def _apply(self, units: tuple[str, ...]) -> tuple[str, ...]:
        if len(units) < 2:
            return units
        w = list(units)
        while True:
            best_i, best_r = -1, None
            for i in range(len(w) - 1):
                r = self.rank.get(w[i] + w[i + 1])
                if r is not None and (best_r is None or r < best_r):
                    best_i, best_r = i, r
            if best_i < 0:
                return tuple(w)
            w[best_i:best_i + 2] = [w[best_i] + w[best_i + 1]]

    def encode(self, text: str) -> Encoding:
        ids: list[int] = []
        toks: list[str] = []
        spans: list[tuple[int, int]] = []
        for p in self.pretokenizer(text):
            merged = self._apply(tuple(p.units))
            pos = p.start
            for t in merged:
                # METASPACE stands for the preceding whitespace, which lies
                # outside the pretoken span, so it contributes no characters.
                body = t[1:] if t.startswith(METASPACE) else t
                end = pos + len(body)
                ids.append(self.vocab.get(t, self.unk))
                toks.append(t)
                spans.append((pos, end))
                pos = end
        return Encoding(ids, toks, spans)

    def decode(self, ids: list[int]) -> str:
        inv = {i: t for t, i in self.vocab.items()}
        out = "".join(inv.get(i, "") for i in ids)
        return out.replace(METASPACE, " ").strip()


# --------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------
def make_pretokenizer(name: str):
    """Rebuild a pretokenizer from its serialised ``name`` field."""
    if name == "ws-char":
        return WhitespaceCharPretokenizer()
    if name.startswith("atom-"):
        granularity = "grapheme" if name[5] == "g" else "syllable"
        return AtomPretokenizer(granularity, repair=name.endswith("-rep"))
    raise ValueError(f"unknown pretokenizer {name!r}")


def load_encoder(path: str) -> BPEEncoder:
    """Load a model written by ``scripts/02_train_tokenizers.py``."""
    import json
    with open(path, encoding="utf-8") as fh:
        rec = json.load(fh)
    pt = make_pretokenizer(rec["pretokenizer"])
    merges = [tuple(m) for m in rec["merge_list"]]
    enc = BPEEncoder(rec["vocab"], merges, pt)
    enc.meta = rec
    return enc
