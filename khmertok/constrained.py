"""Atom-Constrained Decoding: repairing a frozen SentencePiece tokenizer.

Re-training a production tokenizer is rarely an option -- the embedding matrix
of every downstream model is tied to it.  This module changes only the
*segmentation search*: given any SentencePiece unigram model it returns a
high-scoring segmentation that avoids, as far as the vocabulary allows, pieces
that cut an orthographic atom apart or that are not renderable on their own.

The search is a Viterbi pass over a character lattice.  Every substring of the
input that is a vocabulary piece becomes an edge, and the edge cost is

    -log P(piece)  +  lam_boundary * [the edge does not start/end on an atom boundary]
                   +  lam_illegal  * [the piece is not renderable on its own]

With both penalties large the decoder reproduces the unconstrained SentencePiece
segmentation whenever that segmentation is already atom-aligned, and otherwise
picks the least damaging alternative.  Residual damage is reported per sentence
(``forced_splits``, ``illegal_pieces``) so the limit of what a *search* change
can achieve on a *frozen vocabulary* is measurable rather than assumed -- a
central empirical point of the paper.

An orthographic atom is indivisible: any split inside one leaves either a
dangling coeng on the left or an orphan mark on the right.  If the vocabulary
contains no piece covering a given atom, illegal output is therefore
unavoidable, and no decoding strategy can remove it.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from . import orthography as O
from .bpe import METASPACE, is_space as _is_space, whitespace_runs

LARGE = 1e9


def _is_illegal(piece: str) -> bool:
    """True when a Khmer-bearing piece cannot be rendered on its own."""
    body = piece.replace(METASPACE, "")
    if not O.contains_khmer(body):
        return False
    return bool(O.violations(piece, tier2=False))


@dataclass
class ConstrainedEncoding:
    ids: list[int]
    tokens: list[str]
    spans: list[tuple[int, int]]
    #: edges whose endpoints are not atom boundaries
    forced_splits: int = 0
    #: emitted pieces that are not renderable on their own
    illegal_pieces: int = 0


class AtomConstrainedDecoder:
    """Wrap a SentencePiece model so its output avoids illegal fragments.

    Parameters
    ----------
    sp
        A loaded ``sentencepiece.SentencePieceProcessor``.
    granularity
        ``"grapheme"`` or ``"syllable"`` atoms.
    repair
        Use the repaired atom segmentation, which guarantees that no atom ends
        in a dangling coeng -- the case raw UAX #29 gets wrong on the common
        misplaced-coeng typo.
    lam_boundary
        Penalty in nats for an edge that does not start and end on an atom
        boundary.
    lam_illegal
        Penalty in nats for emitting a piece that is not renderable standalone.
    """

    def __init__(self, sp, granularity: str = "grapheme", repair: bool = True,
                 lam_boundary: float = 20.0, lam_illegal: float = 200.0):
        self.sp = sp
        self.granularity = granularity
        self.repair = repair
        self.lam_boundary = lam_boundary
        self.lam_illegal = lam_illegal
        self.name = f"acd-{granularity[:1]}{'-rep' if repair else '-norep'}"
        self._unk_id = sp.PieceToId("<unk>")
        size = sp.GetPieceSize()
        # GetScore is a C++ round-trip per call; caching it as a list makes the
        # lattice search roughly an order of magnitude faster.
        self._scores = [sp.GetScore(i) for i in range(size)]
        self._max_len = self._khmer_max_piece_len(size)
        self._cache = lru_cache(maxsize=1 << 18)(self._segment_uncached)

    def _khmer_max_piece_len(self, size: int) -> int:
        """Longest vocabulary piece that can start inside a Khmer run."""
        best = 1
        for i in range(size):
            p = self.sp.IdToPiece(i)
            if O.contains_khmer(p.replace(METASPACE, "")):
                best = max(best, len(p))
        return min(best, 64)

    # ------------------------------------------------------------------
    def in_vocab(self, piece: str) -> bool:
        return self.sp.PieceToId(piece) != self._unk_id

    def piece_id(self, piece: str) -> int:
        return self.sp.PieceToId(piece)

    def _boundaries(self, text: str) -> set[int]:
        spans = (O.repair_atoms(text, self.granularity) if self.repair
                 else O.atom_spans(text, self.granularity))
        b = {0, len(text)}
        for s, e in spans:
            b.add(s)
            b.add(e)
        return b

    # ------------------------------------------------------------------
    def _segment_uncached(self, s: str) -> tuple[tuple[str, ...], int, int]:
        n = len(s)
        bounds = self._boundaries(s)

        # edges[a] = list of (b, piece_id, cost, piece)
        edges: dict[int, list[tuple[int, int, float, str]]] = {}
        limit = min(self._max_len, n)
        for a in range(n):
            out: list[tuple[int, int, float, str]] = []
            hi = min(n, a + limit)
            for b in range(a + 1, hi + 1):
                piece = s[a:b]
                pid = self.piece_id(piece)
                if pid == self._unk_id:
                    continue
                cost = -self._scores[pid]
                if a not in bounds or b not in bounds:
                    cost += self.lam_boundary
                if _is_illegal(piece):
                    cost += self.lam_illegal
                out.append((b, pid, cost, piece))
            if out:
                edges[a] = out

        dist = [LARGE] * (n + 1)
        back: list[tuple[int, str] | None] = [None] * (n + 1)
        dist[0] = 0.0
        for a in range(n):
            if dist[a] >= LARGE:
                continue
            base = dist[a]
            for b, _pid, cost, piece in edges.get(a, ()):
                nd = base + cost
                if nd < dist[b]:
                    dist[b] = nd
                    back[b] = (a, piece)

        if back[n] is None:
            return self._greedy_cover(s, bounds)

        pieces: list[str] = []
        pos = n
        while pos != 0:
            prev, piece = back[pos]
            pieces.append(piece)
            pos = prev
        pieces.reverse()

        forced = 0
        illegal = 0
        off = 0
        for p in pieces:
            nxt = off + len(p)
            if off not in bounds or nxt not in bounds:
                forced += 1
            if _is_illegal(p):
                illegal += 1
            off = nxt
        return tuple(pieces), forced, illegal

    def _greedy_cover(self, s: str, bounds: set[int]) -> tuple[tuple[str, ...], int, int]:
        """Character-level fallback for regions no vocabulary piece reaches."""
        pieces: list[str] = []
        forced = illegal = 0
        for i, ch in enumerate(s):
            pieces.append(ch)
            if i not in bounds or (i + 1) not in bounds:
                forced += 1
            if _is_illegal(ch):
                illegal += 1
        return tuple(pieces), forced, illegal

    def _segment(self, s: str) -> tuple[tuple[str, ...], int, int]:
        return self._cache(s)

    # ------------------------------------------------------------------
    def encode(self, text: str) -> ConstrainedEncoding:
        ids: list[int] = []
        toks: list[str] = []
        spans: list[tuple[int, int]] = []
        forced_total = illegal_total = 0
        for s, e in whitespace_runs(text):
            marked = METASPACE + text[s:e]
            pieces, forced, illegal = self._segment(marked)
            forced_total += forced
            illegal_total += illegal
            pos = s
            for p in pieces:
                body = p[1:] if p.startswith(METASPACE) else p
                end = pos + len(body)
                ids.append(self.piece_id(p))
                toks.append(p)
                spans.append((pos, min(end, e)))
                pos = end
        return ConstrainedEncoding(ids, toks, spans, forced_total, illegal_total)


def _byte_char_map(text: str) -> dict[int, int]:
    """Map every UTF-8 byte index that starts a code point to its char index."""
    m: dict[int, int] = {}
    byte_pos = 0
    for char_pos, ch in enumerate(text):
        m[byte_pos] = char_pos
        byte_pos += len(ch.encode("utf-8"))
    m[byte_pos] = len(text)
    return m


class VanillaSentencePiece:
    """Unconstrained reference wrapper exposing the same span-reporting API.

    SentencePiece reports piece offsets in *bytes*; they are translated to
    character offsets here so that all tokenizers are measured on the same
    coordinate system.
    """

    def __init__(self, sp, name: str = "sp-vanilla"):
        self.sp = sp
        self.name = name
        self._unk_id = sp.PieceToId("<unk>")

    def encode(self, text: str) -> ConstrainedEncoding:
        proto = self.sp.Encode(text, out_type="proto")
        byte_to_char = _byte_char_map(text)
        ids, tokens, spans = [], [], []
        illegal = 0
        for c in proto.pieces:
            a = byte_to_char.get(c.begin)
            b = byte_to_char.get(c.end)
            if a is None or b is None or b <= a:
                continue
            # A raw SentencePiece model keeps the space inside the piece and
            # inside its span, whereas Metaspace(split=True) -- the convention
            # every other tokenizer here follows -- marks word separation with
            # ``▁`` and leaves the space uncovered.  Trim the leading space so
            # all tokenizers are measured on one coordinate system.
            surface = c.surface
            while surface[:1] in (" ", METASPACE) and a < b and _is_space(text[a]):
                surface = surface[1:]
                a += 1
            if not surface:
                continue
            ids.append(c.id)
            tokens.append(surface)
            spans.append((a, b))
            if _is_illegal(surface):
                illegal += 1
        return ConstrainedEncoding(ids, tokens, spans, 0, illegal)
