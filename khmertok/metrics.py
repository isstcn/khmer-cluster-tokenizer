"""Tokenisation-quality metrics for scripts without inter-word spaces.

The three orthographic metrics introduced here are the diagnostic core of the
paper.  They are computed from character offsets, so any tokenizer that can
report offsets can be measured, including closed ones.

``CBA``  Cluster Boundary Alignment
    Fraction of *interior* token boundaries that land on an orthographic atom
    boundary.  1.0 means the tokenizer never cuts inside a renderable unit.

``SAR``  Split Atom Rate
    Fraction of orthographic atoms that are cut by at least one token
    boundary.  This is the atom-centric view of the same phenomenon and is
    independent of how long the tokens happen to be.

``IFR``  Illegal Fragment Rate
    Fraction of tokens that contain script characters and are not renderable on
    their own (orphan coeng, orphan dependent mark, dangling coeng, ...).

Two coverage counters accompany them.  ``UNK`` rate is essential because some
multilingual vocabularies hold no Khmer entries at all: such a tokenizer maps a
whole sentence to a single unknown token, which superficially looks like perfect
efficiency.  Forced-split rate applies only to the constrained decoder.

The accumulator is script-parameterised: pass any profile from
``khmertok.abugida`` as ``ortho`` and the same three metrics are computed for
that script.  The default is the Khmer module, so the paper's main results use
exactly the code path they have always used.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from . import orthography as O
from .bpe import METASPACE, tiling_is_exact

#: WordPiece continuation marker.  Like ``METASPACE`` it encodes a token
#: boundary, not a character of the source text.
WORDPIECE = "##"


def strip_markers(piece: str) -> str:
    """Remove boundary markers so the result is the text the piece encodes.

    Legality is a property of rendered text, and a marker is never rendered:
    WordPiece writes a lone Thai dependent vowel as ``##\u0e32``, whose first
    character is ``#``.  Without stripping, such an entry looks legal.
    """
    return piece.replace(METASPACE, "").removeprefix(WORDPIECE)


@dataclass
class TokSpan:
    """One token with its character span in the source text.

    ``token`` is *always* exactly ``text[start:end]``.  ``piece`` is the
    vocabulary entry that produced it, which for SentencePiece-style models
    carries a word-boundary marker (``▁``) that occupies no characters of the
    source.  Keeping the two apart makes the span invariant checkable and stops
    the marker from leaking into length and legality statistics.

    ``is_unk`` marks a span the tokenizer could not represent at all.  A
    unigram model reports the *source substring* as the text of an unknown
    piece, so without this flag a coverage failure would be scored as a
    fragmentation failure: XLM-R emits one ``<unk>`` spanning a whole Tibetan
    syllable, and that span begins with a combining mark.  Unknown pieces are
    counted in ``unk_rate`` and in token totals, and excluded from legality.
    """
    token: str
    start: int
    end: int
    piece: str = ""
    is_unk: bool = False

    def __post_init__(self) -> None:
        if not self.piece:
            self.piece = self.token


@dataclass
class MetricAccumulator:
    """Running totals so a whole corpus can be scored in one pass."""
    n_sentences: int = 0
    n_chars: int = 0
    n_script_chars: int = 0
    n_bytes: int = 0
    n_tokens: int = 0
    n_script_tokens: int = 0
    n_boundaries: int = 0
    n_aligned_boundaries: int = 0
    n_atoms: int = 0
    n_split_atoms: int = 0
    n_illegal_tokens: int = 0
    n_orphan_tokens: int = 0
    n_unk: int = 0
    n_unk_script_chars: int = 0
    n_forced_splits: int = 0
    violation_counts: Counter = field(default_factory=Counter)
    token_len_hist: Counter = field(default_factory=Counter)
    n_tokens_no_offset: int = 0
    n_tiling_failures: int = 0
    n_span_text_mismatch: int = 0
    #: module or ScriptProfile providing atom_spans / violations for the script
    ortho: object = O

    def add(self, text: str, spans: list[TokSpan],
            granularity: str = "grapheme",
            n_unk: int = 0, n_forced: int = 0) -> None:
        atoms = self.ortho.atom_spans(text, granularity)
        atom_bounds = {a for a, _ in atoms} | {b for _, b in atoms}

        self.n_sentences += 1
        self.n_chars += len(text)
        self.n_script_chars += self.ortho.script_char_count(text)
        self.n_bytes += len(text.encode("utf-8"))
        self.n_tokens += len(spans)
        self.n_unk += n_unk
        self.n_forced_splits += n_forced

        # --- span invariant: every tokenizer must tile the non-whitespace
        # characters exactly, otherwise the comparison is not lossless -------
        if not tiling_is_exact([(s.start, s.end) for s in spans], text):
            self.n_tiling_failures += 1
        elif any(text[s.start:s.end] != s.token for s in spans):
            self.n_span_text_mismatch += 1

        # --- token boundaries vs atom boundaries -------------------------
        # interior boundaries only: the start of the first token and the end of
        # the last token are trivially aligned and would inflate CBA.
        cuts: set[int] = set()
        for i, s in enumerate(spans):
            # ``s.token`` is the source span and so carries no boundary marker;
            # scoring ``s.piece`` would let WordPiece's "##" hide an orphan mark.
            body = s.token
            if s.is_unk:
                self.n_unk_script_chars += self.ortho.script_char_count(body)
            elif self.ortho.contains_script(body):
                self.n_script_tokens += 1
                self.token_len_hist[len(body)] += 1
                vs = self.ortho.violations(body, tier2=False)
                if vs:
                    self.n_illegal_tokens += 1
                    if any(v.code in O.ORPHAN_CODES for v in vs):
                        self.n_orphan_tokens += 1
                    for v in vs:
                        self.violation_counts[v.code] += 1
            if i > 0:
                cuts.add(s.start)
        self.n_boundaries += len(cuts)
        self.n_aligned_boundaries += len(cuts & atom_bounds)

        # --- atoms split by a token boundary ------------------------------
        self.n_atoms += len(atoms)
        for a, b in atoms:
            if any(a < c < b for c in cuts):
                self.n_split_atoms += 1

    def result(self) -> dict:
        tok = max(self.n_tokens, 1)
        script_tok = max(self.n_script_tokens, 1)
        bnd = max(self.n_boundaries, 1)
        atoms = max(self.n_atoms, 1)
        return {
            "sentences": self.n_sentences,
            "chars": self.n_chars,
            "script_chars": self.n_script_chars,
            "bytes": self.n_bytes,
            "tokens": self.n_tokens,
            "script_tokens": self.n_script_tokens,
            # --- orthographic metrics ---
            "CBA": self.n_aligned_boundaries / bnd,
            "SAR": self.n_split_atoms / atoms,
            "IFR": self.n_illegal_tokens / script_tok,
            "IFR_orphan": self.n_orphan_tokens / script_tok,
            # --- coverage ---
            "unk_rate": self.n_unk / tok,
            "unk_tokens": self.n_unk,
            "unk_script_chars": self.n_unk_script_chars,
            "unk_script_char_share": self.n_unk_script_chars / max(self.n_script_chars, 1),
            "forced_splits": self.n_forced_splits,
            "forced_split_rate": self.n_forced_splits / atoms,
            # --- efficiency metrics ---
            "tokens_per_sentence": self.n_tokens / max(self.n_sentences, 1),
            "chars_per_token": self.n_script_chars / script_tok,
            "bytes_per_token": self.n_bytes / tok,
            "atoms_per_token": atoms / tok,
            "tokens_per_atom": tok / atoms,
            "avg_token_len": self.n_chars / tok,
            # --- corpus diagnostics ---
            "tokens_missing_offset": self.n_tokens_no_offset,
            "tiling_failures": self.n_tiling_failures,
            "span_text_mismatches": self.n_span_text_mismatch,
            "violation_breakdown": dict(self.violation_counts.most_common()),
            "token_len_hist": dict(sorted(self.token_len_hist.items())),
        }


def spans_from_offsets(tokens: list[str], offsets: list[tuple[int, int]],
                       text: str, ids: list[int]
                       ) -> tuple[list[TokSpan], list[int]]:
    """Turn a tokenizer's (token, offset, id) output into non-overlapping spans.

    SentencePiece ``Metaspace`` with ``prepend_scheme='always'`` emits a leading
    replacement token whose offset overlaps the first real token.  Such
    degenerate spans are dropped so that boundary statistics are not polluted,
    and the id list is filtered in lockstep so the two stay aligned.
    """
    out: list[TokSpan] = []
    kept: list[int] = []
    prev_end = -1
    for k, (tok, (a, b)) in enumerate(zip(tokens, offsets)):
        if b <= a:
            continue
        if a < prev_end:
            # overlapping / degenerate metaspace artefact
            if tok == METASPACE or tok.replace(METASPACE, "") == "":
                continue
            a = prev_end
            if b <= a:
                continue
        out.append(TokSpan(text[a:b], a, b, tok))
        kept.append(ids[k])
        prev_end = b
    return out, kept


def bits_per_char(nll_nats: float, n_chars: int) -> float:
    """Language-model quality normalised to the character level.

    Perplexity is not comparable across tokenizations because a token does not
    carry the same amount of text in each.  Bits per character is: total
    negative log-likelihood divided by the number of characters, which makes
    tokenizations directly comparable.
    """
    return nll_nats / math.log(2.0) / max(n_chars, 1)


def atom_piece_rate(vocab, sentences, granularity: str = "grapheme",
                    repair: bool = True) -> dict:
    """Does the vocabulary *encode* the orthographic inventory?

    Returns the fraction of corpus atoms that occur as a single vocabulary
    piece, by type and by token.  This is a design-level diagnostic rather than
    an achievable-coverage bound: an atom can also survive intact inside a
    longer piece, so a low rate does not by itself prove that the atom will be
    split.  What it does show is whether the tokenizer was ever given the
    orthographic units of the script as building blocks.
    """
    pieces = set(vocab) if not isinstance(vocab, dict) else set(vocab.keys())
    seg = O.repair_segment if repair else O.segment_atoms
    n_types = n_types_hit = 0
    n_toks = n_toks_hit = 0
    seen: set[str] = set()
    for s in sentences:
        for atom in seg(s, granularity):
            if not O.contains_khmer(atom):
                continue
            hit = atom in pieces or (METASPACE + atom) in pieces
            n_toks += 1
            n_toks_hit += hit
            if atom not in seen:
                seen.add(atom)
                n_types += 1
                n_types_hit += hit
    return {
        "granularity": granularity,
        "atom_types": n_types,
        "atom_type_rate": n_types_hit / max(n_types, 1),
        "atom_tokens": n_toks,
        "atom_token_rate": n_toks_hit / max(n_toks, 1),
    }


def vocab_khmer_share(vocab: dict[str, int]) -> dict:
    """Static vocabulary-level diagnostics (no corpus needed)."""
    n = len(vocab)
    khmer_entries = [w for w in vocab if O.contains_khmer(strip_markers(w))]
    illegal = [w for w in khmer_entries
               if O.violations(strip_markers(w), tier2=False)]
    return {
        "vocab_size": n,
        "khmer_entries": len(khmer_entries),
        "khmer_share": len(khmer_entries) / max(n, 1),
        "illegal_khmer_entries": len(illegal),
        "illegal_khmer_share_of_khmer": len(illegal) / max(len(khmer_entries), 1),
        "illegal_examples": sorted(illegal, key=len)[:40],
    }


def bootstrap_ci(stats, score_fn, resamples: int, seed: int,
                 alpha: float = 0.05, chunk: int = 64) -> dict:
    """Percentile interval of a corpus statistic over resampled units.

    ``stats`` carries one row per unit -- a sentence, a segment -- and
    ``score_fn`` maps the *summed* rows of a resample to one score per draw, so
    every draw is scored exactly the way the whole corpus is.  That matters
    because chrF, BLEU, an illegal-fragment rate and bits-per-character are all
    ratios of corpus totals, not means of per-unit scores; averaging per-unit
    scores would estimate something else.

    Returns ``{}`` when ``resamples <= 0``, so a caller can store the point
    estimate alone.  Chunked because a ``(resamples, units, ...)`` gather does
    not fit in memory at once.
    """
    import numpy as np      # lazy: nothing above this line needs it

    if resamples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    n = stats.shape[0]
    draws = np.empty(resamples, dtype=np.float64)
    done = 0
    while done < resamples:
        k = min(chunk, resamples - done)
        # ``chunk`` shapes the draw stream, not just the memory profile: the
        # index arrays are requested one chunk at a time, so a different chunk
        # yields a different (still valid) interval.  It is part of what makes
        # a stored interval reproducible and must not be retuned casually.
        idx = rng.integers(0, n, size=(k, n))
        draws[done:done + k] = score_fn(stats[idx].sum(axis=1))
        done += k
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"lo": float(lo), "hi": float(hi), "resamples": int(resamples),
            "seed": int(seed), "level": 1 - alpha}
