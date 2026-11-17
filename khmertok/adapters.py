"""Uniform adapters so every tokenizer can be scored with the same metrics.

Every adapter exposes ``.name`` and ``.encode(text) -> TokenizerResult`` where
the result carries token strings *and* their character spans in the source
text.  Spans are what make the orthographic metrics computable, including for
closed tokenizers.

Adapters also report how many ``<unk>`` pieces they emitted.  This matters for
Khmer: several widely used multilingual vocabularies contain no Khmer entries at
all, and without the unknown-token count such a tokenizer would look merely
"very efficient" instead of catastrophically lossy.

Byte-level tokenization (ByT5) is deliberately not included: orthographic
legality is vacuous at the byte level, so CBA/SAR/IFR have no meaning there.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import orthography as O
from .bpe import METASPACE
from .constrained import ConstrainedEncoding
from .metrics import spans_from_offsets, TokSpan


@dataclass
class TokenizerResult:
    ids: list[int]
    tokens: list[str]
    spans: list[TokSpan]
    n_unk: int = 0
    n_forced: int = 0


def _to_result(enc: ConstrainedEncoding, text: str,
               unk_id: int | None = None) -> TokenizerResult:
    """Align a SentencePiece-style encoding with the offset-based convention.

    Zero-width pieces are dropped, exactly as :func:`spans_from_offsets` does for
    the Hugging Face tokenizers: a leading word-boundary marker such as ``▁``
    occupies no characters of the source text and would otherwise break the
    contiguous tiling that boundary statistics assume.
    """
    ids, tokens, spans = [], [], []
    for i, t, (a, b) in zip(enc.ids, enc.tokens, enc.spans):
        if b <= a:
            continue
        ids.append(i)
        tokens.append(t)
        spans.append(TokSpan(text[a:b], a, b, t,
                             is_unk=unk_id is not None and i == unk_id))
    n_unk = sum(1 for i in ids if unk_id is not None and i == unk_id)
    return TokenizerResult(ids, tokens, spans, n_unk, enc.forced_splits)


class HFAdapter:
    """Adapter for a ``tokenizers.Tokenizer`` loaded from tokenizer.json."""

    #: Candidate spellings of the unknown token, in lookup order.  The
    #: ``tokenizers`` API does not expose ``unk_token`` on every version, and
    #: SentencePiece models use ``<unk>`` where WordPiece uses ``[UNK]``; a
    #: tokenizer whose unknown id is never resolved would report unk_rate = 0 no
    #: matter how much of the input it discards.
    UNK_SPELLINGS = ("<unk>", "[UNK]", "<|unk|>")

    def __init__(self, tk, name: str, vocab_key: str = ""):
        self.tk = tk
        self.name = name
        self.vocab_key = vocab_key or name
        self.unk_id = None
        try:
            unk = tk.unk_token
            if unk:
                self.unk_id = tk.token_to_id(unk)
        except Exception:                                   # pragma: no cover
            pass
        if self.unk_id is None:
            for spelling in self.UNK_SPELLINGS:
                try:
                    i = tk.token_to_id(spelling)
                except Exception:                           # pragma: no cover
                    i = None
                if i is not None:
                    self.unk_id = i
                    break

    @classmethod
    def from_file(cls, path: str, name: str) -> "HFAdapter":
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_file(path), name, vocab_key=path)

    def encode(self, text: str) -> TokenizerResult:
        enc = self.tk.encode(text, add_special_tokens=False)
        spans, ids = spans_from_offsets(enc.tokens, enc.offsets, text,
                                        list(enc.ids))
        n_unk = 0
        for s, i in zip(spans, ids):
            s.is_unk = self.unk_id is not None and i == self.unk_id
            n_unk += s.is_unk
        return TokenizerResult(ids, [s.piece for s in spans], spans, n_unk)

    def vocab(self) -> dict[str, int]:
        return self.tk.get_vocab()


class SentencePieceAdapter:
    """Adapter for a raw SentencePiece model (vanilla or atom-constrained)."""

    def __init__(self, impl, vocab_key: str = ""):
        self.impl = impl
        self.name = impl.name
        self.vocab_key = vocab_key or impl.name
        self.unk_id = getattr(impl, "_unk_id", None)
        if self.unk_id is None:
            sp = getattr(impl, "sp", None)
            if sp is not None:
                self.unk_id = sp.PieceToId("<unk>")

    def encode(self, text: str) -> TokenizerResult:
        return _to_result(self.impl.encode(text), text, self.unk_id)

    def vocab(self) -> dict[str, int]:
        sp = self.impl.sp
        return {sp.IdToPiece(i): i for i in range(sp.GetPieceSize())}


class CharTokenizer:
    """One code point per token: the tokenization-free reference point.

    Used by KhBERT (Jiang et al. 2022) as the Khmer-specific alternative to
    subword models, so it is a meaningful baseline rather than a straw man.
    """

    name = "char"
    vocab_key = "char"
    unk_id = None

    def encode(self, text: str) -> TokenizerResult:
        toks, spans = [], []
        for i, ch in enumerate(text):
            if ch == " ":
                continue
            toks.append(ch)
            spans.append(TokSpan(ch, i, i + 1, ch))
        return TokenizerResult(list(range(len(toks))), toks, spans, 0)


class BPEAdapter:
    """Adapter for the project's own BPE encoder."""

    unk_id = None

    def __init__(self, encoder, vocab_key: str = ""):
        self.enc = encoder
        self.name = getattr(encoder.pretokenizer, "name", "bpe")
        self.vocab_key = vocab_key or self.name

    def encode(self, text: str) -> TokenizerResult:
        e = self.enc.encode(text)
        unk = self.enc.vocab.get("<unk>")
        n_unk = sum(1 for i in e.ids if unk is not None and i == unk)
        return TokenizerResult(
            e.ids, e.tokens,
            [TokSpan(text[a:b], a, b, t, is_unk=unk is not None and i == unk)
             for i, t, (a, b) in zip(e.ids, e.tokens, e.spans)],
            n_unk,
        )

    def vocab(self) -> dict[str, int]:
        return self.enc.vocab


def illegal_token_rate(tokens: list[str]) -> float:
    """Fraction of Khmer-bearing tokens that are not renderable on their own."""
    kh = [t.replace(METASPACE, " ") for t in tokens if O.contains_khmer(t.replace(METASPACE, ""))]
    if not kh:
        return 0.0
    return sum(1 for t in kh if O.violations(t, tier2=False)) / len(kh)
