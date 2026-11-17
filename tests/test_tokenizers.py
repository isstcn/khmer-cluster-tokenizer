"""Unit tests for the tokenizer layer: pretokenisation, BPE, spans and
atom-constrained decoding.

Run directly (``python tests/test_tokenizers.py``) or under pytest.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok import metrics as M, orthography as O  # noqa: E402
from khmertok.bpe import (METASPACE, AtomPretokenizer, BPEEncoder,  # noqa: E402
                          WhitespaceCharPretokenizer, build_vocab, load_encoder,
                          tiling_is_exact, train_bpe, whitespace_runs)
from khmertok.adapters import BPEAdapter, CharTokenizer  # noqa: E402

SENTENCES = [
    "អក្សរខ្មែរមិនមានចន្លោះពាក្យទេ",
    "កម្ពុជាមានប្រវត្តិសាស្ត្រយូរអង្វែង",
    "ភាសាវិទ្យា គឺ ជាការសិក្សា អំពី ភាសា។",
    "ស្ដីការ លក់ ម្ហូប ឆ្ងាញ់",
    "ឆ្នាំ្កក្រោយមក គាត់បានទៅសាលារៀន",
]


def test_whitespace_runs_are_lossless():
    for s in SENTENCES:
        runs = whitespace_runs(s)
        rebuilt = []
        prev = 0
        for a, b in runs:
            rebuilt.append(s[prev:a])
            rebuilt.append(s[a:b])
            prev = b
        rebuilt.append(s[prev:])
        assert "".join(rebuilt) == s


def test_pretokenizers_cover_every_character():
    for pt in (WhitespaceCharPretokenizer(), AtomPretokenizer("grapheme"),
               AtomPretokenizer("syllable")):
        for s in SENTENCES:
            covered = "".join(s[p.start:p.end] for p in pt(s))
            expected = "".join(s[a:b] for a, b in whitespace_runs(s))
            assert covered == expected, pt.name


def test_atom_units_are_legal_fragments():
    """Every base unit emitted by AtomPretokenizer must render on its own."""
    pt = AtomPretokenizer("grapheme", repair=True)
    for s in SENTENCES:
        for p in pt(s):
            for u in p.units:
                body = u[1:] if u.startswith(METASPACE) else u
                assert not O.violations(body, tier2=False), (s, u)


def test_train_bpe_roundtrip_is_lossless():
    seqs = []
    for pt in (WhitespaceCharPretokenizer(), AtomPretokenizer("grapheme")):
        seqs = [tuple(p.units) for s in SENTENCES * 60 for p in pt(s)]
        merges = train_bpe(seqs, vocab_size=900, min_freq=2)
        vocab = build_vocab(set(seqs), merges)
        enc = BPEEncoder(vocab, merges, pt)
        ad = BPEAdapter(enc)
        for s in SENTENCES:
            spans = ad.encode(s).spans
            pairs = [(x.start, x.end) for x in spans]
            assert tiling_is_exact(pairs, s), s
            assert all(s[a:b] == x.token for (a, b), x in zip(pairs, spans)), s
            assert "".join(x.token for x in spans) == "".join(
                s[a:b] for a, b in whitespace_runs(s)), s


def test_atom_bpe_produces_no_illegal_tokens():
    """The central claim: atom-atomic BPE has zero illegal fragments."""
    pt = AtomPretokenizer("grapheme", repair=True)
    seqs = [tuple(p.units) for s in SENTENCES * 60 for p in pt(s)]
    merges = train_bpe(seqs, vocab_size=900, min_freq=2)
    vocab = build_vocab(set(seqs), merges)
    enc = BPEEncoder(vocab, merges, pt)
    ad = BPEAdapter(enc)
    acc = M.MetricAccumulator()
    for s in SENTENCES * 20:
        r = ad.encode(s)
        acc.add(s, r.spans)
    res = acc.result()
    assert res["IFR"] == 0.0, res["violation_breakdown"]
    assert res["SAR"] == 0.0, res["SAR"]
    assert res["CBA"] == 1.0, res["CBA"]
    # every vocabulary entry that carries Khmer must itself be legal
    share = M.vocab_khmer_share(vocab)
    assert share["illegal_khmer_entries"] == 0, share["illegal_examples"][:10]


def test_char_tokenizer_has_illegal_tokens():
    """Sanity check on the metric: single characters are often not renderable."""
    ad = CharTokenizer()
    acc = M.MetricAccumulator()
    for s in SENTENCES:
        acc.add(s, ad.encode(s).spans)
    assert acc.result()["IFR"] > 0.2


def test_metrics_agree_with_manual_count():
    s = "អក្សរខ្មែរមិនមានចន្លោះពាក្យទេ"
    atoms = O.segment_atoms(s, "grapheme")
    acc = M.MetricAccumulator()
    spans = []
    pos = 0
    for a in atoms:
        spans.append(M.TokSpan(a, pos, pos + len(a)))
        pos += len(a)
    acc.add(s, spans)
    res = acc.result()
    assert res["CBA"] == 1.0
    assert res["SAR"] == 0.0
    assert res["IFR"] == 0.0
    assert res["atoms_per_token"] == 1.0


def test_saved_model_roundtrips_through_disk():
    import glob
    import json
    paths = sorted(glob.glob(os.path.join(ROOT, "models", "*__v*.json")))
    if not paths:
        return  # nothing trained yet
    enc = load_encoder(paths[0])
    ad = BPEAdapter(enc)
    s = SENTENCES[0]
    r = ad.encode(s)
    assert "".join(x.token for x in r.spans).replace(METASPACE, "") == s


def test_reference_tokenizers_satisfy_the_same_invariant():
    """Every tokenizer scored in the paper reports spans on one convention."""
    pretrained = os.environ.get("PRETRAINED_DIR", os.path.join(ROOT, "_models"))
    tj = os.path.join(pretrained, "xlm-roberta-base", "tokenizer.json")
    spm_path = os.path.join(pretrained, "xlm-roberta-base", "sentencepiece.bpe.model")
    if not (os.path.exists(tj) and os.path.exists(spm_path)):
        return  # pretrained assets not present in this checkout
    import sentencepiece as spm
    from khmertok.adapters import HFAdapter, SentencePieceAdapter
    from khmertok.constrained import AtomConstrainedDecoder, VanillaSentencePiece

    sp = spm.SentencePieceProcessor()
    sp.Load(spm_path)
    adapters = [HFAdapter.from_file(tj, "xlmr-base"),
                SentencePieceAdapter(VanillaSentencePiece(sp), spm_path),
                SentencePieceAdapter(AtomConstrainedDecoder(sp, "grapheme", True),
                                     spm_path)]
    for ad in adapters:
        for s in SENTENCES:
            spans = ad.encode(s).spans
            pairs = [(x.start, x.end) for x in spans]
            assert tiling_is_exact(pairs, s), (ad.name, s)
            assert all(s[a:b] == x.token for (a, b), x in zip(pairs, spans)), ad.name


def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:                       # pragma: no cover
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
