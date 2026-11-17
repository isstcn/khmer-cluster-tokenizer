"""Unit tests for the resampling layer of ``khmertok.metrics``.

Every interval reported in the paper comes from :func:`bootstrap_ci`, so the
properties that make it a *correct* interval are worth pinning: it scores each
draw the way the whole corpus is scored, it is reproducible from the stored
seed, and it agrees with the closed-form interval where one exists.

Run directly (``python tests/test_metrics.py``) or under pytest.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from khmertok.metrics import bootstrap_ci  # noqa: E402

SEED = 20261029


def ragged(n: int = 200, seed: int = 11) -> np.ndarray:
    """Per-sentence (illegal, total) piece counts with deliberately uneven rows."""
    rng = np.random.default_rng(seed)
    total = rng.integers(5, 60, size=n)
    bad = rng.binomial(total, rng.uniform(0.0, 0.25, size=n))
    return np.column_stack([bad, total]).astype(np.int64)


#: score_fn sees one *summed* row per draw, so it must be elementwise
ratio = lambda s: s[:, 0] / np.maximum(s[:, 1], 1)  # noqa: E731


def test_zero_resamples_returns_no_interval():
    stats = ragged()
    assert bootstrap_ci(stats, ratio, 0, SEED) == {}
    assert bootstrap_ci(stats, ratio, -5, SEED) == {}


def test_same_seed_reproduces_the_same_interval():
    stats = ragged()
    a = bootstrap_ci(stats, ratio, 500, SEED)
    b = bootstrap_ci(stats, ratio, 500, SEED)
    assert a == b
    assert a["seed"] == SEED and a["resamples"] == 500 and a["level"] == 0.95
    assert bootstrap_ci(stats, ratio, 500, SEED + 1) != a


def test_ratio_of_sums_is_not_a_mean_of_ratios():
    """A degenerate corpus pins down what ``score_fn`` is applied to.

    Every row carries the same ratio, so resampling cannot move the statistic --
    but only if the rows are *summed* before scoring.  Averaging per-row ratios
    would give the same answer here too, so the second half of the test uses
    uneven rows, where the two disagree.
    """
    even = np.array([[3, 10], [6, 20], [9, 30], [12, 40]], dtype=np.int64)
    ci = bootstrap_ci(even, lambda s: s[:, 0] / s[:, 1], 400, SEED)
    assert abs(ci["lo"] - 0.3) < 1e-12 and abs(ci["hi"] - 0.3) < 1e-12

    skewed = np.array([[1, 2]] * 100 + [[50, 1000]] * 100, dtype=np.int64)
    ci = bootstrap_ci(skewed, ratio, 2000, SEED)
    #: ratio of sums is 5100/100200 = 0.0509; the mean of per-row ratios is 0.275
    assert ci["hi"] < 0.10, ci


def test_interval_brackets_the_corpus_statistic():
    stats = ragged()
    point = stats[:, 0].sum() / stats[:, 1].sum()
    ci = bootstrap_ci(stats, ratio, 2000, SEED)
    assert ci["lo"] <= point <= ci["hi"], (ci, point)


def test_more_units_gives_a_narrower_interval():
    stats = ragged(120)
    wide = bootstrap_ci(stats, ratio, 2000, SEED)
    doubled = np.vstack([stats, stats])
    narrow = bootstrap_ci(doubled, ratio, 2000, SEED)
    w1, w2 = wide["hi"] - wide["lo"], narrow["hi"] - narrow["lo"]
    #: variance halves when the units double, so the width falls by ~1/sqrt(2)
    assert w2 < w1 * 0.85, (w1, w2)
    assert abs(w2 / w1 - 1 / math.sqrt(2)) < 0.12, (w1, w2)


def test_matches_the_normal_approximation_for_a_mean():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(5.0, 2.0, size=n)[:, None]
    #: here the rows of ``s`` are draws, so the divisor is the unit count, not
    #: ``s.shape[0]``
    ci = bootstrap_ci(x, lambda s: s[:, 0] / n, 4000, SEED)
    se = x.std(ddof=1, axis=0)[0] / math.sqrt(n)
    lo, hi = x.mean() - 1.96 * se, x.mean() + 1.96 * se
    width = hi - lo
    assert abs(ci["lo"] - lo) < 0.10 * width, (ci["lo"], lo)
    assert abs(ci["hi"] - hi) < 0.10 * width, (ci["hi"], hi)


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
