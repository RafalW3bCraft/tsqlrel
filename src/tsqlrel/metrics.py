"""Metrics: AUROC/AUPRC, Brier, ECE, risk-coverage with tie handling, database-cluster bootstrap,
Holm correction and base-rate (prior) correction."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy.stats import rankdata


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """P(score of a correct answer > score of a wrong answer), ties count 1/2. y=1 means correct."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision for the 'correct' class (ties handled by grouping equal scores)."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, s))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error, equal-width bins on [0,1]. Depends on binning; always report n_bins."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 0, 1)
    if len(y) == 0:
        return float("nan")
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability_bins(y, p, n_bins: int = 10):
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 0, 1)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


def selective_accuracy_at_coverage(y: np.ndarray, s: np.ndarray, coverage: float) -> float:
    """Accuracy among the top ``coverage`` fraction by score. Tied scores are included pro-rata so that
    an uninformative (constant) score yields the base accuracy at EVERY coverage."""
    if not 0 <= coverage <= 1:
        raise ValueError("coverage must be between 0 and 1")
    y = np.asarray(y, float); s = np.asarray(s, float)
    n = len(y)
    if n == 0:
        return float("nan")
    k = coverage * n
    order = np.unique(s)[::-1]
    taken, correct = 0.0, 0.0
    for v in order:
        m = s == v
        cnt = int(m.sum())
        acc = float(y[m].mean())
        take = min(cnt, k - taken)
        if take <= 0:
            break
        correct += take * acc
        taken += take
    return float(correct / taken) if taken > 0 else float("nan")


def risk_coverage_curve(y, s, grid: Sequence[float] | None = None):
    grid = list(grid) if grid is not None else list(np.linspace(0.05, 1.0, 20))
    return [(c, 1 - selective_accuracy_at_coverage(y, s, c)) for c in grid]


def aurc(y, s, grid=None) -> float:
    rc = risk_coverage_curve(y, s, grid)
    return float(np.mean([r for _, r in rc]))


def coverage_at_target_accuracy(y, s, target: float, grid=None) -> float:
    """Largest coverage whose selective accuracy >= target (0 if none)."""
    grid = list(grid) if grid is not None else list(np.linspace(0.05, 1.0, 96))
    best = 0.0
    for c in grid:
        if selective_accuracy_at_coverage(y, s, c) >= target:
            best = max(best, c)
    return best


# ---------------- base-rate / prior shift -----------------
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def prior_shift_oracle(p: np.ndarray, source_rate: float, target_rate: float) -> np.ndarray:
    """Adjust probabilities for a KNOWN change of base rate (uses target labels: diagnostic only)."""
    d = math.log(target_rate / (1 - target_rate)) - math.log(source_rate / (1 - source_rate))
    return _sigmoid(_logit(p) + d)


def prior_shift_em(p: np.ndarray, source_rate: float, max_iter: int = 200, tol: float = 1e-7) -> tuple[np.ndarray, float]:
    """Label-free EM prior adjustment (Saerens et al. 2002). Returns (adjusted probs, estimated target rate).
    Verify the label-shift literature before presenting this as your own contribution."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    pi_t = source_rate
    for _ in range(max_iter):
        a = p * (pi_t / source_rate)
        b = (1 - p) * ((1 - pi_t) / (1 - source_rate))
        q = a / (a + b)
        new = float(q.mean())
        if abs(new - pi_t) < tol:
            pi_t = new
            break
        pi_t = new
    a = p * (pi_t / source_rate)
    b = (1 - p) * ((1 - pi_t) / (1 - source_rate))
    return a / (a + b), pi_t


# ---------------- cluster bootstrap & tests -----------------
def cluster_bootstrap(groups: np.ndarray, stat_fn: Callable[[np.ndarray], float], n_boot: int = 1000,
                      seed: int = 0, alpha: float = 0.05):
    """Resample CLUSTERS (databases), not rows. ``stat_fn`` receives row indices.
    Returns (point, lo, hi, samples)."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in uniq}
    point = stat_fn(np.arange(len(groups)))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        vals[b] = stat_fn(idx)
    ok = vals[~np.isnan(vals)]
    if len(ok) == 0:
        return point, float("nan"), float("nan"), vals
    lo, hi = np.quantile(ok, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi), vals


def bootstrap_p_two_sided(samples: np.ndarray) -> float:
    s = samples[~np.isnan(samples)]
    if len(s) == 0:
        return float("nan")
    p = 2 * min((s <= 0).mean(), (s >= 0).mean())
    return float(min(1.0, max(p, 1.0 / (len(s) + 1))))


def holm(pvals: Sequence[float]) -> list[float]:
    p = np.array(pvals, float)
    m = len(p)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full(m, np.nan)
    run = 0.0
    k = int(np.sum(~np.isnan(p)))
    for rank, i in enumerate(order[:k]):
        run = max(run, (k - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()
