"""Pure-NumPy statistical routines matching all hypothesis tests and CIs in the paper."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def rankdata_avg(values: np.ndarray) -> np.ndarray:
    """Assign average ranks for ties (equivalent to ``scipy.stats.rankdata``)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("rankdata_avg requires a non-empty 1D array.")
    if not np.isfinite(arr).all():
        raise ValueError("rankdata_avg input contains non-finite values.")
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr(
    x: np.ndarray,
    y: np.ndarray,
    control: np.ndarray | None = None,
) -> float:
    """Compute Spearman rank correlation, optionally partialing out ``control``."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1 or len(xa) < 2:
        raise ValueError("x and y must be 1D arrays of equal length >= 2.")
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        raise ValueError("x and y must be finite.")
    rx = rankdata_avg(xa)
    ry = rankdata_avg(ya)
    rx_std0 = float(np.std(rx))
    ry_std0 = float(np.std(ry))
    if rx_std0 <= 0.0 or ry_std0 <= 0.0:
        raise ValueError("Input has zero variance.")
    if control is not None:
        za = np.asarray(control, dtype=np.float64)
        if za.shape != xa.shape or not np.isfinite(za).all():
            raise ValueError("control must be a finite 1D array matching x.")
        rz = rankdata_avg(za)
        if float(np.std(rz)) <= 0.0:
            raise ValueError("control variable has zero variance.")
        rx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
        ry = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if (
        float(np.std(rx)) <= 1e-12 * max(1.0, rx_std0)
        or float(np.std(ry)) <= 1e-12 * max(1.0, ry_std0)
    ):
        raise ValueError("Input (or residualized input) has effectively zero variance.")
    corr = float(np.corrcoef(rx, ry)[0, 1])
    if not math.isfinite(corr):
        raise ValueError("Computed Spearman correlation is non-finite.")
    return corr


def bootstrap_ci(
    samples: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 0,
    axis: int = 0,
    alpha: float = 0.05,
    chunk_size: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sample mean and percentile bootstrap CI along ``axis`` using bounded memory."""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    arr = np.asarray(samples, dtype=np.float64)
    moved = np.moveaxis(arr, axis, 0)
    n = moved.shape[0]
    if n == 0:
        raise ValueError("bootstrap_ci requires a non-empty sample axis.")
    rng = np.random.default_rng(seed)
    boots_chunks: list[np.ndarray] = []
    done = 0
    while done < n_boot:
        m = min(chunk_size, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        boots_chunks.append(np.nanmean(moved[idx], axis=1))
        done += m
    boots = np.concatenate(boots_chunks, axis=0)
    lo, hi = np.nanpercentile(boots, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)], axis=0)
    return np.nanmean(moved, axis=0), lo, hi


def bootstrap_statistic_ci(
    n: int,
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Bootstrap CI for an arbitrary scalar statistic defined over index subsets."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}.")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    rng = np.random.default_rng(seed)
    point = float(stat_fn(np.arange(n)))
    boots = np.array([stat_fn(rng.integers(0, n, size=n)) for _ in range(n_boot)], dtype=np.float64)
    lo, hi = np.percentile(boots, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return point, float(lo), float(hi)


def exact_mcnemar_test(n_gain: int, n_loss: int) -> float:
    """Two-sided exact paired McNemar test p-value from discordant pair counts."""
    total = int(n_gain) + int(n_loss)
    if total == 0:
        return 1.0
    k = min(int(n_gain), int(n_loss))
    tail = sum(math.comb(total, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * tail / (2 ** total)))


def paired_sign_flip_permutation_test(
    diffs: np.ndarray,
    *,
    n_perm: int = 200_000,
    seed: int = 0,
    rng: np.random.Generator | None = None,
) -> float:
    """Two-sided paired sign-flip permutation p-value with plus-one correction."""
    if n_perm <= 0:
        raise ValueError(f"n_perm must be positive, got {n_perm}.")
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or len(d) == 0 or not np.isfinite(d).all():
        raise ValueError("diffs must be a finite non-empty 1D array.")
    obs = abs(float(d.mean()))
    gen = rng if rng is not None else np.random.default_rng(seed)
    exceed = 0
    chunk = 2_000
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = (2 * gen.integers(0, 2, size=(m, d.shape[0]), dtype=np.int8) - 1).astype(np.float64)
        perm_means = np.abs((signs @ d) / d.shape[0])
        exceed += int(np.sum(perm_means >= obs - 1e-12))
        done += m
    return float((exceed + 1) / (n_perm + 1))


def one_sample_t_test_pvalue(values: np.ndarray, popmean: float = 0.0) -> tuple[float, float]:
    """Two-sided one-sample Student's t-test computed purely via regularized incomplete beta."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError("values must be a finite 1D array of length >= 2.")
    n = len(arr)
    df = n - 1
    std = float(arr.std(ddof=1))
    if std == 0.0:
        return (0.0, 1.0) if np.isclose(arr.mean(), popmean) else (math.copysign(math.inf, arr.mean() - popmean), 0.0)
    t_stat = float((arr.mean() - popmean) / (std / math.sqrt(n)))
    x = df / (df + t_stat * t_stat)
    # Regularized incomplete beta I_x(df/2, 1/2) via Lentz's continued fraction
    a, b = 0.5 * df, 0.5
    p_val = _regularized_incomplete_beta(x, a, b)
    return t_stat, float(min(1.0, max(0.0, p_val)))


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    # Continued fraction (Numerical Recipes betacf)
    fpmin = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    if x < (a + 1.0) / (a + b + 2.0):
        return front * h
    return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)


def diagonal_gap(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute social-choice diagonal specificity gap for an ``(N, N)`` trait-by-task matrix."""
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 2:
        raise ValueError(f"Expected square matrix of size >= 2, got shape {M.shape}")
    if not np.isfinite(M).all():
        raise ValueError("diagonal_gap matrix contains non-finite values.")
    n = M.shape[0]
    col_sums = M.sum(axis=0)
    per_task = np.array([M[j, j] - (col_sums[j] - M[j, j]) / (n - 1) for j in range(n)])
    return float(per_task.mean()), per_task


def matrix_diagonal_permutation_test(
    matrix: np.ndarray,
    *,
    n_perm: int = 100_000,
    seed: int = 20261117,
) -> tuple[float, float]:
    """One-sided permutation test for the diagonal gap of a trait-by-task matrix."""
    if n_perm <= 0:
        raise ValueError(f"n_perm must be positive, got {n_perm}.")
    M = np.asarray(matrix, dtype=np.float64)
    obs, _ = diagonal_gap(M)
    n = M.shape[0]
    col_sums = M.sum(axis=0)
    cols = np.arange(n)
    rng = np.random.default_rng(seed)

    exceed = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        diag_vals = M[perm, cols]
        gap = float(np.mean(diag_vals - (col_sums - diag_vals) / (n - 1)))
        if gap >= obs - 1e-12:
            exceed += 1
    return obs, float((exceed + 1) / (n_perm + 1))
