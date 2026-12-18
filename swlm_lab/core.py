"""Scale-weighted Lloyd-Max (SW-LM) activation codebooks: toy simulation.

Inspired by *Scale-Weighted Lloyd-Max Activation Codebooks for Low-Bit LLM
Quantization* (arXiv:2612.18502). Rotation-based methods (QuaRot) spread
channel outliers over all channels, then quantize rotated activations
per token: each token t gets a scale s_t, values are normalized
u = x / s_t in [-1, 1], and a shared codebook of 2**bits levels is used
for every token. The reconstruction error of a value is

    (x - s_t * c)^2 = s_t^2 * (u - c)^2,

so the true objective is a Lloyd-Max objective in normalized space where
each value is weighted by the squared scale of its token. The standard
unweighted Lloyd-Max codebook ignores those weights and can be worse
than the uniform grid; SW-LM optimizes the weighted objective directly,
starting from the uniform grid, so its iterations never increase the
reconstruction error. SW-LM-INT8 restricts levels to the 8-bit integer
grid and finds the exact optimum by dynamic programming.

This module is a numpy toy: synthetic activations with channel outliers,
an exact Sylvester Hadamard rotation, per-token scales, and the four
codebooks (uniform / unweighted Lloyd-Max / SW-LM / SW-LM-INT8) plus a
controlled mixture generator where token scale correlates with the shape
of the normalized distribution -- the coupling that makes weighting
matter at all. If normalized shape were independent of scale, weighted
and unweighted optima would coincide; the simulation measures how much
of the gap comes from that coupling.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- rotation

def hadamard(d: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix of order d (power of two)."""
    if d < 1 or d & (d - 1):
        raise ValueError("d must be a power of two")
    h = np.ones((1, 1))
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def rotate(x: np.ndarray) -> np.ndarray:
    """Apply the normalized Hadamard rotation along the last axis."""
    return x @ hadamard(x.shape[-1]).T


# ------------------------------------------------------------- activations

def gen_activations(rng: np.random.Generator, tokens: int, channels: int,
                    outlier_frac: float = 0.02, outlier_scale: float = 30.0,
                    token_scale_spread: float = 0.5,
                    heavy_tail: float = 0.0,
                    outlier_amp_spread: float = 0.0) -> np.ndarray:
    """Synthetic activations: Gaussian base, a few outlier channels scaled
    up, per-token log-normal amplitude. ``heavy_tail`` > 0 mixes in a
    Student-t-like component (Gaussian / sqrt(chi2/df)) per value.
    ``outlier_amp_spread`` > 0 multiplies each token's outlier channels
    by a log-normal factor with that spread: tokens whose outliers fire
    hard get a large per-token scale and a flatter normalized shape
    after rotation, coupling scale to normalized shape -- the coupling
    that makes s_t^2 weighting matter."""
    x = rng.standard_normal((tokens, channels))
    if heavy_tail > 0:
        df = heavy_tail
        g = rng.chisquare(df, size=(tokens, channels)) / df
        x = x / np.sqrt(g)
    n_out = max(1, int(round(outlier_frac * channels))) if outlier_frac > 0 else 0
    if n_out:
        x[:, :n_out] *= outlier_scale
        if outlier_amp_spread > 0:
            x[:, :n_out] *= np.exp(
                outlier_amp_spread * rng.standard_normal((tokens, n_out)))
    amp = np.exp(token_scale_spread * rng.standard_normal(tokens))
    return x * amp[:, None]


def gen_mixture(rng: np.random.Generator, tokens: int, channels: int,
                big_frac: float = 0.1, big_scale: float = 5.0,
                small_sigma: float = 0.3, big_mode: float = 0.8,
                big_sigma: float = 0.15) -> np.ndarray:
    """Controlled coupling: most tokens are small-amplitude with a narrow
    normalized shape; a minority are ``big_scale`` times larger with a
    bimodal normalized shape near +/-big_mode. Scale and normalized
    shape are correlated by construction, which is exactly when the
    s_t^2 weighting changes the optimal codebook. Values are already in
    "normalized x scale" form: token scale is exactly 1 or big_scale."""
    big = rng.random(tokens) < big_frac
    x = small_sigma * rng.standard_normal((tokens, channels))
    signs = rng.choice([-1.0, 1.0], size=(tokens, channels))
    bimodal = signs * big_mode + big_sigma * rng.standard_normal((tokens, channels))
    x[big] = bimodal[big] * big_scale
    return x


# ------------------------------------------------------------------- scales

def per_token_scale(x: np.ndarray, mode: str = "max",
                    pct: float = 99.9) -> np.ndarray:
    """Per-token scale s_t so that u = x / s_t lies (mostly) in [-1, 1]."""
    ax = np.abs(x)
    if mode == "max":
        s = ax.max(axis=1)
    elif mode == "rms":
        s = np.sqrt((x ** 2).mean(axis=1)) * 3.0
    elif mode == "pct":
        s = np.percentile(ax, pct, axis=1)
    else:
        raise ValueError(f"unknown scale mode {mode!r}")
    return np.maximum(s, 1e-12)


def normalize(x: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (u, w): normalized values flattened, per-value weights s_t^2."""
    u = (x / s[:, None]).ravel()
    w = np.repeat(s ** 2, x.shape[1])
    return u, w


# ---------------------------------------------------------------- codebooks

def uniform_levels(bits: int) -> np.ndarray:
    """Uniform grid of 2**bits cell midpoints over [-1, 1]."""
    k = 2 ** bits
    return -1.0 + (np.arange(k) + 0.5) * (2.0 / k)


def assign(u: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Index of nearest level for each u (levels sorted ascending)."""
    bounds = 0.5 * (levels[:-1] + levels[1:])
    return np.searchsorted(bounds, u)


def weighted_mse(u: np.ndarray, w: np.ndarray, levels: np.ndarray) -> float:
    """Sum w (u - c)^2 / sum w for the nearest-level assignment."""
    c = levels[assign(u, levels)]
    return float(np.sum(w * (u - c) ** 2) / np.sum(w))


def reconstruction_mse(x: np.ndarray, s: np.ndarray,
                       levels: np.ndarray) -> float:
    """True per-value reconstruction MSE of x under per-token scales."""
    u, w = normalize(x, s)
    c = levels[assign(u, levels)]
    return float(np.mean(w * (u - c) ** 2))


def _histogram(u: np.ndarray, w: np.ndarray, nbins: int = 16384):
    """Sufficient statistics per fine bin: centers, sum w, sum w u,
    sum w u^2. Centroids and MSE computed from these are exact given a
    bin-to-level assignment; assignment by bin center differs from
    assignment by value only for values within half a bin width
    (~6e-5 of the range) of a boundary."""
    lo = min(-1.0, float(u.min()))
    hi = max(1.0, float(u.max()))
    idx = np.clip(((u - lo) / (hi - lo) * nbins).astype(int), 0, nbins - 1)
    centers = lo + (np.arange(nbins) + 0.5) * (hi - lo) / nbins
    bw = np.bincount(idx, weights=w, minlength=nbins)
    bwu = np.bincount(idx, weights=w * u, minlength=nbins)
    bwu2 = np.bincount(idx, weights=w * u * u, minlength=nbins)
    keep = bw > 0
    return centers[keep], bw[keep], bwu[keep], bwu2[keep]


def lloyd_max(u: np.ndarray, w: np.ndarray, levels0: np.ndarray,
              iters: int = 200, tol: float = 1e-12) -> tuple[np.ndarray, list[float]]:
    """Lloyd-Max iterations for the weighted objective sum w (u-c)^2.

    Alternates nearest-level assignment and weighted-centroid update;
    each step cannot increase the weighted objective, so the returned
    history (weighted MSE after each full iteration, starting with the
    initial levels) is non-increasing up to histogram resolution.
    Empty cells keep their level. Pass w = ones for the standard
    unweighted codebook."""
    centers, bw, bwu, bwu2 = _histogram(u, w)
    total_w = bw.sum()

    def hist_mse(levels: np.ndarray) -> float:
        c = levels[assign(centers, levels)]
        return float(np.sum(bwu2 - 2.0 * c * bwu + c * c * bw) / total_w)

    levels = np.sort(np.asarray(levels0, dtype=float).copy())
    hist = [hist_mse(levels)]
    for _ in range(iters):
        idx = assign(centers, levels)
        new = levels.copy()
        sw = np.bincount(idx, weights=bw, minlength=len(levels))
        swu = np.bincount(idx, weights=bwu, minlength=len(levels))
        nonempty = sw > 0
        new[nonempty] = swu[nonempty] / sw[nonempty]
        new = np.sort(new)
        hist.append(hist_mse(new))
        if np.max(np.abs(new - levels)) < tol:
            levels = new
            break
        levels = new
    return levels, hist


def int8_grid() -> np.ndarray:
    """Normalized INT8 level grid: k/127 for k in [-127, 127]."""
    return np.arange(-127, 128) / 127.0


def dp_int8_codebook(u: np.ndarray, w: np.ndarray, bits: int) -> np.ndarray:
    """Exact SW-LM-INT8 codebook: 2**bits levels on the INT8 grid
    minimizing sum w (u-c)^2, by dynamic programming.

    Values are binned by nearest grid point; bin sufficient statistics
    (sum w, sum w u, sum w u^2) make the cost of any contiguous group of
    bins with centroid c exact: S2 - 2c S1 + c^2 S0. For a group the
    best grid centroid is the grid point nearest the weighted mean, so
    DP over contiguous bin groups with that cost is the exact optimum
    over grid-restricted level sets (assignment boundaries between grid
    levels fall on bin edges)."""
    grid = int8_grid()
    g = len(grid)
    k_levels = 2 ** bits
    if k_levels > g:
        raise ValueError("more levels than INT8 grid points")
    bin_idx = np.clip(np.round(u * 127.0).astype(int) + 127, 0, g - 1)
    s0 = np.bincount(bin_idx, weights=w, minlength=g)
    s1 = np.bincount(bin_idx, weights=w * u, minlength=g)
    s2 = np.bincount(bin_idx, weights=w * u * u, minlength=g)
    # prefix sums for O(1) group statistics
    p0 = np.concatenate([[0.0], np.cumsum(s0)])
    p1 = np.concatenate([[0.0], np.cumsum(s1)])
    p2 = np.concatenate([[0.0], np.cumsum(s2)])

    def group_cost(a: int, b: int) -> tuple[float, float]:
        """Bins [a, b): (min cost over grid centroids, best centroid)."""
        wsum = p0[b] - p0[a]
        if wsum <= 0:
            return 0.0, grid[min(a, g - 1)]
        mean = (p1[b] - p1[a]) / wsum
        c = grid[int(np.clip(np.round(mean * 127.0), -127, 127)) + 127]
        cost = (p2[b] - p2[a]) - 2.0 * c * (p1[b] - p1[a]) + c * c * wsum
        return float(cost), float(c)

    # cost[a, b] for all a < b; g=255 so this is 32k entries, each O(1).
    cost = np.full((g + 1, g + 1), np.inf)
    cent = np.zeros((g + 1, g + 1))
    for a in range(g):
        for b in range(a + 1, g + 1):
            cost[a, b], cent[a, b] = group_cost(a, b)

    # dp[j, b] = min cost covering bins [0, b) with j levels.
    dp = np.full((k_levels + 1, g + 1), np.inf)
    parent = np.full((k_levels + 1, g + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    for j in range(1, k_levels + 1):
        for b in range(j, g + 1):
            # previous cut a: bins [a, b) form the j-th group
            cand = dp[j - 1, j - 1:b] + cost[j - 1:b, b]
            a_rel = int(np.argmin(cand))
            dp[j, b] = cand[a_rel]
            parent[j, b] = (j - 1) + a_rel
    levels = []
    b = g
    for j in range(k_levels, 0, -1):
        a = parent[j, b]
        levels.append(cent[a, b])
        b = a
    return np.sort(np.array(levels))


def round_to_int8(levels: np.ndarray) -> np.ndarray:
    """Naive alternative to DP: round each Lloyd-Max level to the grid."""
    return np.clip(np.round(levels * 127.0), -127, 127) / 127.0


# ------------------------------------------------------------------ pipeline

def codebooks(x_cal: np.ndarray, bits: int, scale_mode: str = "max",
              iters: int = 100) -> dict[str, np.ndarray]:
    """Fit all four codebooks on calibration activations x_cal."""
    s = per_token_scale(x_cal, scale_mode)
    u, w = normalize(x_cal, s)
    uni = uniform_levels(bits)
    lm, _ = lloyd_max(u, np.ones_like(w), uni, iters)
    swlm, _ = lloyd_max(u, w, uni, iters)
    return {
        "uniform": uni,
        "lloyd_max": lm,
        "sw_lm": swlm,
        "sw_lm_int8": dp_int8_codebook(u, w, bits),
        "sw_lm_rounded": round_to_int8(swlm),
    }


def evaluate(x: np.ndarray, books: dict[str, np.ndarray],
             scale_mode: str = "max") -> dict[str, float]:
    """Reconstruction MSE of each codebook on activations x."""
    s = per_token_scale(x, scale_mode)
    return {name: reconstruction_mse(x, s, lv) for name, lv in books.items()}


def quantize(x: np.ndarray, s: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Dequantized reconstruction of x under per-token scales."""
    u = x / s[:, None]
    return levels[assign(u.ravel(), levels)].reshape(x.shape) * s[:, None]
