"""Benchmark tables for swlm-lab. Run: python benchmarks/bench_swlm.py

All ratios are reconstruction MSE relative to the uniform grid on a
held-out eval set, unless stated otherwise. Fixed seeds throughout.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swlm_lab.core import (codebooks, evaluate, gen_activations, gen_mixture,
                           lloyd_max, normalize, per_token_scale, quantize,
                           rotate, uniform_levels, weighted_mse)

NAMES = ["uniform", "lloyd_max", "sw_lm", "sw_lm_int8", "sw_lm_rounded"]


def ratios(ev):
    return "  ".join(f"{n}={ev[n] / ev['uniform']:.4f}" for n in NAMES)


def rotated(rng, tokens=3000, channels=256, **kw):
    return rotate(gen_activations(rng, tokens, channels, **kw))


def main():
    t0 = time.time()

    print("== 1. Rotated activations (outlier x30 on 2% channels), by bits ==")
    rng = np.random.default_rng(0)
    for bits in (2, 3, 4):
        x, xe = rotated(rng), rotated(rng)
        ev = evaluate(xe, codebooks(x, bits))
        print(f"bits={bits}  uni_mse={ev['uniform']:.4f}  {ratios(ev)}")

    print("\n== 2. Outlier scale sweep (3-bit, rotated) ==")
    rng = np.random.default_rng(1)
    for os_ in (1, 3, 10, 30, 100):
        x = rotated(rng, outlier_scale=os_)
        xe = rotated(rng, outlier_scale=os_)
        ev = evaluate(xe, codebooks(x, 3))
        print(f"outlier_scale={os_:>3}  {ratios(ev)}")

    print("\n== 3. Scale-shape coupling: outlier_amp_spread (3-bit, rotated) ==")
    rng = np.random.default_rng(2)
    for spread in (0.0, 0.5, 1.0, 1.5, 2.0):
        x = rotated(rng, outlier_amp_spread=spread)
        xe = rotated(rng, outlier_amp_spread=spread)
        ev = evaluate(xe, codebooks(x, 3))
        print(f"amp_spread={spread:.1f}  {ratios(ev)}")

    print("\n== 4. Amplitude alone, no shape coupling: token_scale_spread (3-bit) ==")
    rng = np.random.default_rng(3)
    for spread in (0.0, 0.5, 1.0, 2.0):
        x = rotated(rng, token_scale_spread=spread)
        xe = rotated(rng, token_scale_spread=spread)
        ev = evaluate(xe, codebooks(x, 3))
        print(f"token_spread={spread:.1f}  {ratios(ev)}")

    print("\n== 5. Controlled mixture: big_scale sweep (3-bit, no rotation) ==")
    rng = np.random.default_rng(4)
    for bs in (1, 2, 5, 10):
        x = gen_mixture(rng, 3000, 256, big_scale=bs)
        xe = gen_mixture(rng, 3000, 256, big_scale=bs)
        ev = evaluate(xe, codebooks(x, 3))
        print(f"big_scale={bs:>2}  {ratios(ev)}")

    print("\n== 6. Iteration trace: weighted MSE, SW-LM vs unweighted LM ==")
    rng = np.random.default_rng(5)
    x = gen_mixture(rng, 3000, 256, big_scale=5)
    s = per_token_scale(x)
    u, w = normalize(x, s)
    uni = uniform_levels(3)
    _, hist_sw = lloyd_max(u, w, uni)
    # unweighted iterations, but score each iterate on the true weighted MSE
    levels, hist_lm_unw = uni.copy(), []
    for _ in range(30):
        levels, _ = lloyd_max(u, np.ones_like(w), levels, iters=1)
        hist_lm_unw.append(weighted_mse(u, w, levels))
    for i in (0, 1, 2, 3, 5, 10, len(hist_sw) - 1):
        lm = hist_lm_unw[min(i, len(hist_lm_unw) - 1)] if i else weighted_mse(u, w, uni)
        print(f"iter={i:>2}  sw_lm={hist_sw[min(i, len(hist_sw)-1)]:.5f}  "
              f"lloyd_max(weighted score)={lm:.5f}")

    print("\n== 7. Calibration size (3-bit, amp_spread=1.0, rotated) ==")
    rng = np.random.default_rng(6)
    xe = rotated(rng, outlier_amp_spread=1.0)
    for cal in (50, 200, 1000, 3000):
        x = rotated(rng, tokens=cal, outlier_amp_spread=1.0)
        ev = evaluate(xe, codebooks(x, 3))
        print(f"cal_tokens={cal:>4}  {ratios(ev)}")

    print("\n== 8. Calibration/eval shift (3-bit, rotated) ==")
    rng = np.random.default_rng(7)
    for cal_kw, ev_kw, label in [
        (dict(outlier_amp_spread=0.0), dict(outlier_amp_spread=1.5),
         "cal spread 0 -> eval 1.5"),
        (dict(outlier_amp_spread=1.5), dict(outlier_amp_spread=0.0),
         "cal spread 1.5 -> eval 0"),
        (dict(outlier_scale=10), dict(outlier_scale=30),
         "cal outlier x10 -> eval x30"),
        (dict(outlier_scale=30), dict(outlier_scale=10),
         "cal outlier x30 -> eval x10"),
    ]:
        x = rotated(rng, **cal_kw)
        xe = rotated(rng, **ev_kw)
        ev = evaluate(xe, codebooks(x, 3))
        print(f"{label:<28}  {ratios(ev)}")

    print("\n== 9. INT8 restriction: DP exact vs rounded Lloyd (amp_spread=1.5) ==")
    rng = np.random.default_rng(8)
    for bits in (2, 3, 4):
        x = rotated(rng, outlier_amp_spread=1.5)
        xe = rotated(rng, outlier_amp_spread=1.5)
        ev = evaluate(xe, codebooks(x, bits))
        print(f"bits={bits}  {ratios(ev)}  "
              f"dp_vs_rounded={ev['sw_lm_int8'] / ev['sw_lm_rounded']:.4f}  "
              f"dp_vs_swlm={ev['sw_lm_int8'] / ev['sw_lm']:.4f}")

    print("\n== 10. Per-token scale definition (3-bit, rotated, amp_spread=1.0) ==")
    rng = np.random.default_rng(9)
    x = rotated(rng, outlier_amp_spread=1.0)
    xe = rotated(rng, outlier_amp_spread=1.0)
    for mode in ("max", "pct", "rms"):
        ev = evaluate(xe, codebooks(x, 3, scale_mode=mode), scale_mode=mode)
        print(f"scale={mode:<4}  uni_mse={ev['uniform']:.4f}  {ratios(ev)}")

    print("\n== 11. Downstream linear layer y = xW (amp_spread=1.0, rotated) ==")
    rng = np.random.default_rng(10)
    x = rotated(rng, outlier_amp_spread=1.0)
    xe = rotated(rng, outlier_amp_spread=1.0)
    wmat = rng.standard_normal((256, 256)) / np.sqrt(256)
    y = xe @ wmat
    s = per_token_scale(xe)
    for bits in (2, 3, 4):
        books = codebooks(x, bits)
        parts = []
        for n in NAMES:
            yq = quantize(xe, s, books[n]) @ wmat
            rel = np.mean((y - yq) ** 2) / np.mean(y ** 2)
            cos = float(np.sum(y * yq) / np.sqrt(np.sum(y**2) * np.sum(yq**2)))
            parts.append(f"{n}: rel_mse={rel:.4f} cos={cos:.4f}")
        print(f"bits={bits}  " + "  ".join(parts))

    print("\n== 12. Channel count (3-bit, rotated default) ==")
    rng = np.random.default_rng(11)
    for d in (64, 256, 1024):
        x = rotated(rng, tokens=1500, channels=d)
        xe = rotated(rng, tokens=1500, channels=d)
        ev = evaluate(xe, codebooks(x, 3))
        print(f"channels={d:>4}  {ratios(ev)}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
