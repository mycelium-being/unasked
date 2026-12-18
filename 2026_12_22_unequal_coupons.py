"""Coupons with unequal odds: a sticker album where some stickers are rare.

Each draw yields coupon i with probability p_i. How many draws until all n have
been seen? With equal odds the answer is n*H_n (H_n the harmonic number). When
some coupons are rare they set the wait, and n*H_n badly undercounts: the
rarest alone forces at least 1/p_min draws.

Two exact formulas, both for the expected number of draws E.
1. Integral (Poissonization). Run the draws at the times of a rate-1 Poisson
   process. Coupon i then shows up at an Exp(p_i) time, independently, so all
   are collected by time t with probability prod_i (1 - e^{-p_i t}). The
   Poissonized wait has the same mean as the draw count (the clock rate is 1),
   so E = int_0^inf (1 - prod_i (1 - e^{-p_i t})) dt (Flajolet-Gardy-Thimonier).
   Quadrature here: t = e^s, Simpson on s in [-30, 30], 400,001 points.
2. Inclusion-exclusion. With J a nonempty set of coupons, P(J) = sum of p_j,
   the wait until some coupon of J appears has mean 1/P(J). The wait for all =
   max of the first-seen times, and min-max inclusion-exclusion gives
   E = sum over nonempty J of (-1)^{|J|+1} / P(J), summed in Fractions (the
   alternating sum cancels catastrophically in floats). Subsets with equal
   integer weight are merged by a signed-count DP, so 2^15 subsets are cheap.
Control: uniform odds must reproduce n*H_n exactly.

Simulation: seed 0, 20,000 collections per (weighting, n). Exact process: with
set S still missing, the wait for a new coupon is Geometric(P(S)) and the one
found is i in S with probability p_i/P(S). z = (mean - exact) / (sd/sqrt(R)),
sample sd.

Weightings: uniform; Zipf p_i ~ 1/i; geometric p_i ~ 2^-i. n = 5, 10, 15.
Prediction (stated before the run): for n = 10 the Zipf expectation is more
than twice the uniform n*H_n = 29.29; the two formulas agree to 1e-9; every
simulation within 3 standard errors.
Output (uv run --with numpy python, 1.0 s):
  weights   n    exact (sum)       integral  rel diff    1/p_min     sim mean      z
  uniform   5        11.4167        11.4167   9.5e-12        5.0      11.3997  -0.48
  uniform  10        29.2897        29.2897   9.5e-12       10.0      29.2646  -0.32
  uniform  15        49.7734        49.7734   9.5e-12       15.0      49.7186  -0.44
     zipf   5        17.5555        17.5555   9.5e-12       11.4      17.6182  +0.86
     zipf  10        56.2463        56.2463   9.5e-12       29.3      55.9715  -1.39
     zipf  15       108.3099       108.3099   9.5e-12       49.8     108.4643  +0.44
geometric   5        37.0843        37.0843   9.5e-12       31.0      36.8322  -1.27
geometric  10      1223.7978      1223.7978   9.5e-12     1023.0    1218.5049  -0.79
geometric  15     39198.6137     39198.6137   9.5e-12    32767.0   39254.0422  +0.25
  Zipf/uniform at n=10: 56.2463 / 29.2897 = 1.920
Verdict: formulas agree (9.5e-12), worst |z| 1.39, uniform control exact.
Prediction PARTLY MISSED: the ">2x uniform" claim failed, the ratio is 1.92.
The exact wait always exceeds 1/p_min, by 1.1x (geometric) to 1.9x (Zipf).
"""
import time
from fractions import Fraction
from math import lcm

import numpy as np

T0 = time.time()


def weights(kind, n):
    if kind == "uniform":
        return [1] * n
    if kind == "zipf":
        L = lcm(*range(1, n + 1))
        return [L // i for i in range(1, n + 1)]
    return [2 ** (n - i) for i in range(1, n + 1)]


def exact_ie(w):
    W = sum(w)
    acc = {0: 0}  # subset weight -> signed count of (-1)^{|J|+1}
    for x in w:
        new = dict(acc)
        for s, c in acc.items():
            new[s + x] = new.get(s + x, 0) - c if s else new.get(s + x, 0) + 1
        acc = new
    return W * sum(Fraction(c, s) for s, c in acc.items() if s and c)


def exact_int(p):
    s = np.linspace(-30.0, 30.0, 400_001)
    t = np.exp(s)
    prod = np.ones_like(t)
    for q in p:
        prod *= -np.expm1(-q * t)
    f = (1.0 - prod) * t
    h = s[1] - s[0]
    return h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())


def simulate(p, R, rng):
    n = len(p)
    miss = np.ones((R, n), bool)
    tot = np.zeros(R)
    for _ in range(n):
        pm = np.where(miss, p, 0.0)
        q = pm.sum(1)
        tot += rng.geometric(q)
        u = rng.random(R) * q
        pick = (np.cumsum(pm, 1) < u[:, None]).sum(1)
        pick = np.minimum(pick, n - 1)
        miss[np.arange(R), pick] = False
    return tot


rng = np.random.default_rng(0)
print(f"{'weights':>9} {'n':>3} {'exact (sum)':>14} {'integral':>14} {'rel diff':>9} {'1/p_min':>10} {'sim mean':>12} {'z':>6}")
res, worst_rel, worst_z = {}, 0.0, 0.0
for kind in ("uniform", "zipf", "geometric"):
    for n in (5, 10, 15):
        w = weights(kind, n)
        W = sum(w)
        p = np.array([x / W for x in w])
        e = exact_ie(w)
        ef = float(e)
        ei = exact_int(p)
        rel = abs(ei - ef) / ef
        if kind == "uniform":
            assert e == n * sum(Fraction(1, k) for k in range(1, n + 1)), "control failed"
        sim = simulate(p, 20_000, rng)
        z = (sim.mean() - ef) / (sim.std(ddof=1) / np.sqrt(len(sim)))
        worst_rel, worst_z = max(worst_rel, rel), max(worst_z, abs(z))
        res[(kind, n)] = ef
        print(f"{kind:>9} {n:>3} {ef:14.4f} {ei:14.4f} {rel:9.1e} {W / w[-1] if kind != 'uniform' else n:10.1f} {sim.mean():12.4f} {z:+6.2f}")
r10 = res[("zipf", 10)] / res[("uniform", 10)]
print(f"Zipf/uniform at n=10: {res[('zipf', 10)]:.4f} / {res[('uniform', 10)]:.4f} = {r10:.3f}")
print(f"run time {time.time() - T0:.1f} s")
print(f"largest relative disagreement between formulas {worst_rel:.2e}; largest |z| {worst_z:.2f}")
