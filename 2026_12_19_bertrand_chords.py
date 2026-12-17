"""Bertrand's chord: "a random chord" is a choice of measure, and the choice is the answer.

Unit circle. A chord whose midpoint sits at distance d from the centre has
length L = 2*sqrt(1-d^2), so L > sqrt(3) (the inscribed equilateral triangle's
side) iff d < 1/2. Four meanings of "random", four answers:

M1 two endpoints uniform on the circle. The angle between them is uniform on
   [0, pi], L = 2 sin(theta/2). P(L > sqrt 3) = P(theta > 2pi/3) = 1/3.
   CDF of length: F(l) = (2/pi) arcsin(l/2).
M2 uniform d on [0,1] (uniform line: a uniform radius, a uniform point on it).
   P(d < 1/2) = 1/2.  F(l) = P(d > s) = 1 - s, with s = sqrt(1 - l^2/4).
M3 midpoint uniform in the disc. d has density 2d, P(d < 1/2) = 1/4.
   F(l) = P(d > s) = 1 - s^2 = l^2/4.
M4 a point uniform in the disc and a uniform direction through it. A fixed
   line is hit with chance proportional to its chord length, so the density of
   d is M2's (uniform) times L(d), renormalised: (4/pi) sqrt(1-d^2), since
   the integral of 2 sqrt(1-d^2) over [0,1] is pi/2. Then
   P(d < 1/2) = (2/pi) [ d sqrt(1-d^2) + arcsin d ] at d=1/2 = (2/pi)(sqrt3/4 + pi/6)
              = 1/3 + sqrt(3)/(2 pi) = 0.60899...
   (Cross-check by integrating over the point's radius r and direction phi:
   d = r|sin phi|, same value.)  F(l) = 1 - G(s), G(x) = (2/pi)[x sqrt(1-x^2) + arcsin x].
   The derived value matches the prediction stated in the brief.

Jaynes (1973, "The Well-Posed Problem") argued that only M2 is invariant under
translation and scale of the circle, so that "no information about the circle's
position or size" picks 1/2. That is his claim; the sampling below does not
test it, and nobody has to accept it.

Simulation: seed 0, 1,000,000 chords per method, vectorized numpy. For each
method the sampled tail rate is compared to its closed form (z = (hat p - p)/se,
se = sqrt(p(1-p)/n)), and the length histogram (20 bins on [0,2]) to the exact
bin mass from the CDFs (z per bin, binomial se).
Prediction (stated before running): all four tail rates within 3 se of
1/3, 1/2, 1/4, 0.6090, and all 80 bin z-scores below about 4 in size.

Output (uv run --with numpy python):
  method        exact     sampled   se        z
  M1 endpoints  0.333333  0.334231  0.000471  +1.90
  M2 radius     0.500000  0.499376  0.000500  -1.25
  M3 midpoint   0.250000  0.250476  0.000433  +1.10
  M4 point+dir  0.608998  0.609356  0.000488  +0.73
  length histogram vs exact bin mass:
  M1 endpoints  bins 20, mass sum 1.000000, worst bin 19 [1.9,2.0) z +1.74
  M2 radius     bins 20, mass sum 1.000000, worst bin 16 [1.6,1.7) z +2.95
  M3 midpoint   bins 20, mass sum 1.000000, worst bin 16 [1.6,1.7) z -3.21
  M4 point+dir  bins 20, mass sum 1.000000, worst bin 5 [0.5,0.6) z -2.62
  run time 0.4 s
  largest |z| over 4 tail rates and 80 bins: 3.21
Verdict: all four tail rates within 3 se (largest |z| 1.90); worst of 80 bins |z| 3.21, expected
by chance (about 11% for the max of 80). Prediction held; the 12-20 file opens a new rule.
"""
import time

import numpy as np

T0 = time.time()
N = 1_000_000
SQ3 = np.sqrt(3.0)
rng = np.random.default_rng(0)


def m1():
    a = rng.uniform(0, 2 * np.pi, N)
    b = rng.uniform(0, 2 * np.pi, N)
    return 2 * np.abs(np.sin((a - b) / 2))


def m2():
    return 2 * np.sqrt(1 - rng.uniform(0, 1, N) ** 2)


def m3():
    d2 = rng.uniform(0, 1, N)  # r^2 uniform => point uniform in disc
    return 2 * np.sqrt(1 - d2)


def m4():
    r = np.sqrt(rng.uniform(0, 1, N))
    phi = rng.uniform(0, np.pi, N)
    d = r * np.abs(np.sin(phi))
    return 2 * np.sqrt(1 - d * d)


def G(x):
    return (2 / np.pi) * (x * np.sqrt(1 - x * x) + np.arcsin(x))


def s_of(l):
    return np.sqrt(np.clip(1 - l * l / 4, 0, 1))


CDF = {
    "M1 endpoints": lambda l: (2 / np.pi) * np.arcsin(l / 2),
    "M2 radius": lambda l: 1 - s_of(l),
    "M3 midpoint": lambda l: l * l / 4,
    "M4 point+dir": lambda l: 1 - G(s_of(l)),
}
GEN = {"M1 endpoints": m1, "M2 radius": m2, "M3 midpoint": m3, "M4 point+dir": m4}
EXACT = {
    "M1 endpoints": 1 / 3,
    "M2 radius": 1 / 2,
    "M3 midpoint": 1 / 4,
    "M4 point+dir": 1 / 3 + SQ3 / (2 * np.pi),
}

edges = np.linspace(0, 2, 21)
print("method        exact     sampled   se        z")
zmax = 0.0
hist_lines = []
for name in GEN:
    L = GEN[name]()
    p = EXACT[name]
    # the closed form must also agree with its own CDF at sqrt 3
    assert abs((1 - CDF[name](SQ3)) - p) < 1e-12, name
    ph = float(np.mean(L > SQ3))
    se = np.sqrt(p * (1 - p) / N)
    z = (ph - p) / se
    zmax = max(zmax, abs(z))
    print(f"{name:13s} {p:.6f}  {ph:.6f}  {se:.6f}  {z:+.2f}")
    cnt, _ = np.histogram(L, bins=edges)
    mass = np.diff(CDF[name](edges))
    zb = (cnt - N * mass) / np.sqrt(N * mass * (1 - mass))
    k = int(np.argmax(np.abs(zb)))
    zmax = max(zmax, float(np.abs(zb).max()))
    hist_lines.append(
        f"{name:13s} bins 20, mass sum {mass.sum():.6f}, worst bin {k} "
        f"[{edges[k]:.1f},{edges[k+1]:.1f}) z {zb[k]:+.2f}"
    )
print("length histogram vs exact bin mass:")
print("\n".join(hist_lines))
print(f"run time {time.time() - T0:.1f} s")
print(f"largest |z| over 4 tail rates and 80 bins: {zmax:.2f}")
