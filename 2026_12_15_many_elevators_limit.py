"""With many elevators, how fast does the wrong-way chance fall to one half.

Setup as in 2026_12_14_elevator_why.py: floors 0..H, k cars cycling
independently with uniform phases, a person on floor h takes the first car
to arrive. Knuth (1969) showed P(down) -> 1/2 as k grows. How fast?

Why it is geometric: take h < H/2. A car arrives going up within 2h and down
within 2(H-h); the down part runs longer, so the only times a first arrival
can be down-and-not-matched-by-up are t in [2h, 2(H-h)]. There the survival
S(t) = 1 - (2h + t)/(2H) is linear, so the excess of down over up is
exactly S(2h)^k = (1 - 2h/H)^k, and

    d(k) = |P(down) - 1/2| = (1/2) (1 - 2h/H)^k.

Each extra car is one more independent chance that nothing arrives on the
short side before the long side opens, and independent chances multiply: the
gap shrinks by the constant factor (1 - 2h/H) per car (0.5 at h = H/4,
0.8 at h = H/10), not by a constant fraction of what is left in k.

This file simulates, computes yesterday's integral (20,000-point grid), and
fits log d(k) on the closed form (the grid integral floors near 1e-7) two ways: against k (geometric) and against
log k (power law). Simulation cannot see d below about 3 standard errors
(~0.003 at N = 200,000), so deep-tail cells (d far under noise) are
checked only for |sim - exact| < 3 se, and the fits use the closed form, which the grid integral matches to 1e-6.
200,000 seeded phase tuples per cell at every k, 48 cars included.

Output (uv run --with numpy python):
 h  k      sim    exact   se   |diff|/se      d_closed
 5  1   0.7484   0.7500 0.0010     1.67    2.500e-01
 5  2   0.6240   0.6250 0.0011     0.93    1.250e-01
 5  3   0.5641   0.5625 0.0011     1.44    6.250e-02
 5  6   0.5052   0.5078 0.0011     2.31    7.812e-03
 5 12   0.4987   0.5001 0.0011     1.26    1.221e-04
 5 24   0.5002   0.5000 0.0011     0.17    2.980e-08
 5 48   0.5003   0.5000 0.0011     0.28    1.776e-15
 2  1   0.9012   0.9000 0.0007     1.71    4.000e-01
 2  2   0.8207   0.8200 0.0009     0.80    3.200e-01
 2  3   0.7554   0.7560 0.0010     0.66    2.560e-01
 2  6   0.6305   0.6311 0.0011     0.52    1.311e-01
 2 12   0.5340   0.5344 0.0011     0.31    3.436e-02
 2 24   0.5035   0.5024 0.0011     0.99    2.361e-03
 2 48   0.5005   0.5000 0.0011     0.45    1.115e-05
h=5: fit vs k: slope -0.6931 (theory ln(1-2h/H) = -0.6931) resid 9.269e-29; vs log k: slope -9.234 resid 1.160e+02; straighter: k (geometric, Knuth)
h=2: fit vs k: slope -0.2231 (theory ln(1-2h/H) = -0.2231) resid 6.607e-30; vs log k: slope -2.973 resid 1.202e+01; straighter: k (geometric, Knuth)
all cells under 3 se: True; fitted exponent (h=5) per car = 0.5000
"""
import numpy as np

SEED = 20261215
N = 200_000
H = 20
FLOORS = (5, 2)  # H/4 and H/10
KS = (1, 2, 3, 6, 12, 24, 48)
GRID = 20_000


def sim(h, k, rng):
    ph = rng.uniform(0, 2 * H, size=(N, k))
    t_up = (h - ph) % (2 * H)
    t_dn = (2 * H - h - ph) % (2 * H)
    t = np.minimum(t_up, t_dn)
    idx = t.argmin(axis=1)
    rows = np.arange(N)
    return (t_dn[rows, idx] < t_up[rows, idx]).mean()


def exact(h, k):
    a, b = 2 * h, 2 * (H - h)
    dt = b / GRID
    t = (np.arange(GRID) + 0.5) * dt
    s = 1 - (np.minimum(t, a) + np.minimum(t, b)) / (2 * H)
    return float((k / (2 * H) * s ** (k - 1)).sum() * dt)


def fit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef, float(((A @ coef - y) ** 2).sum())


def main():
    rng = np.random.default_rng(SEED)
    print(" h  k      sim    exact   se   |diff|/se      d_closed")
    ok = True
    ex = {}
    for h in FLOORS:
        for k in KS:
            s, e = sim(h, k, rng), exact(h, k)
            se = max(np.sqrt(e * (1 - e) / N), 1e-12)
            z = abs(s - e) / se
            ok &= z < 3
            ex[(h, k)] = 0.5 * (1 - 2 * h / H) ** k  # closed form; grid is only good to ~1e-6
            ok &= abs(e - 0.5 - ex[(h, k)]) < 1e-6 or abs(e - 0.5 + ex[(h, k)]) < 1e-6
            print(f"{h:2d} {k:2d} {s:8.4f} {e:8.4f} {se:.4f} {z:8.2f} {ex[(h, k)]:12.3e}")
    for h in FLOORS:
        ks = np.array([k for k in KS if k >= 2], float)
        y = np.log([ex[(h, int(k))] for k in ks])
        (bk, _), rk = fit(ks, y)
        (bl, _), rl = fit(np.log(ks), y)
        print(f"h={h}: fit vs k: slope {bk:.4f} (theory ln(1-2h/H) = "
              f"{np.log(1 - 2 * h / H):.4f}) resid {rk:.3e}; "
              f"vs log k: slope {bl:.3f} resid {rl:.3e}; straighter: "
              f"{'k (geometric, Knuth)' if rk < rl else 'log k (power law)'}")
    print(f"all cells under 3 se: {ok}; fitted exponent (h=5) per car = "
          f"{np.exp(fit(np.array([k for k in KS if k >= 2], float), np.log([ex[(5, k)] for k in KS if k >= 2]))[0][0]):.4f}")


if __name__ == "__main__":
    main()
