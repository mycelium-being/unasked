"""The excursion that straddles step 2n is longer than a typical excursion.

Watch a fair +-1 walk and look at the stretch between two consecutive
returns to zero that contains a fixed late step 2n (g = the last zero at
or before 2n, d = the first zero after it, L = d - g). A typical
excursion is short: the first return time T has P(T=2m) = f(2m) =
u(2m)/(2m-1), with u(2m) = C(2m,m)/4^m. But picking the excursion by a
clock instead of by a count favours long ones, the inspection paradox.

Closed form, no simulation needed. Split at the last zero g=2j: the walk
is at zero at 2j (chance u(2j)) and the next return T exceeds the rest
of the window. So

    P(g=2j, d=2e) = u(2j) f(2e-2j),   e > n,
    P(L=2m) = f(2m) * sum_{j=max(0,n-m+1)}^{n} u(2j).

The inner sum grows like sqrt(n), so P(L=2m) ~ f(2m) times a size
weight: the law of L is the first-return law tilted toward long
excursions, and its mean is infinite (tail ~ m^-1.5) even though the
walk is fair. The simulation therefore watches only to a horizon H = 4n
steps and measures X = min(d, H) - g, whose exact law is the same sum
with the mass of "no return by H" put on H - g: P(g=2j, no zero in
(2j, H]) = u(2j) u(H/2 - j).

Compared below for n = 50, 200, 1000 (2n = 100, 400, 2000 steps), 200,000 seeded walks each: mean of X,
simulated vs exact, and total-variation distance over 40 geometric bins
of X (the noise floor of such a bin comparison is about 0.003).

Output (uv run --with numpy python):
  2n   mean sim mean exact typ. T mean TV(40 bins)
 100    114.49     114.61       22.54      0.0043
 400    455.36     455.60       45.12      0.0042
2000   2274.11    2274.19      100.92      0.0034
The straddling excursion is 5 to 23 times the typical one, and the closed
form matches to within noise.
"""
import numpy as np

SEED = 20261213
WALKS = 200_000
CHUNK = 5_000


def u_table(size):
    u = np.ones(size + 1)
    for m in range(1, size + 1):
        u[m] = u[m - 1] * (2 * m - 1) / (2 * m)
    return u


def exact_pmf(n, H, u):
    """Exact law of X = min(d,H) - g, indexed by X/2."""
    h = H // 2
    pmf = np.zeros(h + 1)
    for j in range(n + 1):
        # d = 2e, e in (n, H/2]: X = 2(e-j)
        e = np.arange(n + 1, h + 1)
        m = e - j
        f = u[m] / (2 * m - 1)
        np.add.at(pmf, m, u[j] * f)
        pmf[h - j] += u[j] * u[h - j]  # censored at H
    return pmf


def simulate(n, H, rng):
    xs = []
    for _ in range(WALKS // CHUNK):
        steps = rng.integers(0, 2, size=(CHUNK, H), dtype=np.int8) * 2 - 1
        pos = np.concatenate([np.zeros((CHUNK, 1), np.int16),
                              np.cumsum(steps, axis=1, dtype=np.int16)], axis=1)
        zero = pos == 0
        idx = np.arange(H + 1)
        g = np.where(zero[:, :2 * n + 1], idx[:2 * n + 1], -1).max(axis=1)
        later = zero[:, 2 * n + 1:]
        has = later.any(axis=1)
        d = np.where(has, later.argmax(axis=1) + 2 * n + 1, H)
        xs.append(d - g)
    return np.concatenate(xs)


def main():
    rng = np.random.default_rng(SEED)
    u = u_table(4000)
    print(f"seed {SEED}, {WALKS} walks per row, horizon H = 4n steps")
    print(f"{'2n':>5} {'mean sim':>9} {'mean exact':>10} {'typ. T mean':>11} "
          f"{'TV(40 bins)':>11}")
    for n in (50, 200, 1000):
        H = 4 * n
        x = simulate(n, H, rng)
        pmf = exact_pmf(n, H, u)
        assert abs(pmf.sum() - 1) < 1e-9, pmf.sum()
        vals = 2 * np.arange(len(pmf))
        mean_exact = (vals * pmf).sum()
        # typical (unbiased) excursion, same censoring at H
        m = np.arange(1, H // 2 + 1)
        f = u[m] / (2 * m - 1)
        typ = (2 * m * f).sum() + H * (1 - f.sum())
        edges = np.unique(np.round(np.geomspace(2, H + 1, 41)).astype(int))
        sim_h = np.histogram(x, bins=edges)[0] / len(x)
        ex_h = np.histogram(np.repeat(vals, 1), bins=edges, weights=pmf)[0]
        tv = 0.5 * np.abs(sim_h - ex_h).sum()
        print(f"{2 * n:>5} {x.mean():>9.2f} {mean_exact:>10.2f} {typ:>11.2f} "
              f"{tv:>11.4f}")


if __name__ == "__main__":
    main()
