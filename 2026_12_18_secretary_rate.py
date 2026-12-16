"""The secretary rule, and how fast its win chance falls to 1/e.

n candidates arrive in random order. Rule(r): skip the first r-1, then take the
first one better than everything seen so far (the last one if none is).
Exact win chance, for r >= 2: the best candidate sits at position i >= r with
chance 1/n; it is taken iff the best of the first i-1 sits among the first r-1
(chance (r-1)/(i-1)), because otherwise an earlier one beats the skipped ones
and is taken first. Sum over i:
    P(n,r) = ((r-1)/n) * sum_{i=r}^{n} 1/(i-1),   and P(n,1) = 1/n.
With x = r/n this is a Riemann sum of  -x ln x  on [0,1], maximal at x = 1/e
with value 1/e. So r*(n) ~ n/e and P*(n) -> 1/e.
For each n = 3..2000, r* is found by an exact scan over r using cumulative
harmonic sums (no loop over pairs); P* - 1/e is recorded, times n.
Simulation: seed 0, 200,000 random orders at n = 10 and n = 100 with r*(n).
The next-order term is read from the data (n*excess range), not derived.
Prediction (stated before running): |r* - n/e| < 1 for all n, P* > 1/e for all
n, and n*(P*-1/e) bounded in (0.05, 0.5).

Output (uv run --with numpy python):
  n   r*   P*       r*-n/e   n*(P*-1/e)
    3    2 0.500000 +0.8964 0.3964
    5    3 0.433333 +1.1606 0.3273
   10    4 0.398690 +0.3212 0.3081
   20    8 0.384209 +0.6424 0.3266
   50   19 0.374275 +0.6060 0.3198
  100   38 0.371043 +1.2121 0.3163
  200   74 0.369461 +0.4241 0.3162
  500  185 0.368512 +1.0603 0.3164
 1000  369 0.368196 +1.1206 0.3162
 2000  737 0.368037 +1.2411 0.3161
max |r*-n/e| over n=3..2000: 1.3153
min P*-1/e: 1.580e-04  (all > 0: True)
n=1000..2000 n*excess range: 0.3160 .. 0.3163
sim n=10 r*=4: win 0.39920 exact 0.39869 se 0.00109 z +0.46
sim n=100 r*=38: win 0.37122 exact 0.37104 se 0.00108 z +0.16
range of n*(P*-1/e) over n=3..2000: 0.3081 .. 0.3964
Verdict: P*>1/e held for all n and n*excess stayed in 0.308..0.396, settling near 0.316 (falls like 1/n). The cutoff claim FAILED: max |r*-n/e| = 1.3153 > 1 (r* sits about +0.4..+1.3 above n/e, never below). Simulation within 0.5 se of exact at both n.
"""
import numpy as np

E = np.e
N_MAX = 2000
C = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, N_MAX + 1))])  # C[m]=H_m


def best(n):
    r = np.arange(2, n + 1)
    p = (r - 1) / n * (C[n - 1] - C[r - 2])
    p = np.concatenate([[1.0 / n], p])  # r = 1 first
    k = int(np.argmax(p))
    return k + 1, float(p[k])


ns = np.arange(3, N_MAX + 1)
rs = np.zeros(len(ns), int)
ps = np.zeros(len(ns))
for j, n in enumerate(ns):
    rs[j], ps[j] = best(int(n))
dev = rs - ns / E
exc = ps - 1 / E
nex = ns * exc

print("  n   r*   P*       r*-n/e   n*(P*-1/e)")
for n in (3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000):
    j = n - 3
    print(f"{n:5d} {rs[j]:4d} {ps[j]:.6f} {dev[j]:+.4f} {nex[j]:.4f}")
print(f"max |r*-n/e| over n=3..2000: {np.abs(dev).max():.4f}")
print(f"min P*-1/e: {exc.min():.3e}  (all > 0: {bool((exc > 0).all())})")
print(f"n=1000..2000 n*excess range: {nex[997:].min():.4f} .. {nex[997:].max():.4f}")


def sim(n, r, trials=200_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((trials, n))
    thr = x[:, : r - 1].max(axis=1) if r > 1 else np.full(trials, -1.0)
    ok = x[:, r - 1 :] > thr[:, None]
    ok[:, -1] = True  # forced to take the last
    pick = ok.argmax(axis=1) + (r - 1)
    return (pick == x.argmax(axis=1)).mean()


for n in (10, 100):
    r, p = best(n)
    w = sim(n, r)
    se = np.sqrt(p * (1 - p) / 200_000)
    print(f"sim n={n} r*={r}: win {w:.5f} exact {p:.5f} se {se:.5f} z {(w-p)/se:+.2f}")
print(f"range of n*(P*-1/e) over n=3..2000: {nex.min():.4f} .. {nex.max():.4f}")
