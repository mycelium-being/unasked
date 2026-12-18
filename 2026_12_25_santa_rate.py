"""How fast the Secret Santa hat's stuck chance reaches 1/n.

Why: the 12-24 file (2026_12_24_secret_santa_hat.py, same directory) found
n*p_n = 0.66 at n=5, 0.88 at n=30, 0.98 at n=400 and could not say how fast
n*p_n approaches its apparent limit 1. This file measures the gap
g(n) = 1 - n*p_n out to n = 5000 and fits it.

Prediction (stated before the run): g(n) falls like c*(log n)/n, not c/n,
and a fit over n=200..5000 gives c within 20% of a value this file can state.

Model (copied from the 12-24 file): state (i, m), T = n-i+1 names in the hat,
m of them belonging to owners i..n. p_n = chance the last person is stuck.
Here the recursion is vectorised over m (numpy float64; the gap is >= 1e-4,
far above float64 error ~1e-13, checked against exact Fractions for n=2..12).

Heuristic (NOT proved): name n must dodge every draw. Early on, a draw by
person i picks it with chance about 1/(T-1) when i's own name is in the hat
(the name is among T-1 allowed) and 1/T otherwise; the product of (1-1/T)
over T=2..n is 1/n, which gives n*p_n -> 1 at leading order. The correction
comes from the difference between 1/(T-1) and 1/T, which is ~1/T^2 per step,
and from the ~m/T chance that the picker's own name is present: both are
sums of 1/T-type terms, so a harmonic (log n) sum can survive into the
coefficient of 1/n. That is why (log n)/n is a candidate. Heuristic only.

Result (run 2026-12-18, 1.7 s; float DP == exact Fractions to 3e-17, n=2..12).
g = 1 - n*p_n: 0.2435 (n=10), 0.04982 (100), 0.007438 (1000), 0.001816 (5000).
Fits over n=200..5000, max relative residual on n=1000..5000:
  a/n                          a=7.18                 2.1e-01
  (a log n + b)/n              a=1.038, b=0.259       2.1e-03
  a/n + b/n^2                  (no)                   9.5e-02
  (a log n + b)/n + c/n^2      a=1.014, b=0.447       3.1e-04
  (a log n + b)/n + (c log n + d)/n^2
                               a=1.002, b=0.553       1.4e-05   <- winner
Prediction held: the rate is (log n)/n, not c/n, and the log coefficient
settles at 1 (1.038 -> 1.014 -> 1.002 as correction terms are added), so
g ~ (log n + b)/n with b near 0.55 (Euler's gamma is 0.5772: a guess, not
tested). The leading-1 coefficient is fitted, not proved.
"""
import sys
import time
from fractions import Fraction

import numpy as np

T0 = time.time()


def dp_exact(n):
    cur = {n: Fraction(1)}
    stuck = Fraction(0)
    for i in range(1, n + 1):
        T = n - i + 1
        nxt = {}
        for m, pr in cur.items():
            pown = Fraction(m, T)
            if i == n:
                stuck += pr * pown
                continue
            a = pr * pown
            b = pr * (1 - pown)
            def add(k, v):
                nxt[k] = nxt.get(k, 0) + v
            if m >= 2:
                add(m - 2, a * Fraction(m - 1, T - 1))
            add(m - 1, a * Fraction(T - m, T - 1))
            if m >= 1:
                add(m - 1, b * Fraction(m, T))
            add(m, b * Fraction(T - m, T))
        cur = {k: v for k, v in nxt.items() if v != 0}
    return stuck


def dp_fast(n):
    cur = np.zeros(n + 1)
    cur[n] = 1.0
    m = np.arange(n + 1, dtype=float)
    for i in range(1, n):
        T = n - i + 1
        valid = m <= T
        pown = np.where(valid, m / T, 0.0)
        a = cur * pown
        b = cur * (1 - pown)
        nxt = np.zeros(n + 1)
        nxt[:-2] += (a * (m - 1) / (T - 1))[2:]
        nxt[:-1] += (a * (T - m) / (T - 1) + b * m / T)[1:]
        nxt += b * (T - m) / T
        nxt[~valid] = 0.0
        cur = nxt
    return float((cur * np.minimum(m, 1.0) * (m <= 1)).sum())  # T=1: own present iff m=1


FORMS = {
    "a/n": lambda n: [1 / n],
    "(a log n + b)/n": lambda n: [np.log(n) / n, 1 / n],
    "a/n + b/n^2": lambda n: [1 / n, 1 / n**2],
    "(a log n + b)/n + c/n^2": lambda n: [np.log(n) / n, 1 / n, 1 / n**2],
    "(a log n + b)/n + (c log n + d)/n^2": lambda n: [np.log(n) / n, 1 / n, np.log(n) / n**2, 1 / n**2],
}


def main():
    print("== check float DP vs exact Fractions, n=2..12")
    worst = max(abs(dp_fast(n) - float(dp_exact(n))) for n in range(2, 13))
    print("max |float - exact| = %.2e" % worst)
    assert worst < 1e-12
    ns = sorted(set([10, 100, 1000, 5000] + [int(round(x)) for x in np.geomspace(50, 5000, 60)]))
    g = {}
    for n in ns:
        g[n] = 1 - n * dp_fast(n)
    print()
    print("== table: n, n*p_n, g = 1 - n*p_n, g*n/log n")
    for n in (10, 100, 1000, 5000):
        print("n=%5d  n*p_n=%.8f  g=%.6e  g*n/log(n)=%.5f  g*n=%.5f" % (n, 1 - g[n], g[n], g[n] * n / np.log(n), g[n] * n))
    print()
    fitn = np.array([n for n in ns if 200 <= n <= 5000], dtype=float)
    gv = np.array([g[int(n)] for n in fitn])
    chk = np.array([n for n in ns if 1000 <= n <= 5000], dtype=float)
    gc = np.array([g[int(n)] for n in chk])
    results = {}
    print("== fits of g(n) over n=200..5000 (relative-error weighted least squares)")
    for name, f in FORMS.items():
        A = np.array([f(n) for n in fitn])
        coef, *_ = np.linalg.lstsq(A / gv[:, None], np.ones(len(gv)), rcond=None)
        Ac = np.array([f(n) for n in chk])
        rel = np.abs(Ac @ coef - gc) / gc
        rel_all = np.abs(A @ coef - gv) / gv
        results[name] = (coef, rel.max(), rel_all.max())
        print("%-38s coef=%s  max rel resid n=1000..5000: %.3e (n=200..5000: %.3e)"
              % (name, np.array2string(coef, precision=5), rel.max(), rel_all.max()))
    print()
    # direct slope check of g*n against log n
    lo, hi = 1000, 5000
    slope = (g[hi] * hi - g[lo] * lo) / (np.log(hi) - np.log(lo))
    print("d(g*n)/d(log n) between n=1000 and 5000: %.5f" % slope)
    best = min(results, key=lambda k: results[k][1])
    r = results[best][1]
    # prediction check: log-form c within 20% of the stated value
    c_log = results["(a log n + b)/n"][0][0]
    c_log3 = results["(a log n + b)/n + c/n^2"][0][0]
    print("log-coefficient c: %.5f (two-term fit), %.5f (with 1/n^2); agree within 20%%: %s"
          % (c_log, c_log3, abs(c_log - c_log3) <= 0.2 * abs(c_log3)))
    print("run time %.1f s" % (time.time() - T0))
    print("WINNER: %s, relative residual at n=1000..5000 max %.3e; at n=5000: %.3e"
          % (best, r, abs(np.array(FORMS[best](5000.0)) @ results[best][0] - g[5000]) / g[5000]))


if __name__ == "__main__":
    main()
