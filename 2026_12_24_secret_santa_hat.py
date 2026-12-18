"""The Secret Santa hat, drawn one by one.

The hat looks fair and is not. n people draw names in order 1..n. Person i
draws uniformly from the names still in the hat; a draw of their own name goes
back and they draw again, so person i's pick is uniform over the OTHER names
left. If the hat holds only person i's own name, the draw is stuck (and the
whole thing restarts). That can only happen to person n, when name n is the
last one left.

Prediction (stated before the run): p_n (chance of being stuck) falls roughly
like 1/n with n*p_n between 0.2 and 0.6 by n = 30; the finished assignment
given no restart is not uniform over derangements, TV distance above 0.01 at
n = 5, shrinking as n grows.

Why (i, m) is a sufficient state. At the start of person i's turn the hat holds
T = n-i+1 names. Let m be how many of them belong to owners i..n (owners still
to draw, person i included). Every earlier draw was by someone outside i..n and
treated all names of owners i..n alike, so given m the present ones are a
uniform m-subset of those owners: person i's own name is present with
probability m/T. Transitions (i < n):
  own present (m/T): pick among T-1 others; a later owner's name w.p. (m-1)/(T-1)
      -> next state m' = m-2, an earlier owner's name w.p. (T-m)/(T-1) -> m' = m-1
  own absent (1-m/T): pick among T names; a later owner's w.p. m/T -> m' = m-1,
      an earlier owner's w.p. (T-m)/T -> m' = m
At i = n (T = 1): own present -> stuck; absent -> done. Start is (1, n).
Stuck iff name n survives the first n-1 draws.

Result (run 2026-12-18, 1.3 s). Brute force == DP exactly, n=2..9. p_3=1/4,
p_4=5/36, p_5=19/144, p_6=203/1800, p_10=160127/2116800. Simulation z at
n=5,10,20: +0.22, +1.58, -1.00 (largest 1.58, consistent).
n*p_n: 0.659 (5), 0.756 (10), 0.841 (20), 0.879 (30), 0.950 (100), 0.971 (200),
0.984 (400): it rises toward 1, slowly (gap 0.050, 0.029, 0.016: roughly
(log n)/n-sized, not 1/n^2). Not settled by n=30 and not 0.2-0.6; the
prediction's 1/n rate held, its constant was wrong (the limit looks like 1,
by extrapolation only, not proved).
TV distance given no restart: n=3 0.1667, 4 0.1183 (11/93), 5 0.1265,
6 0.1245, 7 0.1223, 8 0.1209: above 0.01 everywhere, but flat near 0.12, not
visibly shrinking. n=4 most likely (4,1,2,3) 6/31, least (2,3,4,1) 2/31.
"""
import itertools
import math
import sys
import time
from fractions import Fraction

import numpy as np

T0 = time.time()


def brute(n):
    """Return (p_stuck, {derangement tuple: weight}) over every draw path."""
    dist = {}
    stuck = Fraction(0)

    def rec(i, hat, w, perm):
        nonlocal stuck
        opts = [x for x in hat if x != i]
        if not opts:
            stuck += w
            return
        w2 = w / len(opts)
        for x in opts:
            rec(i + 1, hat - {x}, w2, perm + (x,)) if i < n else None
            if i == n:
                dist[perm + (x,)] = dist.get(perm + (x,), Fraction(0)) + w2

    rec(1, frozenset(range(1, n + 1)), Fraction(1), ())
    return stuck, dist


def dp(n, num=Fraction):
    """p_n by the (i, m) recursion; num is Fraction or float."""
    cur = {n: num(1)}
    stuck = num(0)
    for i in range(1, n + 1):
        T = n - i + 1
        nxt = {}
        for m, pr in cur.items():
            pown = num(m) / T
            if i == n:
                stuck += pr * pown
                continue
            def add(k, v):
                nxt[k] = nxt.get(k, num(0)) + v
            a = pr * pown
            add(m - 2, a * num(m - 1) / (T - 1)) if m >= 2 else None
            add(m - 1, a * num(T - m) / (T - 1))
            b = pr * (1 - pown)
            add(m - 1, b * num(m) / T) if m >= 1 else None
            add(m, b * num(T - m) / T)
        cur = {k: v for k, v in nxt.items() if v != 0}
    return stuck


def simulate(n, N, rng):
    avail = np.ones((N, n), dtype=bool)
    stuck = np.zeros(N, dtype=bool)
    rows = np.arange(N)
    for i in range(n):
        mask = avail.copy()
        mask[:, i] = False
        cnt = mask.sum(1)
        stuck |= cnt == 0
        k = (rng.random(N) * np.maximum(cnt, 1)).astype(int)
        cs = mask.cumsum(1)
        pick = (cs <= k[:, None]).sum(1)
        pick = np.minimum(pick, n - 1)
        ok = ~stuck
        avail[rows[ok], pick[ok]] = False
    return stuck.mean()


def main():
    print("== p_n exact: brute force (a) vs dynamic programme (b)")
    bf = {}
    dists = {}
    for n in range(2, 10):
        p, d = brute(n)
        bf[n] = p
        dists[n] = d
    exact = {}
    for n in range(2, 13):
        exact[n] = dp(n)
    allsame = True
    for n in range(2, 13):
        tag = ""
        if n in bf:
            same = bf[n] == exact[n]
            allsame &= same
            tag = "  brute==dp: %s" % same
        print("n=%2d  p_n = %s  = %.10f%s" % (n, exact[n], float(exact[n]), tag))
    print("(a) == (b) exactly for n=2..9: %s" % allsame)
    print()
    print("== n*p_n, float DP")
    fl = {n: dp(n, float) for n in range(2, 31)}
    for n in range(2, 31):
        print("n=%2d  p_n=%.8f  n*p_n=%.8f" % (n, fl[n], n * fl[n]))
    big = {n: dp(n, float) for n in (100, 200, 400)}
    for n, v in big.items():
        print("n=%3d  n*p_n=%.8f" % (n, n * v))
    a, b, c = (n * big[n] for n in (100, 200, 400))
    r1, r2 = 2 * b - a, 2 * c - b
    print("Richardson (1/n): 200/100 -> %.7f ; 400/200 -> %.7f" % (r1, r2))
    print("Richardson-2 (1/n^2): %.7f" % ((4 * r2 - r1) / 3))
    print()
    print("== simulation, 200000 draws each")
    rng = np.random.default_rng(20261224)
    zmax = 0.0
    for n in (5, 10, 20):
        N = 200000
        ph = simulate(n, N, rng)
        p = float(dp(n, float))
        z = (ph - p) / math.sqrt(p * (1 - p) / N)
        zmax = max(zmax, abs(z))
        print("n=%2d  sim=%.5f  exact=%.5f  z=%+.2f" % (n, ph, p, z))
    print()
    print("== distribution over derangements given no stuck draw")
    for n in range(3, 9):
        d = dists[n]
        tot = sum(d.values())
        D = len(d)
        cond = {k: v / tot for k, v in d.items()}
        tv = sum(abs(v - Fraction(1, D)) for v in cond.values()) / 2
        print("n=%d  derangements=%d  TV from uniform = %s = %.6f" % (n, D, tv, float(tv)))
        if n == 4:
            hi = max(cond, key=cond.get)
            lo = min(cond, key=cond.get)
            print("   n=4 most likely  %s  %s" % (hi, cond[hi]))
            print("   n=4 least likely %s  %s" % (lo, cond[lo]))
            for k in sorted(cond):
                print("     %s  %s" % (k, cond[k]))
    print()
    print("run time %.1f s" % (time.time() - T0))
    print("largest simulation |z| = %.3f" % zmax)


if __name__ == "__main__":
    main()
