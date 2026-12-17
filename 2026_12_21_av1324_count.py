"""Counting permutations that avoid 1324, the one length-4 pattern nobody can count.

A permutation avoids 1324 when no four entries, read left to right, have the
relative order low, high, mid, top (values in the order 1,3,2,4). Of the
three Wilf classes of length-4 patterns, 1234 and 1342 have exact counting
formulas (Gessel 1990 for 1234; Bona 1997 for 1342). 1324 has none: the terms
are known by computation only, and the growth rate is known only between
bounds. Claims, not checked here (sources from the brief):
  - estimate of the growth rate ~ 11.600 (Conway, Guttmann, Zinn-Justin,
    "1324-avoiding permutations revisited", Adv. Appl. Math. 96, 2018,
    arXiv 1709.01248);
  - proved bounds 10.27 <= growth <= 13.5 (Bevan, Brignall, Elvey Price,
    Pantone, "A structural characterisation of Av(1324) and new bounds on
    its growth rate", arXiv 1711.10325; the 13.5 improves Bona's 13.74).
The ratio a(n+1)/a(n) is only an estimate of growth; it creeps up slowly from
below, so at n <= 13 it sits well under 11.6.

Two independent counts of Av_n(1324):
  1. brute force: all n! permutations, containment test in O(n^2) (for each
     pair j<k with p[j]>p[k] as the "3","2": a smaller entry before j and a
     larger entry after k).
  2. generating tree: every avoider of length n arises from one of length
     n-1 by inserting the largest entry n somewhere. Inserting n at position
     pos creates a 1324 exactly when the entries before pos contain a 132
     (n plays the 4). So the children of a permutation are positions
     0..L-1 where L is the shortest prefix length containing a 132 (or n-1+1
     if none). a(n) is the sum of these counts over the avoiders of n-1, so
     only length n-1 needs enumerating.
Control: the same two methods on 1234 (inserting n creates 1234 iff the
prefix contains 123), checked against Gessel's exact formula
  a(n) = 2 sum_k C(2k,k) C(n,k)^2 (3k^2+2k+1-n-2kn) / ((k+1)^2 (k+2) (n-k+1)),
whose first terms 1,2,6,23,103,513,2761 must match before 1324 runs.

Output of the default run (73.8 s total; tree 1324 n<=13 took 39.9 s):
  n   Av(1234) tree   Gessel         Av(1324) tree   brute
  1               1             1               1  1
  2               2             2               2  2
  3               6             6               6  6
  4              23            23              23  23
  5             103           103             103  103
  6             513           513             513  513
  7            2761          2761            2762  2762
  8           15767         15767           15793  15793
  9           94359         94359           94776  94776
 10          586590        586590          591950  591950
 11         3763290       3763290         3824112  -
 12        24792705      24792705        25431452  -
 13       167078577     167078577       173453058  -

  ratio a(n+1)/a(n), 1324: 2.000 3.000 3.833 4.478 4.981 5.384 5.718 6.001 6.246 6.460 6.650 6.820
  ratios non-decreasing: True; last 6.820 < 11.6: True
  disagreements: 0; last ratio 6.8204
Prediction held: counts agree wherever both reach (brute to n=10), 1234 matches Gessel to n=13,
ratios still rising and under 11.6. a(7)=2762 for 1324 is the first value differing from 1234 (2761).

Usage: uv run python this_file.py [--brute N] [--tree N]   (defaults below)
"""
import sys
import time
from fractions import Fraction
from itertools import permutations
from math import comb

BRUTE_MAX = 10
TREE_MAX = 13
for i, a in enumerate(sys.argv):
    if a == "--brute":
        BRUTE_MAX = int(sys.argv[i + 1])
    if a == "--tree":
        TREE_MAX = int(sys.argv[i + 1])

T0 = time.time()
PUBLISHED_RATE = 11.6


def gessel(n):
    s = sum(
        Fraction(comb(2 * k, k) * comb(n, k) ** 2 * (3 * k * k + 2 * k + 1 - n - 2 * k * n),
                 (k + 1) ** 2 * (k + 2) * (n - k + 1))
        for k in range(n + 1)
    )
    return int(2 * s)


def has1324(p):
    n = len(p)
    pmin = [0] * n
    m = n + 1
    for i, v in enumerate(p):
        pmin[i] = m
        m = min(m, v)  # pmin[i] = min of entries before i
    smax = [0] * n
    m = 0
    for i in range(n - 1, -1, -1):
        smax[i] = m
        m = max(m, p[i])  # smax[i] = max of entries after i
    for j in range(n):
        for k in range(j + 1, n):
            if p[j] > p[k] and pmin[j] < p[k] and smax[k] > p[j]:
                return True
    return False


def has1234(p):
    # longest increasing subsequence >= 4 (patience, tails list)
    tails = []
    for v in p:
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(v)
            if len(tails) >= 4:
                return True
        else:
            tails[lo] = v
    return False


def brute(n, test):
    return sum(1 for p in permutations(range(1, n + 1)) if not test(p))


def first_bad_132(p):
    """Shortest prefix length containing 132, or len(p)+1 if none."""
    m = len(p) + 1
    pmin = []
    for k, v in enumerate(p):
        # 132 ending at k: some j<k with p[j] > v and a smaller entry before j
        for j in range(1, k):
            if p[j] > v and pmin[j] < v:
                return k + 1
        pmin.append(m)
        m = min(m, v)
        # pmin[k] now = min before k (set before updating m)
    return len(p) + 1


def first_bad_123(p):
    a = b = len(p) + 5  # a = smallest end of an increasing 1, b = of an increasing pair
    for k, v in enumerate(p):
        if v > b:
            return k + 1
        if v > a:
            b = min(b, v)
        else:
            a = min(a, v)
    return len(p) + 1


def tree(nmax, first_bad):
    """a(1..nmax) by the insertion tree, depth first (no level held in memory);
    avoiders are enumerated only up to length nmax-1."""
    counts = {n: 0 for n in range(1, nmax + 1)}
    counts[1] = 1

    def walk(p):
        n = len(p) + 1  # the entry about to be inserted
        fb = first_bad(p)
        L = fb if fb <= len(p) else len(p) + 1
        counts[n] += L
        if n < nmax:
            for pos in range(L):
                walk(p[:pos] + (n,) + p[pos:])

    walk((1,))
    return counts


def main():
    # Gessel check against brute force first
    ok = [gessel(n) for n in range(1, 8)] == [1, 2, 6, 23, 103, 513, 2761]
    print("Gessel first terms 1,2,6,23,103,513,2761:", "match" if ok else "MISMATCH")
    if not ok:
        sys.exit(1)

    results = {}
    for label, test, fb in (("1234", has1234, first_bad_123), ("1324", has1324, first_bad_132)):
        bt = {}
        for n in range(1, BRUTE_MAX + 1):
            t = time.time()
            bt[n] = brute(n, test)
            print(f"  brute {label} n={n}: {bt[n]}  ({time.time() - t:.1f} s)", flush=True)
        t = time.time()
        tr = tree(TREE_MAX, fb)
        print(f"  tree  {label} n=1..{TREE_MAX} in {time.time() - t:.1f} s", flush=True)
        results[label] = (bt, tr)

    dis = 0
    for label, (bt, tr) in results.items():
        for n in bt:
            if bt[n] != tr[n]:
                dis += 1
                print(f"DISAGREE {label} n={n}: brute {bt[n]} tree {tr[n]}")
    for n in range(1, TREE_MAX + 1):
        if results["1234"][1][n] != gessel(n):
            dis += 1
            print(f"DISAGREE 1234 n={n}: tree {results['1234'][1][n]} Gessel {gessel(n)}")

    print("\n  n   Av(1234) tree   Gessel         Av(1324) tree   brute")
    for n in range(1, TREE_MAX + 1):
        b = results["1324"][0].get(n, "-")
        print(f"{n:3d}  {results['1234'][1][n]:>14d}  {gessel(n):>12d}  {results['1324'][1][n]:>14d}  {b}")
    t1324 = results["1324"][1]
    ratios = [t1324[n + 1] / t1324[n] for n in range(1, TREE_MAX)]
    print("\n  ratio a(n+1)/a(n), 1324:", " ".join(f"{r:.3f}" for r in ratios))
    rising = all(ratios[i] <= ratios[i + 1] for i in range(len(ratios) - 1))
    print(f"  ratios non-decreasing: {rising}; last {ratios[-1]:.3f} < {PUBLISHED_RATE}: {ratios[-1] < PUBLISHED_RATE}")
    print(f"  run time {time.time() - T0:.1f} s")
    print(f"disagreements: {dis}; last ratio {ratios[-1]:.4f}")


main()
