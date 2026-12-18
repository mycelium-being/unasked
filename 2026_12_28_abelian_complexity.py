"""Abelian complexity of five automatic words, counted exactly.

Why: after the Sidon sets in the primes, a rule about how much the letter
content of a word's blocks can vary. rho(n) is the number of distinct
letter-count vectors among all length-n blocks of a word (a block's vector
says how many of each letter it holds, order forgotten). All five words are
binary, so a vector is fixed by the count of one letter and rho(n) is the
number of distinct block sums.

Words: Thue-Morse, Fibonacci, period-doubling, Rudin-Shapiro, regular
paperfolding, each read from a long prefix; n = 1..300.

Predictions (stated before the run, p=0.5):
 (a) Thue-Morse: rho(n)=2 for odd n and 3 for even n, every n in 1..300.
 (b) Fibonacci: rho(n)=2 for every n in 1..300 (it is Sturmian).
 (c) Period-doubling: rho takes only the values 2 and 3 on 1..300 and is
     not periodic with any period <= 50.
 (d) Rudin-Shapiro: rho is unbounded on 1..300, and max_{n<=N} rho(n)/sqrt(N)
     stays between 0.5 and 3 for N = 50, 100, 200, 300.
 (e) Regular paperfolding: rho is bounded by 5 on 1..300.

Methods: (1) numpy prefix sums over a prefix of 2**18 letters; the block sum
at i is a difference of prefix sums; distinct values counted by bincount.
(2) independent: plain Python lists over a prefix of 2**17 (half), the set
of differences of a shifted pair of prefix-sum lists, built with no numpy.
Stability: method (1) at 2**17 vs 2**18; largest n where rho changed.

Run: uv run --with numpy python <this file>
"""
import operator
import time
from itertools import accumulate

import numpy as np

NMAX = 300
L1 = 2 ** 18
L2 = 2 ** 17


def popcount(a):
    c = np.zeros_like(a)
    x = a.copy()
    while x.any():
        c += x & 1
        x >>= 1
    return c


def subst(rules, length):
    w = [0]
    while len(w) < length:
        w = [c for x in w for c in rules[x]]
    return np.array(w[:length], dtype=np.int64)


def word(name, length):
    k = np.arange(length, dtype=np.int64)
    if name == "Thue-Morse":
        return popcount(k) & 1
    if name == "Fibonacci":
        return subst({0: [0, 1], 1: [0]}, length)
    if name == "period-doubling":
        return subst({0: [0, 1], 1: [0, 0]}, length)
    if name == "Rudin-Shapiro":  # 1 stands for letter -1, 0 for +1
        return popcount(k & (k >> 1)) & 1
    if name == "paperfolding":
        j = k + 1
        low = j & -j
        b = (j // low - 1) // 2  # j = 2^a (2b+1)
        return (b % 2 == 0).astype(np.int64)
    raise ValueError(name)


NAMES = ["Thue-Morse", "Fibonacci", "period-doubling", "Rudin-Shapiro",
         "paperfolding"]


def rho_numpy(w):
    P = np.concatenate([[0], np.cumsum(w)])
    out = []
    for n in range(1, NMAX + 1):
        d = P[n:] - P[:-n]
        out.append(int(np.count_nonzero(np.bincount(d))))
    return out


def rho_plain(w):
    P = [0] + list(accumulate(int(x) for x in w))
    out = []
    for n in range(1, NMAX + 1):
        out.append(len(set(map(operator.sub, P[n:], P[:-n]))))
    return out


def runs(r):
    s, i = [], 0
    while i < len(r):
        j = i
        while j + 1 < len(r) and r[j + 1] == r[i]:
            j += 1
        s.append(f"{r[i]}" + (f"x[{i+1}..{j+1}]" if j > i else f"@{i+1}"))
        i = j + 1
    return " ".join(s)


def main():
    t0 = time.time()
    R, dis, stab = {}, 0, {}
    for nm in NAMES:
        w = word(nm, L1)
        r1 = rho_numpy(w)
        r_half = rho_numpy(w[:L2])
        r2 = rho_plain(w[:L2])
        d = sum(a != b for a, b in zip(r_half, r2))
        dis += d
        ch = [n + 1 for n in range(NMAX) if r1[n] != r_half[n]]
        stab[nm] = max(ch) if ch else 0
        R[nm] = r1
        print(f"== {nm}: max rho = {max(r1)}; method disagreements = {d}; "
              f"largest n changed on prefix doubling = {stab[nm]}")
        print("   rho(n), runs (value@n or valuex[a..b]):")
        print("   " + runs(r1))
    print(f"total method disagreements: {dis}")

    tm, fb, pd, rs, pf = (R[n] for n in NAMES)
    a_ok = all(tm[n - 1] == (2 if n % 2 else 3) for n in range(1, NMAX + 1))
    a_bad = [n for n in range(1, NMAX + 1) if tm[n - 1] != (2 if n % 2 else 3)]
    b_ok = set(fb) == {2}
    vals = set(pd)
    per = [p for p in range(1, 51)
           if all(pd[n] == pd[n + p] for n in range(NMAX - p))]
    c_ok = vals <= {2, 3} and not per
    Ns = [50, 100, 200, 300]
    mx = {N: max(rs[:N]) for N in Ns}
    ratios = {N: mx[N] / N ** 0.5 for N in Ns}
    d_ok = (mx[300] > 5 and mx[50] < mx[100] < mx[200] < mx[300]
            and all(0.5 <= v <= 3 for v in ratios.values()))
    e_ok = max(pf) <= 5

    def v(ok):
        return "HELD" if ok else "MISSED"
    print(f"(a) {v(a_ok)}: Thue-Morse n violating odd2/even3: "
          f"{a_bad[:10] if a_bad else 'none'} ({len(a_bad)} of 300)")
    print(f"(b) {v(b_ok)}: Fibonacci values seen {sorted(set(fb))}")
    print(f"(c) {v(c_ok)}: period-doubling values {sorted(vals)}; "
          f"periods <=50 that fit: {per if per else 'none'}")
    print(f"(d) {v(d_ok)}: Rudin-Shapiro max rho by N "
          f"{mx}; max/sqrt(N) = "
          f"{ {N: round(x, 3) for N, x in ratios.items()} }")
    print(f"(e) {v(e_ok)}: paperfolding max rho = {max(pf)}")
    print(f"run time {time.time()-t0:.1f} s")
    return 0 if dis == 0 else 1


raise SystemExit(main())

# Output of the run (2026-12-18; full rho(n) runs print from the file):
# Thue-Morse max rho 3; Fibonacci 2; period-doubling 6; Rudin-Shapiro 47;
# paperfolding 10. Method disagreements 0; prefix-doubling changes 0 for all.
# (a) HELD: Thue-Morse violations none (0 of 300)
# (b) HELD: Fibonacci values seen [2]
# (c) MISSED: period-doubling values [2, 3, 4, 5, 6]; periods <=50 that fit: none
# (d) HELD: Rudin-Shapiro max rho by N {50: 19, 100: 23, 200: 39, 300: 47};
#     max/sqrt(N) = {50: 2.687, 100: 2.3, 200: 2.758, 300: 2.714}
# (e) MISSED: paperfolding max rho = 10
# run time 6.2 s
