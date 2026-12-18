"""Sidon sets in the primes, counted exactly.

Why: after Litt's game (words in coin flips), a rule about additive structure
in the primes. A set S is Sidon when all sums a+b (a<=b) are distinct,
equivalently all positive differences a-b are distinct. s(n) is the size of
the largest Sidon subset of the first n primes.

Prediction (stated before the run, p=0.5): s(n) grows like c*sqrt(n) with
s(40)/sqrt(40) between 1.3 and 2.0, and the greedy set (take each prime in
order if it keeps the set Sidon) is optimal for at most half of n in 1..40.

Methods: (1) branch and bound on a difference bitmask. s(n) is s(n-1) or
s(n-1)+1, so each n is one yes/no question: is there a Sidon set of size
s(n-1)+1 containing p_n among the first n primes? Exact. (2) Independent
verifier: every witness is checked with a plain set of pairwise sums.
(3) Brute force over all subsets for n <= BRUTE, which must equal (1).

Run: uv run --with numpy python <this file>
"""
import math
import time

import numpy as np

N = 40
BRUTE = 18


def primes(n):
    out, k = [], 2
    while len(out) < n:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out


P = primes(N)


def is_sidon_plain(S):
    sums = [a + b for i, a in enumerate(S) for b in S[i:]]
    return len(sums) == len(set(sums))


def extend(S, mask, x):
    """New diff mask after adding x to S, or None if Sidon breaks."""
    for s in S:
        d = abs(x - s)
        if mask >> d & 1:
            return None
        mask |= 1 << d
    return mask


def find(n, k):
    """A Sidon set of size k within P[:n] containing P[n-1], or None."""
    cands = P[:n - 1][::-1]  # decreasing
    m0 = 0
    start = [P[n - 1]]

    def dfs(S, mask, i):
        if len(S) == k:
            return list(S)
        if len(S) + (len(cands) - i) < k:
            return None
        for j in range(i, len(cands)):
            if len(S) + (len(cands) - j) < k:
                return None
            m = extend(S, mask, cands[j])
            if m is not None:
                S.append(cands[j])
                r = dfs(S, m, j + 1)
                if r:
                    return r
                S.pop()
        return None

    return dfs(start, m0, 0)


def greedy(n):
    S = []
    for p in P[:n]:
        if is_sidon_plain(S + [p]):
            S.append(p)
    return len(S)


def brute(n):
    """Max Sidon subset size over all 2^n subsets (sum-set check)."""
    best = 0
    for m in range(1 << n):
        c = bin(m).count("1")
        if c <= best:
            continue
        S = [P[i] for i in range(n) if m >> i & 1]
        if is_sidon_plain(S):
            best = c
    return best


def main():
    t0 = time.time()
    s, wit, done = [0], [[]], 0
    for n in range(1, N + 1):
        r = find(n, s[-1] + 1)
        if r:
            s.append(s[-1] + 1)
            wit.append(sorted(r))
        else:
            s.append(s[-1])
            wit.append(wit[-1])
        done = n
        if time.time() - t0 > 50:
            print(f"STOPPED at n={n}: 50 s budget")
            break
    agree = 0
    bn = min(BRUTE, done)
    for n in range(1, bn + 1):
        if brute(n) == s[n]:
            agree += 1
    print(f"{'n':>2} {'s(n)':>4} {'greedy':>6} {'s/sqrt n':>8}  witness")
    gopt = 0
    for n in range(1, done + 1):
        assert is_sidon_plain(wit[n]) and len(wit[n]) == s[n]
        assert all(x in P[:n] for x in wit[n])
        g = greedy(n)
        gopt += g == s[n]
        print(f"{n:>2} {s[n]:>4} {g:>6} {s[n]/math.sqrt(n):>8.3f}  {wit[n]}")
    ratio = s[done] / math.sqrt(done)
    held = 1.3 <= ratio <= 2.0 and gopt <= done / 2
    print(f"brute force agrees with branch and bound at {agree}/{bn} values of n")
    print(f"greedy optimal at {gopt}/{done}; s({done})/sqrt({done}) = {ratio:.3f}")
    print(f"run time {time.time()-t0:.1f} s")
    print(f"prediction {'HELD' if held else 'DID NOT HOLD'} (ratio in [1.3,2.0]: "
          f"{1.3 <= ratio <= 2.0}; greedy optimal at most half: {gopt <= done/2})")


main()
