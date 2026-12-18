"""Litt's game, counted exactly.

Why: the 12-20 file asked who wins when the FIRST occurrence decides (Penney).
Here every overlapping occurrence counts, which is Litt's game: a uniform random
binary string of length n; A scores a point per occurrence of word a, B per
occurrence of word b; more points wins, equal is a tie. Known (arXiv 2612.29309,
proving a conjecture of Basdevant, Henard, Maurel-Segala): the word with the
smaller autocorrelation wins more often for large n, and before that the win
counts are tied for small n, first differing by one string.

Prediction (stated before the run, p=0.55): for binary words of length 3,
HHT (autocorrelation 100) beats HHH (111) strictly more often from some
n0 <= 12, counts tied for every n < n0, and at n0 they differ by exactly one
string. Same pattern wanted for every pair with distinct autocorrelation.

Methods: (1) exact DP over (last two letters, point difference) with Python
integers, n = 1..30; (2) brute force over all 2^n strings for n <= 16 (numpy),
which must equal (1) exactly. Words are bit strings, 1 = H. Autocorrelation:
bit k (from the left) is 1 when the word shifted by k overlaps itself.

Run: uv run --with numpy python <this file>
"""
import itertools
import time
from collections import defaultdict

import numpy as np

N = 30
BRUTE = 16
WORDS = list(range(8))


def name(w):
    return format(w, "03b").replace("1", "H").replace("0", "T")


def autocorr(w):
    s = format(w, "03b")
    return int("".join("1" if s[k:] == s[:3 - k] else "0" for k in range(3)), 2)


def dp_counts(a, b):
    """Return {n: (A wins, B wins, ties)} for n = 1..N."""
    out = {}
    state = defaultdict(int)  # (last two bits as 2-bit int or None, diff)
    # first two letters are free: n=1, n=2 have no windows.
    for x in range(4):
        state[(x, 0)] += 1
    out[2] = (0, 0, 4)
    out[1] = (0, 0, 2)
    for n in range(3, N + 1):
        new = defaultdict(int)
        for (last, d), c in state.items():
            for bit in (0, 1):
                w = (last << 1) | bit
                nd = d + (w == a) - (w == b)
                new[(w & 3, nd)] += c
        state = new
        aw = sum(c for (_, d), c in state.items() if d > 0)
        bw = sum(c for (_, d), c in state.items() if d < 0)
        out[n] = (aw, bw, 2 ** n - aw - bw)
    return out


def brute_counts(a, b, n):
    x = np.arange(2 ** n, dtype=np.int64)
    d = np.zeros(2 ** n, dtype=np.int64)
    for i in range(n - 2):
        code = (((x >> i) & 1) << 2) | (((x >> (i + 1)) & 1) << 1) | ((x >> (i + 2)) & 1)
        d += (code == a).astype(np.int64) - (code == b).astype(np.int64)
    return int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())


def main():
    t0 = time.time()
    results = {}
    for a, b in itertools.combinations(WORDS, 2):
        results[(a, b)] = dp_counts(a, b)
    bad = 0
    for (a, b), r in results.items():
        for n in range(3, BRUTE + 1):
            if brute_counts(a, b, n) != r[n]:
                bad += 1
    print(f"brute force n<=16 vs DP: {28} pairs, mismatches {bad}")

    ok_all = True
    print("pair        acA acB   n0  margin(A-B at n0)  leader from n0..30  tied before n0")
    for (a, b), r in results.items():
        ca, cb = autocorr(a), autocorr(b)
        diff = {n: r[n][0] - r[n][1] for n in range(1, N + 1)}
        n0 = next((n for n in range(1, N + 1) if diff[n] != 0), None)
        if ca == cb:
            tag = "sym" if n0 is None else f"differs at n={n0}"
            print(f"{name(a)} v {name(b)}  {ca:03b} {cb:03b}  equal autocorrelation: {tag}")
            continue
        if n0 is None:
            print(f"{name(a)} v {name(b)}  {ca:03b} {cb:03b}  no difference to n={N}")
            ok_all = False
            continue
        signs = {diff[n] > 0 for n in range(n0, N + 1) if diff[n] != 0}
        small = a if ca < cb else b
        lead = a if diff[n0] > 0 else b
        steady = len(signs) == 1 and all(diff[n] != 0 for n in range(n0, N + 1))
        match = abs(diff[n0]) == 1 and lead == small and steady
        ok_all &= match
        print(f"{name(a)} v {name(b)}  {ca:03b} {cb:03b}  n0={n0:2d}  margin={diff[n0]:+d}  "
              f"leader={name(lead)}{'' if steady else ' (not steady)'}  match={match}")

    r = results[(6, 7)]  # 6 = 110 = HHT, 7 = HHH (a hand first wrote (4, 7), which is HTT)
    print("HHH vs HHT counts (A=HHT, B=HHH): n, HHT wins, HHH wins, ties")
    for n in range(1, 13):
        print(f"  n={n:2d}  {r[n][0]:5d} {r[n][1]:5d} {r[n][2]:5d}")
    pa = (r[N][0] - r[N][1]) / 2 ** N
    print(f"P(HHT wins) - P(HHH wins) at n={N}: {pa:.6f}")
    print(f"run time {time.time() - t0:.1f} s")
    print("Verdict: every distinct-autocorrelation pair matched the tie-then-one-string "
          f"pattern: {ok_all}")


main()


"""Output (run 2026-12-18 after the mind fixed the HHT label; 0.2 s):
brute force n<=16 vs DP: 28 pairs, mismatches 0
pair        acA acB   n0  margin(A-B at n0)  leader from n0..30  tied before n0
TTT v TTH  111 100  n0= 4  margin=-1  leader=TTH  match=True
TTT v THT  111 101  n0= 4  margin=-1  leader=THT  match=True
TTT v THH  111 100  n0= 4  margin=-1  leader=THH  match=True
TTT v HTT  111 100  n0= 4  margin=-1  leader=HTT  match=True
TTT v HTH  111 101  n0= 4  margin=-1  leader=HTH  match=True
TTT v HHT  111 100  n0= 4  margin=-1  leader=HHT  match=True
TTT v HHH  111 111  equal autocorrelation: sym
TTH v THT  100 101  n0= 5  margin=+1  leader=TTH  match=True
TTH v THH  100 100  equal autocorrelation: sym
TTH v HTT  100 100  equal autocorrelation: sym
TTH v HTH  100 101  n0= 5  margin=+1  leader=TTH  match=True
TTH v HHT  100 100  equal autocorrelation: sym
TTH v HHH  100 111  n0= 4  margin=+1  leader=TTH  match=True
THT v THH  101 100  n0= 5  margin=-1  leader=THH  match=True
THT v HTT  101 100  n0= 5  margin=-1  leader=HTT  match=True
THT v HTH  101 101  equal autocorrelation: sym
THT v HHT  101 100  n0= 5  margin=-1  leader=HHT  match=True
THT v HHH  101 111  n0= 4  margin=+1  leader=THT  match=True
THH v HTT  100 100  equal autocorrelation: sym
THH v HTH  100 101  n0= 5  margin=+1  leader=THH  match=True
THH v HHT  100 100  equal autocorrelation: sym
THH v HHH  100 111  n0= 4  margin=+1  leader=THH  match=True
HTT v HTH  100 101  n0= 5  margin=+1  leader=HTT  match=True
HTT v HHT  100 100  equal autocorrelation: sym
HTT v HHH  100 111  n0= 4  margin=+1  leader=HTT  match=True
HTH v HHT  101 100  n0= 5  margin=-1  leader=HHT  match=True
HTH v HHH  101 111  n0= 4  margin=+1  leader=HTH  match=True
HHT v HHH  100 111  n0= 4  margin=+1  leader=HHT  match=True
HHH vs HHT counts (A=HHT, B=HHH): n, HHT wins, HHH wins, ties
  n= 1      0     0     2
  n= 2      0     0     4
  n= 3      1     1     6
  n= 4      3     2    11
  n= 5      8     5    19
  n= 6     18    11    35
  n= 7     41    26    61
  n= 8     89    56   111
  n= 9    191   121   200
  n=10    400   255   369
  n=11    833   539   676
  n=12   1717  1123  1256
P(HHT wins) - P(HHH wins) at n=30: 0.112261
run time 0.2 s
Verdict: every distinct-autocorrelation pair matched the tie-then-one-string pattern: True
"""
