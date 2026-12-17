"""Penney's ante: a game where every choice is beaten by another.

Two players each pick a pattern of n tosses of a fair coin; the coin is tossed
until one pattern appears, and that player wins. "Beats" is not transitive:
like rock-paper-scissors made of coin tosses, no first pick is safe, and the
second player, who sees it, can always reply with better than even odds.

Conway's leading number: for patterns X, Y of equal length n, XY = sum over
k = 1..n of 2^(k-1) when the last k tosses of X equal the first k tosses of Y
(read the 1 bits as H). Then the odds that B appears before A are
    (AA - AB) : (BB - BA).
(Conway's proof sketch: casino of fair bets on each pattern; the two
equal-expectation equations at the stopping time give that ratio. Not
re-derived here; the Markov solve below is the independent check.)

Reply rule (n = 3): if the first player picks abc, the second picks
(not b) a b. Claimed optimal for all eight picks, with best odds from 2:1
(against HTH, THT) to 7:1 (against HHH, TTT).

Generalization, stated as a claim to check (Guibas-Odlyzko): the same holds
for n >= 4. This file runs n = 4 exactly by both methods and prints the
minimum best-reply probability for n = 3 and n = 4.

Exact methods, both with fractions.Fraction: Conway's formula, and an
independent absorbing-chain solve (state = longest suffix of the tosses so
far that is a prefix of either pattern; Gaussian elimination). Simulation:
seed 0, 200,000 games, 256 tosses each, one shared stream, the first
appearance of each of the 8 patterns decides all 28 unordered pairs
(pairs share tosses, so their z-scores are correlated).
Prediction (stated before running): reply rule optimal for all 8 picks, best
odds 2:1..7:1, zero Conway/Markov disagreements, simulation within 3 se.

Output (uv run --with numpy python):
  n = 3: P(column pattern appears before row pattern); rows = first player's pick
           TTT    TTH    THT    THH    HTT    HTH    HHT    HHH
    TTT      -  0.500  0.600  0.600  0.875  0.583  0.700  0.500
    TTH  0.500      -  0.333  0.333  0.750  0.375  0.500  0.300
    THT  0.400  0.667      -  0.500  0.500  0.500  0.625  0.417
    THH  0.400  0.667  0.500      -  0.500  0.500  0.250  0.125
    HTT  0.125  0.250  0.500  0.500      -  0.500  0.667  0.400
    HTH  0.417  0.625  0.500  0.500  0.500      -  0.667  0.400
    HHT  0.300  0.500  0.375  0.750  0.333  0.333      -  0.500
    HHH  0.500  0.700  0.583  0.875  0.600  0.600  0.500      -
  best reply per first pick (n = 3):
    TTT -> HTT  P = 7/8 = 0.8750  odds 7:1  rule HTT optimal
    TTH -> HTT  P = 3/4 = 0.7500  odds 3:1  rule HTT optimal
    THT -> TTH  P = 2/3 = 0.6667  odds 2:1  rule TTH optimal
    THH -> TTH  P = 2/3 = 0.6667  odds 2:1  rule TTH optimal
    HTT -> HHT  P = 2/3 = 0.6667  odds 2:1  rule HHT optimal
    HTH -> HHT  P = 2/3 = 0.6667  odds 2:1  rule HHT optimal
    HHT -> THH  P = 3/4 = 0.7500  odds 3:1  rule THH optimal
    HHH -> THH  P = 7/8 = 0.8750  odds 7:1  rule THH optimal
  reply rule optimal for 8/8 picks
  minimum best-reply probability: n=3 2/3 = 0.6667; n=4 9/14 = 0.6429
  simulation: 28 pairs, worst TTT vs TTH: exact 0.5000 sampled 0.4983 z -1.54
  run time 0.3 s
  Conway/Markov disagreements: n=3 0, n=4 0; largest |z| 1.54
Verdict: reply rule optimal 8/8, best odds 2:1 to 7:1, 0 disagreements, worst |z| 1.54.
Prediction held for n=3. Not in the prediction: at n=4 the minimum best reply is 9/14 (0.643),
below 2/3 but still above 1/2, so every pick still has a better reply.
"""
import time
from fractions import Fraction
from itertools import product

import numpy as np

T0 = time.time()


def lead(x, y):
    n = len(x)
    return sum(2 ** (k - 1) for k in range(1, n + 1) if x[-k:] == y[:k])


def conway(a, b):
    """P(b appears before a)."""
    wa, wb = lead(a, a) - lead(a, b), lead(b, b) - lead(b, a)
    return Fraction(wa, wa + wb)


def markov(a, b):
    """P(b appears before a) by solving the absorbing chain."""
    pre = {a[:i] for i in range(len(a))} | {b[:i] for i in range(len(b))}
    states = sorted(pre)
    idx = {s: i for i, s in enumerate(states)}
    m = len(states)
    M = [[Fraction(0)] * (m + 1) for _ in range(m)]  # (I - Q) x = r
    for s in states:
        i = idx[s]
        M[i][i] += 1
        for c in "01":
            t = s + c
            if t.endswith(b):
                M[i][m] += Fraction(1, 2)
            elif t.endswith(a):
                pass
            else:
                while t not in pre:
                    t = t[1:]
                M[i][idx[t]] -= Fraction(1, 2)
    for c in range(m):
        p = next(r for r in range(c, m) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [v / pv for v in M[c]]
        for r in range(m):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return M[idx[""]][m]


def pats(n):
    return ["".join(p) for p in product("01", repeat=n)]


def name(p):
    return p.replace("0", "T").replace("1", "H")


def exact(n):
    P = pats(n)
    table, bad = {}, 0
    for a in P:
        for b in P:
            if a != b:
                c, k = conway(a, b), markov(a, b)
                bad += c != k
                table[(a, b)] = c
    return P, table, bad


def best(P, table, a):
    return max((table[(a, b)], b) for b in P if b != a)


P3, T3, bad3 = exact(3)
P4, T4, bad4 = exact(4)

print("n = 3: P(column pattern appears before row pattern); rows = first player's pick")
print("      " + " ".join(f"{name(b):>6}" for b in P3))
for a in P3:
    print(f"{name(a):>5} " + " ".join(f"{'-':>6}" if a == b else f"{float(T3[(a, b)]):6.3f}" for b in P3))
print("best reply per first pick (n = 3):")
rule_ok = 0
for a in P3:
    p, b = best(P3, T3, a)
    rule = ("1" if a[1] == "0" else "0") + a[0] + a[1]
    ok = T3[(a, rule)] == p
    rule_ok += ok
    odds = p / (1 - p)
    print(f"  {name(a)} -> {name(b)}  P = {p} = {float(p):.4f}  odds {odds}:1  rule {name(rule)} {'optimal' if ok else 'NOT optimal'}")
m3 = min(best(P3, T3, a)[0] for a in P3)
m4 = min(best(P4, T4, a)[0] for a in P4)
print(f"reply rule optimal for {rule_ok}/8 picks")
print(f"minimum best-reply probability: n=3 {m3} = {float(m3):.4f}; n=4 {m4} = {float(m4):.4f}")

# simulation, n = 3
rng = np.random.default_rng(0)
G, L = 200_000, 256
x = rng.integers(0, 2, size=(G, L), dtype=np.uint8)
code = (x[:, :-2] * 4 + x[:, 1:-1] * 2 + x[:, 2:]).astype(np.uint8)
first = np.stack([np.where((code == c).any(1), (code == c).argmax(1), 10**6) for c in range(8)])
zmax, worst = 0.0, None
for i, a in enumerate(P3):
    for j, b in enumerate(P3):
        if i < j:
            fa, fb = first[i], first[j]
            dec = fa != fb
            ph = (fb < fa)[dec].mean()
            p = float(T3[(a, b)])
            z = (ph - p) / np.sqrt(p * (1 - p) / dec.sum())
            if abs(z) > abs(zmax):
                zmax, worst = z, (a, b, p, ph)
a, b, p, ph = worst
print(f"simulation: 28 pairs, worst {name(a)} vs {name(b)}: exact {p:.4f} sampled {ph:.4f} z {zmax:+.2f}")
print(f"run time {time.time() - T0:.1f} s")
print(f"Conway/Markov disagreements: n=3 {bad3}, n=4 {bad4}; largest |z| {abs(zmax):.2f}")
