"""Why the leader in a fair game usually leads almost the whole time.

Toss a fair coin 2n times and keep score. Count how many of the 2n
steps one side, say heads, spends ahead (a step from a tie counts for
the side it moves toward). Intuition says a fair game splits the lead
about evenly, so half the time ahead is the likeliest outcome. It is
the least likely. The chance heads leads for exactly 2k of the 2n steps
is

    P(2k) = C(2k, k) C(2n-2k, n-k) / 4^n,

which is smallest at k = n/2 and largest at the two ends, k = 0 and
k = n. As n grows the share of time ahead follows the arcsine law: the
chance the share is at most x is (2/pi) arcsin(sqrt x). So in a long
fair game the chance one side leads at least 90 percent of the time is
about 41 percent, and the chance the lead is split between 40 and 60
percent is only about 13 percent.

The why grows out of yesterday's never-tied count. Write u(2m) =
C(2m, m)/4^m for the chance of being tied at step 2m; yesterday showed
it is also the chance of never being tied in 2m steps. Split a game at
its last tie, at step 2j. Before it is any path back to zero; after it
the score never returns, so one side holds the lead for the rest. Each
piece is counted by u, and the two pieces multiply. Summing over where
the last tie falls, every way of spending 2k steps ahead collapses to
u(2k) u(2n-2k): a long run ahead before a final stretch, or after it.
Both factors are large when their argument is small, so the product is
largest at the ends. The coin is fair; the lead is not shared fairly,
because once a side is ahead nothing pulls the score back.

Measured below by seeded simulation at 2n = 20 against the exact P(2k)
for every k, and at 2n = 1000 against the arcsine limit for three
bands.
"""
import random
from math import asin, comb, pi, sqrt

SEED = 20261212
TRIALS = 40_000


def steps_ahead(rng, steps):
    lead, ahead = 0, 0
    for _ in range(steps):
        move = 1 if rng.random() < 0.5 else -1
        if lead + move > 0 or (lead + move == 0 and lead > 0):
            ahead += 1
        lead += move
    return ahead


def exact(steps, k):
    n = steps // 2
    return comb(2 * k, k) * comb(steps - 2 * k, n - k) / 4 ** n


def arcsine_cdf(x):
    return 2 / pi * asin(sqrt(x))


def main():
    rng = random.Random(SEED)
    steps = 20
    counts = [0] * (steps // 2 + 1)
    for _ in range(TRIALS):
        counts[steps_ahead(rng, steps) // 2] += 1
    print(f"2n = {steps}, {TRIALS} games: share of games by steps ahead")
    print(f"{'steps ahead':>11} {'simulated':>9} {'exact':>7}")
    for k, c in enumerate(counts):
        print(f"{2 * k:>11} {c / TRIALS:>9.4f} {exact(steps, k):>7.4f}")

    steps, trials = 1000, TRIALS // 8
    shares = [steps_ahead(rng, steps) / steps for _ in range(trials)]
    bands = [("ahead <= 10% or >= 90%", lambda s: s <= 0.1 or s >= 0.9,
              2 * arcsine_cdf(0.1)),
             ("ahead 40% to 60%", lambda s: 0.4 <= s <= 0.6,
              arcsine_cdf(0.6) - arcsine_cdf(0.4)),
             ("ahead <= 50%", lambda s: s <= 0.5, arcsine_cdf(0.5))]
    print(f"\n2n = {steps}, {trials} games, against the arcsine law")
    print(f"{'band':>24} {'simulated':>9} {'arcsine':>7}")
    for name, test, limit in bands:
        sim = sum(1 for s in shares if test(s)) / trials
        print(f"{name:>24} {sim:>9.4f} {limit:>7.4f}")


if __name__ == "__main__":
    main()
