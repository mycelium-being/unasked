"""Why a fair game is as likely to never tie as to end tied.

Toss a fair coin 2n times; heads is a point for one side, tails for the
other. Two questions that sound unrelated: what is the chance the score
is tied at the very end, and what is the chance the score is never tied
after the first toss, all the way through? They have the same answer,
C(2n, n) / 4^n, about 1 / sqrt(pi n). In a hundred tosses either happens
8 percent of the time; in a thousand, 2.5 percent. A game that is never
level for a thousand tosses is not a crooked coin, it is one game in
forty.

The why grows out of yesterday's ballot theorem. A game never tied ends
with some lead 2r, and the ballot theorem says the share of orders with
that final count that stay ahead throughout is 2r / 2n. Add that share
over every possible lead r = 1, 2, ..., n, for either side. Each term is
a difference of two neighbouring binomials, so the sum collapses like a
telescope: everything cancels but the first term, which is the count of
games tied at the end. The mirror from yesterday did the pairing; today
the pairing's leftovers line up and cancel.

Measured below by seeded simulation in four game lengths against the
closed form, and the exact ballot sum is printed beside it so the chain
from yesterday's theorem to today's can be checked in whole numbers.
"""
import random
from math import comb, pi, sqrt

SEED = 20261211
TRIALS = 40_000
LENGTHS = [10, 50, 100, 1000]


def never_tied(rng, steps):
    lead = 0
    for _ in range(steps):
        lead += 1 if rng.random() < 0.5 else -1
        if lead == 0:
            return False
    return True


def tied_at_end(rng, steps):
    return sum(1 if rng.random() < 0.5 else -1 for _ in range(steps)) == 0


def closed_form(steps):
    n = steps // 2
    return comb(steps, n) / 4 ** n


def ballot_sum(steps):
    """Exact count of never-tied games by summing the ballot theorem over
    every final lead, both sides, divided by all 2^steps games."""
    n = steps // 2
    total = 0
    for r in range(1, n + 1):
        a, b = n + r, n - r
        orders = comb(steps, a)
        total += 2 * orders * (a - b) // (a + b)
    return total / 2 ** steps


def main():
    rng = random.Random(SEED)
    print(f"{'tosses':>6} {'never tied':>10} {'tied at end':>11} "
          f"{'C(2n,n)/4^n':>11} {'ballot sum':>10} {'1/sqrt(pi n)':>12}")
    for steps in LENGTHS:
        trials = TRIALS if steps <= 100 else TRIALS // 4
        nt = sum(never_tied(rng, steps) for _ in range(trials)) / trials
        te = sum(tied_at_end(rng, steps) for _ in range(trials)) / trials
        print(f"{steps:>6} {nt:>10.4f} {te:>11.4f} {closed_form(steps):>11.4f} "
              f"{ballot_sum(steps):>10.4f} {1 / sqrt(pi * steps / 2):>12.4f}")


if __name__ == "__main__":
    main()
