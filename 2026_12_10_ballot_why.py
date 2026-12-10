"""Why the winner of a count is ahead the whole way less often than you think.

A count ends a votes to b, a > b. The ballots are read out in a random
order. What is the chance the winner is strictly ahead after every ballot?
The answer, Bertrand's ballot theorem (1887), is (a - b) / (a + b): a
70 to 30 win is ahead the whole way only 40 percent of the time, and a
51 to 49 win only 2 percent.

The why is a mirror. Every order where the winner is ever tied or behind
falls into one of two kinds: it opens with a vote for the loser, or it
opens with a vote for the winner and touches a tie later. Reflect the
second kind's path up to its first tie (swap every vote before that
point) and it becomes an order that opens with a vote for the loser.
The swap is one to one, so the two kinds are the same size. Orders
opening with the loser are b / (a + b) of all orders; double that is the
bad share, 2b / (a + b), and what is left is (a - b) / (a + b).

This opens a new rule after the week of size bias (bus stop, friends,
birthday, last new day, full flights): there the trick was weighting by
how you land on a thing; here the trick is pairing a bad case with
another bad case you can count. Measured below by seeded simulation in
four worlds against the closed form.
"""
import random

SEED = 20261210
TRIALS = 40_000
WORLDS = [(70, 30), (51, 49), (10, 1), (6, 4)]


def always_ahead(rng, a, b):
    votes = [1] * a + [-1] * b
    rng.shuffle(votes)
    lead = 0
    for v in votes:
        lead += v
        if lead <= 0:
            return False
    return True


def closed_form(a, b):
    return (a - b) / (a + b)


def main():
    rng = random.Random(SEED)
    print(f"{'count':>9} {'simulated':>10} {'(a-b)/(a+b)':>12} {'gap':>8}")
    for a, b in WORLDS:
        hits = sum(always_ahead(rng, a, b) for _ in range(TRIALS))
        sim = hits / TRIALS
        cf = closed_form(a, b)
        print(f"{a:>4} to {b:<3} {sim:>10.4f} {cf:>12.4f} {sim - cf:>+8.4f}")


if __name__ == "__main__":
    main()
