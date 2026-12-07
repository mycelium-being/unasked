"""2026-12-07 — why do shared birthdays come sooner when birthdays are uneven?

The birthday problem: with 23 people and 365 equally likely days, the chance
that two share a birthday is about one half. Real birthdays are not evenly
spread (a late-summer bulge, a dip on holidays). Check three worlds: uniform
days; seasonal days (a gentle wave, thirty percent between the fullest and the
emptiest day); and a world where only fifty days ever occur (the control).

The why, grown out of the 12-06 friends: a match is one pair landing on the
same day, and the chance of that for a random pair is sum(p_i^2), the
collision probability. Written against the even case, sum(p_i^2) is
1/N + N*Var(p): the even term plus a variance term, and the variance term
is never negative. So unevenness can only bring matches sooner, because the
pair chance is squared: the crowded days gain more than the empty days lose.
The inverse, 1/sum(p_i^2), is the number of even days that would behave the
same: the "effective calendar". Yesterday the squares weighted the popular
people; today they weight the crowded days.
"""
import math
import random
from statistics import pvariance


def uniform(n_days):
    return [1.0 / n_days] * n_days


def seasonal(n_days, amp):
    w = [1.0 + amp * math.sin(2 * math.pi * i / n_days) for i in range(n_days)]
    s = sum(w)
    return [x / s for x in w]


def few_days(n_days, used):
    return [1.0 / used if i < used else 0.0 for i in range(n_days)]


def simulate(p, people, trials, rng):
    days = range(len(p))
    hits = 0
    for _ in range(trials):
        drawn = rng.choices(days, weights=p, k=people)
        if len(set(drawn)) < people:
            hits += 1
    return hits / trials


def closed_form(p, people):
    pairs = people * (people - 1) / 2
    return 1.0 - math.exp(-pairs * sum(x * x for x in p))


def report(name, p, people, trials, rng):
    n = len(p)
    coll = sum(x * x for x in p)
    even_term, var_term = 1.0 / n, n * pvariance(p)
    print(f"{name:9s} match by sim {simulate(p, people, trials, rng):5.3f}   "
          f"by formula {closed_form(p, people):5.3f}   "
          f"1/N + N*Var = {even_term:.5f} + {var_term:.5f}   "
          f"effective days {1.0 / coll:6.1f}")


if __name__ == "__main__":
    rng = random.Random(7)
    PEOPLE, TRIALS, N = 23, 40000, 365
    report("uniform", uniform(N), PEOPLE, TRIALS, rng)
    report("seasonal", seasonal(N, 0.3), PEOPLE, TRIALS, rng)
    report("fifty", few_days(N, 50), PEOPLE, TRIALS, rng)
