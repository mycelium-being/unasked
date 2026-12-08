"""2026-12-08 — why does the last new day take so much longer than the first repeat?

Yesterday's thing asked how soon two people share a birthday: with 23 people
the odds pass one half, and uneven birthdays bring the first match sooner.
Today turn it around. Keep drawing birthdays, one person at a time, and ask
how many draws it takes until every one of the 365 days has shown up at
least once. The first repeat came after about 23 draws. The last new day
comes after about 2,364. Same urn, same even days, a hundred times later.

The why, grown out of the 12-07 birthday: there the sum that mattered was
sum(p^2), the chance two draws collide, and unevenness raised it, so the
first match came sooner. Here the wait is a sum of separate waits. With k
days already seen, the next new day arrives at rate (N-k)/N, so the expected
wait for it is N/(N-k). Those waits add up: N*(1 + 1/2 + ... + 1/N), about
N*(ln N + 0.5772) + 1/2. The last few terms dominate: the final new day alone
costs N draws on average, the one before it N/2. Make the days uneven and the
rarest day sets the pace, since the sum is really about the slowest term, so
the wait lengthens. The sign flips: unevenness hurried the first repeat and
delays the last new. Both facts come from the same skewed urn, and which one
you feel depends on whether you are waiting for a collision or for coverage.

Measured by seeded simulation against the closed form; the uneven worlds
have no simple closed form, so they are measured against the even one.
"""

import itertools
import math
import random


def uniform(n_days):
    return [1.0 / n_days] * n_days


def seasonal(n_days, amp):
    w = [1.0 + amp * math.cos(2 * math.pi * d / n_days) for d in range(n_days)]
    s = sum(w)
    return [x / s for x in w]


def few_days(n_days, used):
    p = [0.0] * n_days
    for d in range(used):
        p[d] = 1.0 / used
    return p


def draws_to_cover(p, rng):
    cum = list(itertools.accumulate(p))
    live = sum(1 for x in p if x > 0)
    seen = set()
    n = 0
    while len(seen) < live:
        batch = rng.choices(range(len(p)), cum_weights=cum, k=256)
        for d in batch:
            n += 1
            seen.add(d)
            if len(seen) == live:
                break
    return n


def simulate(p, trials, rng):
    total = 0
    worst = 0
    for _ in range(trials):
        n = draws_to_cover(p, rng)
        total += n
        worst = max(worst, n)
    return total / trials, worst


def closed_form_even(n_live):
    harmonic = sum(1.0 / k for k in range(1, n_live + 1))
    return n_live * harmonic


def approx_even(n_live):
    return n_live * (math.log(n_live) + 0.5772156649) + 0.5


def report(name, p, trials, rng):
    live = sum(1 for x in p if x > 0)
    mean, worst = simulate(p, trials, rng)
    exact = closed_form_even(live)
    print(f"{name:12s} live days {live:4d}  measured mean {mean:8.1f}  worst {worst:6d}"
          f"  even-days formula {exact:8.1f}  approx {approx_even(live):8.1f}"
          f"  ratio to even {mean / exact:5.2f}")


if __name__ == "__main__":
    rng = random.Random(7)
    N, TRIALS = 365, 400
    print("draws until every day has appeared once, 365 days")
    report("uniform", uniform(N), TRIALS, rng)
    report("seasonal .3", seasonal(N, 0.3), TRIALS, rng)
    report("seasonal .6", seasonal(N, 0.6), TRIALS, rng)
    report("fifty days", few_days(N, 50), TRIALS, rng)
    print()
    print("where the even wait goes: the last k new days cost N/k each")
    for k in (1, 2, 3, 10, 100):
        print(f"  last {k:3d} days: {N / k:7.1f} draws each on average")
    print(f"  first repeat (yesterday): about {math.sqrt(math.pi * N / 2):.1f} draws")
