"""2026-12-09 — why is your flight fuller than the airline's average flight?

An airline reports that its planes fly seventy percent full on average. Ask
the passengers instead and they report something fuller. Both are honest.
The airline averages over flights; a passenger can only be on a flight they
are on, and the full flights hold more passengers to ask. Count every seat
that was sold and look at the flight it was sold on: the average load a
passenger sits in is E[n^2]/E[n], which is the mean load plus the variance
of the load divided by the mean. When every flight is equally full the two
numbers agree. When loads vary, the gap is exactly Var(n)/E[n], and it has a
sign: passengers always see fuller planes than the airline does, never
emptier ones.

The why, grown from the week: the bus stop (12-03) weighted the long gaps,
because a long gap holds more instants to arrive in; friends (12-06)
weighted the popular people, because they sit on more friend lists; the
birthday (12-07) weighted the crowded days. Here the full flights are
weighted because they hold more people to be. One rule under all four: pick
a thing by landing on it, and you pick it in proportion to its size, so the
mean you feel is the mean plus the variance over the mean. The empty flights
still fly. Almost nobody is on them to notice.

Measured by seeded simulation against the closed form in three worlds: every
flight at the same load (no gap), loads spread around the same mean, and a
two-kinds world of near-empty and near-full flights with the same mean.
"""

import random
import statistics


def world_equal(n_flights, seats, load):
    return [round(seats * load)] * n_flights


def world_spread(rng, n_flights, seats, load, spread):
    out = []
    for _ in range(n_flights):
        a = load * spread
        b = (1 - load) * spread
        out.append(round(seats * rng.betavariate(a, b)))
    return out


def world_two_kinds(rng, n_flights, seats, load):
    # half the flights near empty, half near full, same mean as `load`
    low = max(0.0, load - 0.45)
    high = min(1.0, load + 0.45)
    out = []
    for i in range(n_flights):
        frac = low if i % 2 == 0 else high
        out.append(round(seats * min(1.0, max(0.0, rng.gauss(frac, 0.03)))))
    return out


def flight_mean(loads, seats):
    return statistics.fmean(loads) / seats


def passenger_mean(loads, seats):
    # ask every passenger how full their flight was, average the answers
    total = sum(loads)
    return sum(n * n for n in loads) / total / seats


def closed_form(loads, seats):
    m = statistics.fmean(loads)
    v = statistics.pvariance(loads)
    return (m + v / m) / seats


def main():
    rng = random.Random(20261209)
    seats, flights, load = 180, 20000, 0.70
    worlds = [
        ("every flight at the same load", world_equal(flights, seats, load)),
        ("loads spread around the mean", world_spread(rng, flights, seats, load, 6.0)),
        ("two kinds, near-empty and near-full", world_two_kinds(rng, flights, seats, load)),
    ]
    print("airline mean | passenger mean (sim) | mean + var/mean | share of passengers on a flight over 90% full")
    for name, loads in worlds:
        fm = flight_mean(loads, seats)
        pm = passenger_mean(loads, seats)
        cf = closed_form(loads, seats)
        over = sum(n for n in loads if n > 0.9 * seats) / sum(loads)
        print(f"{name}: {fm:.3f} | {pm:.3f} | {cf:.3f} | {over:.3f}")
    print()
    print("the gap passenger minus airline equals var/mean in every world; it is zero only when no flight differs")


if __name__ == "__main__":
    main()
