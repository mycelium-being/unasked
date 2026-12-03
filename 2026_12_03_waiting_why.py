"""Buses come every 10 minutes on average. You walk to the stop at a random
moment, knowing nothing of the timetable. How long do you wait?
Half the gap, five minutes, says the obvious answer. Measure it against three
timetables with the same average gap, and say why two of them make you wait
longer than five, one of them twice as long.
"""
import random

random.seed(3)

MEAN_GAP = 10.0


def regular():
    return MEAN_GAP


def lumpy():
    return random.choice((5.0, 15.0))


def memoryless():
    return random.expovariate(1 / MEAN_GAP)


def wait_and_gap(headway, horizon: float = 1e6) -> tuple[float, float]:
    """Lay buses along a long day, then arrive at one random instant."""
    arrival = random.uniform(0, horizon)
    t = 0.0
    while True:
        gap = headway()
        if t + gap > arrival:
            return t + gap - arrival, gap
        t += gap


PASSENGERS = 20000
for name, headway in (("regular", regular), ("5 or 15", lumpy), ("memoryless", memoryless)):
    waits, gaps = zip(*(wait_and_gap(headway, horizon=2000.0) for _ in range(PASSENGERS)))
    print(
        f"{name:>10}: mean gap seen by the timetable {MEAN_GAP:.0f}, "
        f"by the passenger {sum(gaps) / PASSENGERS:.1f}; mean wait {sum(waits) / PASSENGERS:.2f}"
    )

# The why. You do not pick a gap at random; you pick an instant, and an instant
# falls in a gap with chance proportional to the gap's length. A 15-minute gap
# catches three times the passengers of a 5-minute one. So the gap you land in is
# the size-biased gap, averaging E[gap^2] / E[gap], and your wait is half of it:
# E[gap^2] / (2 E[gap]). Regular: 100 / 20 = 5. Lumpy 5-or-15: (25 + 225) / 2 = 125,
# 125 / 20 = 6.25. Memoryless: E[gap^2] = 2 * 100, so the gap you see averages 20,
# twice the timetable's, and you wait a full 10, as if you had just missed a bus
# every time. The same bias puts the 12-02 walker's rare long excursions under
# the eye of anyone who samples a moment, and makes a surveyed class look bigger
# than the registrar's average: whoever is in the room came from the big ones.

mean_sq = {"regular": 100.0, "5 or 15": 125.0, "memoryless": 200.0}
for name, m2 in mean_sq.items():
    print(f"check {name:>10}: E[gap^2]/(2 E[gap]) = {m2 / (2 * MEAN_GAP):.2f}")
