"""A drunk walker on a grid steps one block in a random direction each second.
On a line or a flat city he always finds his way home eventually. In a 3D grid
(a building with stairs everywhere) he usually never does. Measure the chance of
coming home in 1, 2 and 3 dimensions, and say why the third dimension breaks it.
"""
import random
from math import comb

random.seed(12)


def returned(dim: int, steps: int) -> bool:
    pos = [0] * dim
    for _ in range(steps):
        axis = random.randrange(dim)
        pos[axis] += random.choice((-1, 1))
        if not any(pos):
            return True
    return False


TRIALS, STEPS = 2000, 4000
for dim in (1, 2, 3):
    share = sum(returned(dim, STEPS) for _ in range(TRIALS)) / TRIALS
    print(f"{dim}D: home within {STEPS} steps in {share:.1%} of {TRIALS} walks")


def p_home_at(dim: int, n: int) -> float:
    """Exact chance of being at the origin after 2n steps (dims 1 and 2 have closed forms)."""
    if dim == 1:
        return comb(2 * n, n) / 4 ** n
    if dim == 2:
        return (comb(2 * n, n) / 4 ** n) ** 2
    # 3D: sum over ways to split n back-and-forth pairs among three axes
    s = 0
    for i in range(n + 1):
        for j in range(n - i + 1):
            multi = comb(n, i) * comb(n - i, j)
            s += multi ** 2
    return comb(2 * n, n) * s / 6 ** (2 * n)


for dim in (1, 2, 3):
    expected = sum(p_home_at(dim, n) for n in range(1, 400))
    print(f"{dim}D: expected visits home in 800 steps = {expected:.2f}")

# The why. The chance of standing at home after 2n steps shrinks like n^(-d/2):
# the walker spreads over about sqrt(n) blocks along each axis, so over n^(d/2)
# cells, and home is one of them. Sum that over all n to get the expected number
# of visits home. For d = 1 (terms ~ 1/sqrt n) and d = 2 (terms ~ 1/n) the sum
# grows without end, and infinitely many expected visits means he is sure to come
# back (Polya, 1921). For d = 3 the terms fall like n^(-3/2), the sum stays near
# 0.52 extra visits, and the return chance is 1 - 1/(1 + 0.516) = 0.34. Space grows
# faster than he can search it. The simulation's 2D figure sits below 100% only
# because 4000 steps is short: in 2D the misses fade like 1/log(steps).

u3 = 1 + sum(p_home_at(3, n) for n in range(1, 400))
print("check: 3D return chance from the sum =", round(1 - 1 / u3, 3), "(Polya's constant 0.3405; the tail past 800 steps adds a little)")
