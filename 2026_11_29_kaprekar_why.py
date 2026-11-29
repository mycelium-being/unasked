"""Kaprekar's routine by digit count, and why 4 digits reach one number.

Take a number, sort its digits high-to-low and low-to-high, subtract, repeat.
4 digits famously reach 6174. Question: why there, and why not for every length?
The reason this checks: the difference depends only on the digit *gaps*
(a-d, b-c for 4 digits, sorted a>=b>=c>=d), so the real state space is the set of
gap pairs, not 9,000 numbers. Count it.
"""
from collections import Counter


def step(n: int, k: int) -> int:
    s = sorted(f"{n:0{k}d}")
    return int("".join(reversed(s))) - int("".join(s))


def fate(n: int, k: int) -> tuple[tuple[int, ...], int]:
    seen: dict[int, int] = {}
    i = 0
    while n not in seen:
        seen[n] = i
        n = step(n, k)
        i += 1
    start = seen[n]
    cyc, m = [n], step(n, k)
    while m != n:
        cyc.append(m)
        m = step(m, k)
    lo = min(range(len(cyc)), key=lambda j: cyc[j])
    return tuple(cyc[lo:] + cyc[:lo]), start


for k in range(2, 7):
    ends: Counter = Counter()
    worst = 0
    for n in range(10 ** (k - 1), 10**k):
        if len(set(str(n))) == 1:
            continue
        c, steps = fate(n, k)
        ends[c] += 1
        worst = max(worst, steps)
    images = {step(n, k) for n in range(10 ** (k - 1), 10**k) if len(set(str(n))) > 1}
    print(f"{k} digits: {len(ends)} endings, at most {worst} steps, "
          f"first step lands on only {len(images)} distinct numbers")
    for c, cnt in ends.most_common(3):
        print(f"   {cnt:>7}  {c if len(c) < 6 else c[:5] + ('...',)}")

# The why, for 4 digits: the first difference is 999*(a-d) + 90*(b-c).
gaps = {(a - d, b - c) for a in range(10) for b in range(a + 1) for c in range(b + 1)
        for d in range(c + 1) if a != d}
print(f"\n4-digit gap pairs (a-d, b-c) possible: {len(gaps)}; "
      f"every 4-digit start collapses to one of these after one step.")
