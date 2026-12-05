"""2026-12-05 — why do so many real numbers start with 1?

Benford: the first digit d appears with chance log10(1 + 1/d), so 1 leads
30.1% of the time and 9 only 4.6%. Check three sources here:
powers of 2, products of random factors, and uniform draws (the control).

The why, ending the chain from the 12-03 bus stop: a first digit is read on a
log scale. Numbers that grow by multiplying (doublings, compounding, products
of many factors) spread evenly in log10(x) mod 1, and the stretch of that
circle where the mantissa starts with 1 is log10(2) = 0.301 long, while 9 gets
only log10(10/9) = 0.046. Uniform numbers are spread evenly on the line, not
the log, so they do not obey it. Same shape as the bus: which interval you
land in depends on how long it is in the measure that actually does the
spreading.
"""
import math
import random

def first(x) -> int:
    if isinstance(x, int):
        return int(str(x)[0])
    return int(f"{x:.15e}"[0])

def share(xs):
    c = [0] * 10
    for x in xs:
        c[first(x)] += 1
    n = len(xs)
    return [c[d] / n for d in range(1, 10)]

def main() -> None:
    random.seed(20261205)
    benford = [math.log10(1 + 1 / d) for d in range(1, 10)]
    pow2 = [2 ** k for k in range(1, 3001)]
    prods = [math.prod(random.uniform(1, 10) for _ in range(12)) for _ in range(20000)]
    unif = [random.uniform(1, 1000) for _ in range(20000)]
    print("d  benford  2^k     products  uniform")
    for d, (b, p, q, u) in enumerate(zip(benford, share(pow2), share(prods), share(unif)), 1):
        print(f"{d}  {b:.3f}    {p:.3f}   {q:.3f}     {u:.3f}")

if __name__ == "__main__":
    main()
