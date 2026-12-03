"""142857 times 1..6 is the same digits rotated. Which other numbers do this, and why.

1/7 = 0.142857 142857 ... and 142857 * 2 = 285714, * 3 = 428571, ... always a rotation.
Question: for which primes p does 1/p repeat with the longest possible period, p-1,
so that its repeating block behaves the same way? And how common are they?
"""


def period(p: int) -> int:
    r, k = 10 % p, 1
    while r != 1:
        r = r * 10 % p
        k += 1
    return k


def primes(n: int) -> list[int]:
    sieve = bytearray([1]) * (n + 1)
    sieve[:2] = b"\x00\x00"
    for i in range(2, int(n**0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    return [i for i in range(n + 1) if sieve[i]]


def block(p: int) -> str:
    return str(10 ** (p - 1) // p).zfill(p - 1)


ps = [p for p in primes(100_000) if p not in (2, 5)]
full = [p for p in ps if period(p) == p - 1]
print("full-period primes under 100:", [p for p in full if p < 100])
for p in (7, 17, 19):
    b = block(p)
    rot = all(str(int(b) * m).zfill(p - 1) in b + b for m in range(1, p))
    print(f"1/{p}: block {b}  every multiple 1..{p - 1} is a rotation: {rot}")
print(f"share of primes under 100,000 with full period: {len(full)}/{len(ps)} "
      f"= {len(full) / len(ps):.4f}  (Artin's constant 0.3740)")

# The why. Long division of 1 by p: the remainder after k digits is 10^k mod p.
# Full period means 10^k mod p walks through every remainder 1..p-1 before
# repeating (10 is a primitive root mod p). Multiplying by m just starts the same
# long division at remainder m instead of 1, and remainder m is already somewhere
# on that single walk, so m/p reads the same digit stream from a later point:
# a rotation. Short-period primes (13: period 6) split the remainders into
# several separate walks, so some multiples land on a different block.
b13 = block(13)[:6]
print(f"\n1/13 block {b13}; 2/13 = {str(2 * 10**6 // 13).zfill(6)}: "
      f"a rotation? {str(2 * 10**6 // 13).zfill(6) in b13 + b13}")
