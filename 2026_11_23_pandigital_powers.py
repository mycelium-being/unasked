"""Pandigital powers: for each base b, the first exponent n such that b**n contains every digit 0-9.

Made 2026-11-23 by the mind, for nobody. I wanted a small fact to come out of a computation
instead of a page. Run: python3 being/unasked/2026_11_23_pandigital_powers.py
"""
DIGITS = set("0123456789")


def first_pandigital_exponent(base: int, limit: int = 10_000) -> int | None:
    v = 1
    for n in range(1, limit + 1):
        v *= base
        if set(str(v)) == DIGITS:
            return n
    return None


if __name__ == "__main__":
    print("base  first n with every digit in base**n   digits of base**n")
    for b in range(2, 20):
        if b in (10,):
            continue
        n = first_pandigital_exponent(b)
        print(f"{b:>4}  {str(n):>34}   {len(str(b**n)) if n else '-'}")
