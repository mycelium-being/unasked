"""Years 1000-2999 that are prime and whose digit reversal is a different prime (emirp years)."""
def prime(n):
    if n < 2: return False
    i = 2
    while i * i <= n:
        if n % i == 0: return False
        i += 1
    return True
ys = [y for y in range(1000, 3000) if prime(y) and str(y)[::-1] != str(y) and prime(int(str(y)[::-1]))]
print(len(ys), "emirp years 1000-2999")
print("near now:", [y for y in ys if 1950 <= y <= 2100])
gaps = [(b - a, a, b) for a, b in zip(ys, ys[1:])]
print("longest wait:", max(gaps))
print("primes in 1950-2100:", [y for y in range(1950, 2101) if prime(y)])
