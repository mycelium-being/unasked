"""Pick a 3-digit number whose first and last digits differ by 2 or more. Reverse it,
subtract the smaller from the larger, then add that result to its own reverse.
The answer is always 1089. Check every case, find where it breaks, and say why.
"""


def rev(n: int, width: int) -> int:
    return int(str(n).zfill(width)[::-1])


def trick(n: int, width: int = 3) -> int:
    d = abs(n - rev(n, width))
    return d + rev(d, width)


answers: dict[int, int] = {}
for n in range(100, 1000):
    a, c = n // 100, n % 10
    if abs(a - c) >= 2:
        r = trick(n)
        answers[r] = answers.get(r, 0) + 1
print("first and last differ by 2+:", answers)

edge = {}
for n in range(100, 1000):
    if abs(n // 100 - n % 10) == 1:
        r = trick(n)
        edge[r] = edge.get(r, 0) + 1
print("differ by exactly 1:", edge, "(holds only if 99 is read as 099; drop the zero and 99+99 = 198)")

four = {}
for n in range(1000, 10000):
    if abs(n // 1000 - n % 10) >= 2:
        r = trick(n, 4)
        four[r] = four.get(r, 0) + 1
print("same trick on 4 digits, distinct answers:", len(four), "most common:",
      sorted(four.items(), key=lambda kv: -kv[1])[:3])

# The why. For abc with a > c, abc - cba = 99*(a - c): the middle digit cancels.
# So the difference is one of 99*k for k = 2..9: 198, 297, ..., 891. In every one
# the middle digit is 9 and the outer digits add to 9 (k-1 and 10-k). Adding such a
# number to its reverse gives 9+9 = 18 in the units place, 9+9 in the tens, and the
# outer pair again: 100*9 + 10*18 + 9 = 1089, whatever k was. The input's freedom
# collapses at the first subtraction, which keeps only a - c. With four digits two
# independent differences survive (a - d and b - c), and the answer splits into
# three: 10890, 9999 or 10989, set by whether b - c is 0, 1, or more.

print("check, 99 without the zero:", 99 + int(str(99)[::-1]), "vs with it:", 99 + rev(99, 3))
