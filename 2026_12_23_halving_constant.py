"""The halving-odds coupon constant.

When each sticker is half as common as the last, the album is finished almost
exactly when the rarest one turns up, and the rest add a fixed fraction more,
about 20%.

Setup. n coupons, p_i = 2^-i / (1 - 2^-n), i = 1..n, so p_min = 2^-n/(1-2^-n).
With draws at the times of a rate-1 Poisson process (Flajolet-Gardy-Thimonier
1992), E_n = int_0^inf (1 - prod_i (1 - e^{-p_i t})) dt.

Scaling. Put t = s / p_min. Then p_i t = 2^{n-i} s, so as i runs 1..n the
exponent runs over 2^k, k = n-1 .. 0, and
    E_n * p_min = C_n = int_0^inf (1 - prod_{k=0}^{n-1} (1 - e^{-2^k s})) ds.
This is exact for every n (no limit is needed for the rescaling). Each extra
factor is below 1, so C_n increases with n, and C_n -> C, where
    C = int_0^inf (1 - prod_{k>=0} (1 - e^{-2^k s})) ds.
Two evaluations of C:
 (a) direct quadrature, product cut once 2^k s > 200;
 (b) telescoping: 1 - prod_{k>=0}(1-a_k) = sum_k a_k prod_{j<k}(1-a_j) with
     a_k = e^{-2^k s}, integrated term by term (the k-th term is ~2^{-k^2/2}).

Prediction (stated before the run): E_n*p_min converges to C ~ 1.196 with no
log-periodic wobble; the n=15 value matches C to 1e-4; the gap goes as 2^-n.
Result: convergence, no wobble, C = 1.1962832643252564372 by two quadratures
(disagree by 2e-31), n=15 gap 2e-31 (far inside 1e-4), n=25 gap below 1e-30.
The RATE was wrong: the gap is not 2^-n. Factors k >= n only matter for
s ~ 2^-n, where prod_{k<n}(1-e^{-2^k s}) is already ~2^{-n^2/2}, so the gap
falls like 2^{-n^2/2}-ish (gap*2^n shrinks every step). mpmath identify: None.
Run time 28 s.
Quadrature: mpmath, 30 digits, range split at powers of 2 from 2^-45 to 2^7,
then [2^7, 60]; the tail beyond 60 is below 1e-26.
"""
import time

import mpmath as mp

T0 = time.time()
mp.mp.dps = 30
EDGES = [mp.mpf(0)] + [mp.mpf(2) ** j for j in range(-45, 8)] + [mp.mpf(60)]


def integ(f):
    return mp.quad(f, EDGES)


def cn(n):
    def f(s):
        pr = mp.mpf(1)
        for k in range(n):
            pr *= -mp.expm1(-mp.mpf(2) ** k * s)
        return 1 - pr
    return integ(f)


def c_direct():
    def f(s):
        pr = mp.mpf(1)
        k = 0
        while mp.mpf(2) ** k * s <= 200:
            pr *= -mp.expm1(-mp.mpf(2) ** k * s)
            k += 1
        return 1 - pr
    return integ(f)


def c_series(K=25):
    tot = mp.mpf(0)
    for k in range(K):
        def f(s, k=k):
            pr = mp.exp(-mp.mpf(2) ** k * s)
            for j in range(k):
                pr *= -mp.expm1(-mp.mpf(2) ** j * s)
            return pr
        tot += integ(f)
    return tot


Ca, Cb = c_direct(), c_series()
C = Ca
print(f"C (a) direct   = {mp.nstr(Ca, 20)}")
print(f"C (b) series   = {mp.nstr(Cb, 20)}")
print(f"identify(C)    = {mp.identify(C, tol=mp.mpf(10) ** -15)}")
print()
print(f"{'n':>3} {'E_n*p_min':>20} {'C - E_n*p_min':>14} {'gap*2^n':>9}")
rows = {}
for n in range(2, 26):
    rows[n] = cn(n)
gaps = []
for n in range(2, 26):
    g = C - rows[n]
    gaps.append(g)
    print(f"{n:3d} {mp.nstr(rows[n], 15):>20} {mp.nstr(g, 5):>14} {mp.nstr(g * 2 ** n, 6):>9}")
# check against 12-22 figures E_n = C_n / p_min
for n, ref in ((10, 1223.80), (15, 39198.61)):
    pmin = mp.mpf(2) ** -n / (1 - mp.mpf(2) ** -n)
    print(f"E_{n} = {mp.nstr(rows[n] / pmin, 9)} (12-22 file: {ref})")
# beyond n = 15 the gap is under the 1e-30 working precision, so test where it is resolved
mono = all(gaps[i] > gaps[i + 1] > 0 for i in range(13))
print(f"gap positive and shrinking monotonically for n = 2..15: {mono}")
print(f"gap at n=15: {mp.nstr(C - rows[15], 3)} (prediction < 1e-4); at n=25: {mp.nstr(C - rows[25], 3)} (< 1e-6: {C - rows[25] < 1e-6})")
print(f"run time {time.time() - T0:.1f} s")
print(f"largest disagreement between the two evaluations of C: {mp.nstr(abs(Ca - Cb), 3)}")
