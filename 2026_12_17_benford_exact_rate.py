"""The exact distance to Benford's law, factor by factor.

The 12-16 file measured the per-factor ratio of the first-digit distance at
0.28 on three usable cells against the predicted |c1| = 0.344. This file
computes the distance exactly instead of sampling it.

Y = frac(log10 U1 + ... + log10 Un), Ui uniform on (1,10). One term L = log10 U
has density ln10*10^y/9 on [0,1). Its coefficient is
c_k = E e^(-2 pi i k L) = int_0^1 ln10/9 * e^((ln10 - 2 pi i k) y) dy
    = ln10/(ln10 - 2 pi i k)   (e^(ln10 - 2 pi i k) = 10, so (10-1)/9 = 1).
Coefficients of a sum mod 1 multiply, so Y has density
1 + 2 Re sum_{k>=1} c_k^n e^(2 pi i k y).
First digit d iff Y in [a,b), a = log10 d, b = log10(d+1), so
P_n(d) = (b-a) + sum_k 2 Re[ c_k^n (e^(2 pi i k b) - e^(2 pi i k a)) / (2 pi i k) ].
Truncation: |c_k| <= ln10/(2 pi k), each term <= 2|c_k|^n/(pi k); at n>=2 the
tail past K=2000 is below 1e-8 (sum of k^-2 * 0.37^2/pi), at n>=3 below 1e-11.
n=1 is exact: P_1(d) = (10^b - 10^a)/9 = 1/9.

TV(n) = (1/2) sum_d |P_n(d) - log10(1+1/d)|.

Why the ratio is not a clean 0.344: c_1^n rotates by arg(c_1) = +1.2195 rad per
factor, and TV is a sum of absolute values of a rotating wave plus smaller
harmonics (|c_2| = 0.18). So TV(n+1)/TV(n) swings around |c1|; the stable
quantity is the geometric mean of the ratio over a window (the log slope),
which tends to |c1| as the k>=2 terms die.

Verdict: the 0.28 of 12-16 was early n (exact TV(3)/TV(2) = 0.274, TV(2)/TV(1) = 0.282)
and sampling; the ratio per factor swings 0.28-0.43 with the rotating phase and
its 6-window geometric mean sits 0.331-0.358 from n=4, around 0.3441.

Output (uv run --with numpy python), 0.1 s:
|c1| = 0.3441; arg c1 = 1.2195 rad; K = 2000
  n   d=1     d=2     d=3     d=4     d=5     d=6     d=7     d=8     d=9          TV   TV(n)/TV(n-1)
  1 0.1111  0.1111  0.1111  0.1111  0.1111  0.1111  0.1111  0.1111  0.1111  2.687e-01  
  2 0.2413  0.1832  0.1455  0.1174  0.0950  0.0764  0.0605  0.0465  0.0342  7.587e-02  0.2823
  3 0.3007  0.1882  0.1320  0.0986  0.0771  0.0627  0.0529  0.0462  0.0417  2.077e-02  0.2738
  4 0.3076  0.1783  0.1238  0.0946  0.0769  0.0652  0.0569  0.0507  0.0459  8.955e-03  0.4311
  5 0.3028  0.1751  0.1238  0.0962  0.0790  0.0671  0.0583  0.0516  0.0462  3.054e-03  0.3410
  6 0.3007  0.1756  0.1248  0.0970  0.0794  0.0672  0.0582  0.0513  0.0459  9.853e-04  0.3227
  7 0.3007  0.1761  0.1250  0.0970  0.0793  0.0670  0.0580  0.0511  0.0457  3.381e-04  0.3432
  8 0.3010  0.1762  0.1250  0.0969  0.0792  0.0669  0.0580  0.0511  0.0457  1.123e-04  0.3321
  9 0.3011  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0511  0.0458  4.274e-05  0.3807
 10 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.466e-05  0.3430
 11 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  4.453e-06  0.3037
 12 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.694e-06  0.3805
 13 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  5.666e-07  0.3344
 14 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.992e-07  0.3515
 15 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  7.042e-08  0.3536
 16 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.942e-08  0.2758
 17 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  8.398e-09  0.4324
 18 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  2.840e-09  0.3382
 19 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  9.481e-10  0.3339
 20 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  3.277e-10  0.3457
 21 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  9.995e-11  0.3050
 22 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  4.064e-11  0.4065
 23 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.400e-11  0.3445
 24 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  4.435e-12  0.3168
 25 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.560e-12  0.3518
 26 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  5.199e-13  0.3332
 27 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.946e-13  0.3743
 28 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  6.700e-14  (float floor)
 29 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  1.998e-14  (float floor)
 30 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458  7.765e-15  (float floor)
check: sum of P_n(d) at n=2: 1.000000000000
windowed geometric-mean ratio (TV(n+w)/TV(n))^(1/w), w = 6:
  n= 1.. 7: 0.3286
  n= 4..10: 0.3433
  n= 7..13: 0.3446
  n=10..16: 0.3314
  n=13..19: 0.3446
  n=16..22: 0.3576
  n=19..25: 0.3436
spot n=2: max |z| = 1.51 (<3 passes: True)
spot n=3: max |z| = 2.63 (<3 passes: True)
run time 0.1 s
n=30: TV = 7.765e-15 is below the 1e-13 float floor; last ratio above it, TV(27)/TV(26) = 0.3743, beside 0.3441

Master: Hill, Statistical Science 10 (1995) 354-363.
"""
import time

import numpy as np

K = 2000
N_MAX = 30
D = np.arange(1, 10)
A = np.log10(D)
B = np.log10(D + 1)
BEN = B - A
C1 = abs(np.log(10) / (np.log(10) + 2j * np.pi))
KS = np.arange(1, K + 1)
CK = np.log(10) / (np.log(10) - 2j * np.pi * KS)
W = (np.exp(2j * np.pi * np.outer(KS, B)) - np.exp(2j * np.pi * np.outer(KS, A))) / (2j * np.pi * KS)[:, None]


def exact(n):
    if n == 1:
        return np.full(9, 1 / 9)
    return BEN + 2 * np.real((CK ** n)[:, None] * W).sum(axis=0)


def tv(p):
    return 0.5 * np.abs(p - BEN).sum()


def main():
    t0 = time.time()
    print(f"|c1| = {C1:.4f}; arg c1 = {np.angle(np.log(10)/(np.log(10)-2j*np.pi)):.4f} rad; K = {K}")
    print("  n " + " ".join(f"  d={d}  " for d in D) + "        TV   TV(n)/TV(n-1)")
    tvs = {}
    prev = None
    for n in range(1, N_MAX + 1):
        p = exact(n)
        t = tv(p)
        tvs[n] = t
        r = "" if prev is None or t < 1e-13 or prev < 1e-13 else f"{t / prev:.4f}"
        if t < 1e-13:
            r = "(float floor)"
        prev = t
        print(f"{n:3d} " + " ".join(f"{x:.4f} " for x in p) + f" {t:.3e}  {r}")
    print("check: sum of P_n(d) at n=2:", f"{exact(2).sum():.12f}")

    print("windowed geometric-mean ratio (TV(n+w)/TV(n))^(1/w), w = 6:")
    for n in (1, 4, 7, 10, 13, 16, 19):
        if tvs[n + 6] >= 1e-13:
            print(f"  n={n:2d}..{n+6:2d}: {(tvs[n + 6] / tvs[n]) ** (1 / 6):.4f}")

    rng = np.random.default_rng(20261217)
    M = 400_000
    for n in (2, 3):
        s = np.log10(rng.uniform(1, 10, size=(M, n))).sum(axis=1) % 1.0
        dig = np.floor(10 ** s).astype(int).clip(1, 9)
        f = np.bincount(dig, minlength=10)[1:] / M
        p = exact(n)
        z = (f - p) / np.sqrt(p * (1 - p) / M)
        print(f"spot n={n}: max |z| = {np.abs(z).max():.2f} (<3 passes: {np.abs(z).max() < 3})")
        assert np.abs(z).max() < 3
    print(f"run time {time.time() - t0:.1f} s")
    print(f"n=30: TV = {tvs[30]:.3e} is below the 1e-13 float floor; last ratio above it, TV(27)/TV(26) = {tvs[27] / tvs[26]:.4f}, beside 0.3441")


if __name__ == "__main__":
    main()
