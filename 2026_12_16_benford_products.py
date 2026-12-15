"""Benford's first digit from products of random factors.

X = U1*...*Un, Ui independent uniform on (1,10). The first digit of X is set by
frac(log10 X) = (sum of log10 Ui) mod 1. A sum mod 1 of independent non-lattice
terms tends to uniform on [0,1), and a uniform mantissa-log is exactly
P(d) = log10(1+1/d): the one digit law unchanged when every value is
multiplied by a constant (scale invariance). Hill (1995) is the master.

Speed: the k-th Fourier coefficient of a sum mod 1 is the product of the terms'
coefficients. For one factor, L = log10 U has density ln10*10^L/9 on (0,1), and
c1 = E exp(2 pi i L) = ln10/(ln10 + 2 pi i) in closed form (e^(ln10+2 pi i)=10),
so |c1| = 0.3441. Predicted: distance falls like |c1|^n, a constant factor per
extra factor, i.e. straight in n on a log scale.

Measured: 400,000 seeded products per n, worked in log10 space. TV distance to
the log law, beside the noise floor (mean TV of a 400,000-sample multinomial
from the log law itself). Fits use only cells with distance > 3x floor.

Output (uv run --with numpy python), 0.4 s:
|c1| = 0.3441; noise floor TV = 0.00165
  n   d=1     d=2     d=3     d=4     d=5     d=6     d=7     d=8     d=9       TV   TV/floor
  1 0.1115  0.1109  0.1107  0.1113  0.1109  0.1113  0.1114  0.1108  0.1111  0.26898   163.47
  2 0.2421  0.1838  0.1439  0.1174  0.0953  0.0761  0.0607  0.0467  0.0341  0.07498    45.57
  3 0.3005  0.1884  0.1326  0.0986  0.0772  0.0625  0.0529  0.0458  0.0414  0.02172    13.20
  5 0.3017  0.1751  0.1245  0.0966  0.0787  0.0673  0.0582  0.0515  0.0465  0.00223     1.36
  8 0.2999  0.1762  0.1248  0.0974  0.0800  0.0669  0.0584  0.0508  0.0455  0.00188     1.14
 13 0.3005  0.1756  0.1250  0.0971  0.0793  0.0673  0.0585  0.0512  0.0455  0.00136     0.83
 21 0.3007  0.1761  0.1256  0.0974  0.0784  0.0672  0.0577  0.0511  0.0459  0.00146     0.89
law 0.3010  0.1761  0.1249  0.0969  0.0792  0.0669  0.0580  0.0512  0.0458 
cells used: [1, 2, 3] dropped: [5, 8, 13, 21]
fit vs n (geometric): slope -1.2582 resid 2.4708e-04
  measured per-factor ratio exp(slope) = 0.2842 vs |c1| = 0.3441
fit vs log n (power): slope -2.2423 resid 6.2725e-02
straighter: n (geometric)

Only n=1,2,3 sit above 3x floor; the n=1->3 fitted ratio 0.284 is under |c1|=0.344
because the first-digit TV also carries the 2nd and higher harmonics and the
binning, which decay faster; from n=5 the distance is at the noise floor.
"""
import numpy as np

SEED = 20261216
N = 400_000
NS = (1, 2, 3, 5, 8, 13, 21)
D = np.arange(1, 10)
BEN = np.log10(1 + 1 / D)
C1 = abs(np.log(10) / (np.log(10) + 2j * np.pi))


def freqs(n, rng):
    s = np.log10(rng.uniform(1, 10, size=(N, n))).sum(axis=1) % 1.0
    dig = np.floor(10 ** s).astype(int).clip(1, 9)
    return np.bincount(dig, minlength=10)[1:] / N


def main():
    rng = np.random.default_rng(SEED)
    floor = np.mean([0.5 * np.abs(rng.multinomial(N, BEN) / N - BEN).sum() for _ in range(200)])
    print(f"|c1| = {C1:.4f}; noise floor TV = {floor:.5f}")
    print("  n " + " ".join(f"  d={d}  " for d in D) + "     TV   TV/floor")
    tv = []
    for n in NS:
        f = freqs(n, rng)
        t = 0.5 * np.abs(f - BEN).sum()
        tv.append(t)
        print(f"{n:3d} " + " ".join(f"{x:.4f} " for x in f) + f" {t:.5f} {t / floor:8.2f}")
    print("law " + " ".join(f"{x:.4f} " for x in BEN))
    ns = np.array(NS, float)
    tv = np.array(tv)
    keep = tv > 3 * floor
    print("cells used:", [int(n) for n in ns[keep]], "dropped:", [int(n) for n in ns[~keep]])
    y = np.log(tv[keep])
    res = {}
    for name, x in (("n (geometric)", ns[keep]), ("log n (power)", np.log(ns[keep]))):
        p = np.polyfit(x, y, 1)
        res[name] = float(np.sum((np.polyval(p, x) - y) ** 2))
        print(f"fit vs {name}: slope {p[0]:.4f} resid {res[name]:.4e}")
        if name.startswith("n"):
            print(f"  measured per-factor ratio exp(slope) = {np.exp(p[0]):.4f} vs |c1| = {C1:.4f}")
    a, b = res.items()
    print("straighter:", min(res, key=res.get))


if __name__ == "__main__":
    main()
