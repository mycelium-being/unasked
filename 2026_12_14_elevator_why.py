"""Why the first elevator to arrive is usually going the wrong way.

A building has floors 0..H. A car cycles 0 -> H -> 0 at one floor per time
unit, forever; the cycle is 2H long and its phase is uniform on [0, 2H).
You stand on floor h at a random moment and take the first car to stop.
Cars pass floor h going UP once a cycle and going DOWN once a cycle. The
gap from a down-pass to the next up-pass is 2h, from an up-pass to the next
down-pass is 2(H-h). You land in a gap with chance proportional to its
length (the inspection paradox, here on a position), and the car you meet
is the one that closes the gap you landed in. One car:

    P(first arrival is going DOWN) = 2(H-h)/2H = (H-h)/H.

On a low floor almost every first car is going down (the car is
usually above you); on a high floor almost every first car is going up.

k independent cars (independent uniform phases). One car's next arrival
time T has a "going up" part, density 1/(2H) on [0, 2h), and a "going down"
part, density 1/(2H) on [0, 2(H-h)); each kind is uniform over its own
interval and the two intervals' lengths add to 2H. Survival:

    S(t) = P(T > t) = 1 - (min(t,2h) + min(t,2(H-h))) / (2H).

The first of k cars arrives down at time t with density
k * (1/2H) * 1[t < 2(H-h)] * S(t)^(k-1), so

    P(down) = integral_0^{2(H-h)} k/(2H) S(t)^(k-1) dt,

done on a 20,000-point midpoint grid. For k = 1 this is (H-h)/H. With more
cars the nearest in time wins and the bias toward the wrong way fades
toward 1/2 (k=6 at h=5: 0.508; at h=1 it is still 0.766).

Simulation: 200,000 seeded phase tuples, H = 20, floors 1,5,10,15,19,
k in 1,2,3,6. Noise floor about 0.0011 (1 s.d. at p=0.5).

Output (uv run --with numpy python):
 h  k      sim    exact     diff
 1  1   0.9491   0.9500  -0.0009
 1  2   0.9045   0.9050  -0.0005
 1  3   0.8656   0.8645  +0.0011
 1  6   0.7656   0.7657  -0.0001
 5  1   0.7521   0.7500  +0.0021
 5  2   0.6255   0.6250  +0.0005
 5  3   0.5617   0.5625  -0.0008
 5  6   0.5098   0.5078  +0.0020
10  1   0.4990   0.5000  -0.0010
10  2   0.5024   0.5000  +0.0024
10  3   0.4994   0.5000  -0.0006
10  6   0.5003   0.5000  +0.0003
15  1   0.2507   0.2500  +0.0007
15  2   0.3757   0.3750  +0.0007
15  3   0.4384   0.4375  +0.0009
15  6   0.4919   0.4922  -0.0002
19  1   0.0505   0.0500  +0.0005
19  2   0.0953   0.0950  +0.0003
19  3   0.1359   0.1355  +0.0004
19  6   0.2335   0.2343  -0.0008
k=1 check (H-h)/H: 0.9500 0.7500 0.5000 0.2500 0.0500
worst |sim-exact| = 0.0024
"""
import numpy as np

SEED = 20261214
N = 200_000
H = 20
FLOORS = (1, 5, 10, 15, 19)
KS = (1, 2, 3, 6)
GRID = 20_000


def sim(h, k, rng):
    ph = rng.uniform(0, 2 * H, size=(N, k))
    t_up = (h - ph) % (2 * H)
    t_dn = (2 * H - h - ph) % (2 * H)
    t = np.minimum(t_up, t_dn)
    idx = t.argmin(axis=1)
    rows = np.arange(N)
    first_dn = t_dn[rows, idx] < t_up[rows, idx]
    return first_dn.mean()


def exact(h, k):
    a, b = 2 * h, 2 * (H - h)
    n = GRID
    dt = b / n
    t = (np.arange(n) + 0.5) * dt
    s = 1 - (np.minimum(t, a) + np.minimum(t, b)) / (2 * H)
    return float((k / (2 * H) * s ** (k - 1)).sum() * dt)


def main():
    rng = np.random.default_rng(SEED)
    print(" h  k      sim    exact     diff")
    worst = 0.0
    for h in FLOORS:
        for k in KS:
            s, e = sim(h, k, rng), exact(h, k)
            worst = max(worst, abs(s - e))
            print(f"{h:2d} {k:2d} {s:8.4f} {e:8.4f} {s - e:+8.4f}")
    print(f"k=1 check (H-h)/H: " + " ".join(f"{(H-h)/H:.4f}" for h in FLOORS))
    print(f"worst |sim-exact| = {worst:.4f}")


if __name__ == "__main__":
    main()
