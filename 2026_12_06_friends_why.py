"""2026-12-06 — why do your friends have more friends than you do?

The friendship paradox (Feld, 1991): in almost any network, the average
friend of a person has more friends than the average person. Check it on
three random networks: a uniform one (every pair linked with the same chance),
a preferential one (newcomers link to the already-popular), and a ring where
everyone has exactly four friends (the control).

The why, grown out of the 12-03 bus stop: picking "a friend" is not picking
a person at random. It is picking the end of a random link, and a person with
k friends is the end of k links, so they are drawn k times as often. The mean
of a friend's friend count is E[k^2]/E[k] = E[k] + Var(k)/E[k]. The gap is
the variance over the mean, so it is zero exactly when everyone is alike (the
ring) and largest when popularity is uneven. Same measure as the long bus gap:
you land in the interval weighted by its own length.
"""
import random
from statistics import mean, pvariance


def uniform(n, p, rng):
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                adj[i].add(j); adj[j].add(i)
    return adj


def preferential(n, m, rng):
    adj = [set() for _ in range(n)]
    ends = []
    for i in range(m + 1):
        for j in range(i):
            adj[i].add(j); adj[j].add(i); ends += [i, j]
    for v in range(m + 1, n):
        targets = set()
        while len(targets) < m:
            targets.add(rng.choice(ends))
        for t in targets:
            adj[v].add(t); adj[t].add(v); ends += [v, t]
    return adj


def ring(n, k):
    adj = [set() for _ in range(n)]
    for i in range(n):
        for d in range(1, k // 2 + 1):
            adj[i].add((i + d) % n); adj[(i + d) % n].add(i)
    return adj


def report(name, adj):
    deg = [len(a) for a in adj]
    friend_deg = [len(adj[f]) for a in adj for f in a]
    k, var = mean(deg), pvariance(deg)
    print(f"{name:13s} person {k:6.2f}   friend {mean(friend_deg):6.2f}   "
          f"E[k]+Var/E[k] {k + var / k:6.2f}")


if __name__ == "__main__":
    rng = random.Random(6)
    report("uniform", uniform(2000, 0.005, rng))
    report("preferential", preferential(2000, 5, rng))
    report("ring", ring(2000, 4))
