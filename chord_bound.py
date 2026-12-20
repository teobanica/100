# Adapted from Claude Opus, independent checks for the paper.
"""Theorem 6.2, combinatorial part: for every nonempty cyclically reduced
closed walk that uses each of its edges exactly once in each direction,
P(no two selected chords cross) <= 3q^g - 2q^{3g/2}, q = e^{-t}.
Search from the specified vertices up to the given length cutoffs."""
import itertools, math
import numpy as np

def graph(edges):
    adj = {}
    for i, (a, b) in enumerate(edges):
        adj.setdefault(a, []).append((b, i, +1)); adj.setdefault(b, []).append((a, i, -1))
    return adj

def girth(edges):
    adj = graph(edges); best = math.inf
    for s in adj:
        dist = {s: 0}; par = {s: None}; queue = [s]
        for v in queue:
            for w, e, _ in adj[v]:
                if w not in dist:
                    dist[w] = dist[v]+1; par[w] = e; queue.append(w)
                elif par[v] != e:
                    best = min(best, dist[v]+dist[w]+1)
    return best

def walks(edges, starts, maxlen):
    adj = graph(edges)
    for s in starts:
        used = set(); path = []
        def rec(v, lastedge):
            if path and v == s and path[0][0] != lastedge:
                cnt = {}
                for e, d in path: cnt[e] = cnt.get(e, 0)+1
                if all(c == 2 for c in cnt.values()):
                    yield list(path)
            if len(path) >= maxlen: return
            for w, e, d in adj[v]:
                if e == lastedge: continue          # no backtracking
                if (e, d) in used: continue          # each direction once
                used.add((e, d)); path.append((e, d))
                yield from rec(w, e)
                path.pop(); used.discard((e, d))
        yield from rec(s, None)

def no_cross_prob(walk, qs):
    pos = {}
    for i, (e, d) in enumerate(walk): pos.setdefault(e, []).append(i)
    ch = [tuple(p) for p in pos.values()]
    n = len(ch)
    cross = [[(a < c < b < d) or (c < a < d < b) for (c, d) in ch] for (a, b) in ch]
    # independence polynomial coefficients
    coef = [0]*(n+1)
    for mask in range(1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        if all(not cross[i][j] for i, j in itertools.combinations(idx, 2)):
            coef[len(idx)] += 1
    return np.array([sum(c*(1-q)**k*q**(n-k) for k, c in enumerate(coef)) for q in qs])

def petersen():
    return [(i, (i+1) % 5) for i in range(5)] + [(i, i+5) for i in range(5)] + [(5+i, 5+(i+2) % 5) for i in range(5)]
def k33(): return [(a, b) for a in range(3) for b in range(3, 6)]
def cube(): return [(a, a ^ (1 << k)) for a in range(8) for k in range(3) if a < a ^ (1 << k)]
def k4(): return list(itertools.combinations(range(4), 2))
def heawood():
    E = [(i, (i+1) % 14) for i in range(14)]
    E += [(i, (i+5) % 14) for i in range(0, 14, 2)]
    return E
def theta(h1, h2, h3):
    E = []; nxt = 2
    for h in (h1, h2, h3):
        prev = 0
        for k in range(h-1):
            E.append((prev, nxt)); prev = nxt; nxt += 1
        E.append((prev, 1))
    return E

tests = [("K4", k4(), [0], 12), ("K33", k33(), [0], 18), ("cube", cube(), [0], 22),
         ("Petersen", petersen(), [0], 22), ("Heawood", heawood(), [0], 22),
         ("theta(2,2,2)", theta(2, 2, 2), [0, 1, 2], 12), ("theta(2,3,3)", theta(2, 3, 3), [0, 1, 2], 16),
         ("theta(1,2,3)", theta(1, 2, 3), [0, 1, 2], 12)]
for name, E, starts, maxlen in tests:
    g = girth(E)
    ts = np.linspace(0.001, 3, 300)/g
    qs = np.exp(-ts)
    bound = 3*qs**g - 2*qs**(1.5*g)
    count = 0; worst = -1; worst_half = 0
    for w in walks(E, starts, maxlen):
        count += 1
        P = no_cross_prob(w, qs)
        worst = max(worst, np.max(P - bound))
        worst_half = max(worst_half, no_cross_prob(w, [math.exp(-2*math.log(2)/g)])[0])
    assert worst < 1e-12 and worst_half <= 0.5 + 1e-12
    print(f"{name:13s} girth {g}: {count:6d} walks up to length {maxlen}; "
          f"max(P - bound) = {worst:+.2e}; max P at t=2log2/g: {worst_half:.4f}")
