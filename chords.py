"""Finite and free traces for oppositely paired Brownian letters (sections 6 and 8)."""
from collections import Counter
from itertools import combinations
from math import comb
from fractions import Fraction


def chords(word):
    """Match the two visits to each edge in a circular signed word."""
    seen = {}
    for i, x in enumerate(word):
        if not isinstance(x, int) or x == 0 or x in seen:
            raise ValueError("Use each nonzero signed edge exactly once.")
        seen[x] = i
    if not seen or any(-x not in seen for x in seen):
        raise ValueError("Each edge must occur in both directions.")
    return [(i, seen[-x]) for x, i in seen.items() if i < seen[-x]]


def crosses(e, f):
    a, b = e
    c, d = f
    return a < c < b < d or c < a < d < b


def genus(size, selected):
    """Swap successors at selected endpoints and count boundary circles."""
    nxt = [(i + 1) % size for i in range(size)]
    for i, j in selected:
        nxt[i], nxt[j] = nxt[j], nxt[i]
    circles = 0
    visited = set()
    for i in range(size):
        if i not in visited:
            circles += 1
            while i not in visited:
                visited.add(i)
                i = nxt[i]
    twice = 1 + len(selected) - circles
    assert twice >= 0 and twice % 2 == 0
    return twice // 2


def weights(pairs):
    """Count subsets by number of selected chords and genus."""
    d = len(pairs)
    counts = Counter()
    for s in range(d + 1):
        for selected in combinations(pairs, s):
            h = genus(2*d, selected)
            planar = not any(crosses(e, f) for e, f in combinations(selected, 2))
            assert planar == (h == 0)
            counts[s, h] += 1
    return counts


def coefficients(word):
    """Expand q^(d-s) (1-q)^s N^(-2h) as an integer polynomial in q and N^-2."""
    pairs = chords(word)
    terms = Counter()
    for (s, h), count in weights(pairs).items():
        for i in range(s + 1):
            terms[h, len(pairs)-s+i] += count * (-1)**i * comb(s, i)
    return {term: c for term, c in sorted(terms.items()) if c}


def trace(terms, q, N=None):
    """Use a Fraction for exact values at rational q. Omit N for the free limit."""
    if N is not None and (not isinstance(N, int) or N < 1):
        raise ValueError("Matrix size must be a positive integer.")
    x = 0 if N is None else Fraction(1, N*N)
    return sum(c * q**degree * x**h for (h, degree), c in terms.items())


def matchings(positions):
    if not positions:
        yield []
        return
    for i in range(1, len(positions)):
        for rest in matchings(positions[1:i] + positions[i+1:]):
            yield [(positions[0], positions[i])] + rest


def check():
    diagrams = subsets = 0
    for d in range(1, 6):
        for pairs in matchings(list(range(2*d))):
            counts = weights(pairs)
            assert sum(counts.values()) == 2**d
            diagrams += 1
            subsets += 2**d
    print("Checked genus zero against noncrossing on", diagrams,
          "diagrams and", subsets, "subsets.")

    # Disjoint directed loops of lengths 2 and 3, followed by their inverses.
    comm = coefficients([1, 2, 3, 4, 5, -2, -1, -5, -4, -3])
    assert comm == {(0, 2): 1, (0, 3): 1, (0, 5): -1,
                    (1, 0): 1, (1, 2): -1, (1, 3): -1, (1, 5): 1}
    print("Commutator: F = q^2 + q^3 - q^5, finite trace F + (1-F)/N^2.")

    # Three paths of length two, as drawn in section 6.
    theta = coefficients([1, 2, -4, -3, 5, 6, -2, -1, 3, 4, -6, -5])
    assert theta == {(0, 4): 3, (0, 6): -2,
                     (1, 0): 1, (1, 4): -3, (1, 6): 2}
    print("Three paths: F = 3q^4 - 2q^6, finite trace F + (1-F)/N^2.")
    # At t = 2 log(2)/4, use q^2 = 1/2 to avoid roundoff.
    assert all(degree % 2 == 0 for h, degree in theta)
    half = {(h, degree//2): c for (h, degree), c in theta.items()}
    for n in (1, 2, 4, 16, None):
        result = trace(half, Fraction(1, 2), n)
        assert result == Fraction(1, 2) + (Fraction(1, 2*n*n) if n else 0)
        print("  N =", n or "infinity", "   expected trace =", result)

    handles = coefficients([1, 2, -1, -2, 3, 4, -3, -4])
    assert trace(handles, 0, 2) == Fraction(1, 16)
    assert trace(handles, 1, 2) == 1
    print("Two handles: verified the N^-4 term at q = 0.")


if __name__ == "__main__":
    check()
