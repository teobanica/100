# Adapted from Claude Opus, independent checks for the paper.
"""Monte Carlo with matrix unitary Brownian motion (normalized so that
E(B_t) = e^{-t/2} 1): second moments of Proposition 8.1 and Lemma 8.2,
the three-path walk and the two-handle walk in chords.py."""
import numpy as np
from chords import coefficients
rng = np.random.default_rng(2012)

def ubm(N, t, size, steps=200):
    """Unitary BM on U_N at time t, as products of exp(i dH) with GUE steps."""
    dt = t/steps
    B = np.broadcast_to(np.eye(N, dtype=complex), (size, N, N)).copy()
    for _ in range(steps):
        G = (rng.standard_normal((size, N, N)) + 1j*rng.standard_normal((size, N, N)))/2
        H = (G + np.conj(np.transpose(G, (0, 2, 1))))*np.sqrt(dt/N)   # E|H_ij|^2 = dt/N
        w, v = np.linalg.eigh(H)
        E = (v*np.exp(1j*w)[:, None, :]) @ np.conj(np.transpose(v, (0, 2, 1)))
        B = E @ B
    return B

def tr(X): return np.trace(X, axis1=-2, axis2=-1)/X.shape[-1]
def adj(X): return np.conj(np.transpose(X, (0, 2, 1)))

# second moments at N = 3
N, t, S = 3, 0.7, 40000
B = ubm(N, t, S); q = np.exp(-t)
m1 = np.einsum('sab,scd->abcd', B, np.conj(B))/S
pred1 = q*np.einsum('ab,cd->abcd', np.eye(N), np.eye(N)) + (1-q)/N*np.einsum('ac,bd->abcd', np.eye(N), np.eye(N))
m2 = np.einsum('sab,scd->abcd', B, B)/S
pred2 = q*(np.cosh(t/N)*np.einsum('ab,cd->abcd', np.eye(N), np.eye(N)) - np.sinh(t/N)*np.einsum('ad,cb->abcd', np.eye(N), np.eye(N)))
print(f"N=3, t=0.7: max |E(B_ab conj B_cd) - formula| = {np.abs(m1-pred1).max():.4f},"
      f" max |E(B_ab B_cd) - formula| = {np.abs(m2-pred2).max():.4f}  (1/sqrt(S) = {1/np.sqrt(S):.4f})")
print(f"   mean of tr(B): {tr(B).mean().real:.4f} vs e^(-t/2) = {np.exp(-t/2):.4f}")

# three paths of length 1: walk a b^-1 c a^-1 b c^-1
for N, t in ((2, 0.5), (4, np.log(2)), (8, 0.3)):
    S = 20000
    A, Bm, C = ubm(N, t, S), ubm(N, t, S), ubm(N, t, S)
    W = A @ adj(Bm) @ C @ adj(A) @ Bm @ adj(C)
    v = tr(W).real; q = np.exp(-t); F = 3*q**2 - 2*q**3
    print(f"three paths h=1, N={N}, t={t:.3f}: MC {v.mean():.4f} +- {v.std()/np.sqrt(S):.4f},"
          f" formula F+(1-F)/N^2 = {F+(1-F)/N**2:.4f}")

# two handles [a,b][c,d] at N = 2, t = 0.8: compare with chords.py polynomial
N, t, S = 2, 0.8, 20000
X = [ubm(N, t, S) for _ in range(4)]
W = X[0] @ X[1] @ adj(X[0]) @ adj(X[1]) @ X[2] @ X[3] @ adj(X[2]) @ adj(X[3])
q = np.exp(-t); x = 1/N**2
# genus expansion of [a,b][c,d] (each letter one chord), as given by chords.py:
# keys (genus h, degree of q), value: coefficient of q^degree N^(-2h)
terms = coefficients([1, 2, -1, -2, 3, 4, -3, -4])
pred = sum(c*q**deg*x**h for (h, deg), c in terms.items())
v = tr(W).real
print(f"two handles, N=2, t=0.8: MC {v.mean():.4f} +- {v.std()/np.sqrt(S):.4f}, chords.py polynomial {pred:.4f}")
