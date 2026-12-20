# Adapted from Claude Opus, independent checks for the paper.
"""Sections 3 and 4. Scalar maxima by the last critical point, scalar
moments by Lagrange inversion and subordination, and matrix simulations
for powers and for products with varying coefficients.
"""
import numpy as np
from scipy.special import eval_genlaguerre as L, roots_genlaguerre
from scipy.optimize import brentq
from math import exp
rng = np.random.default_rng(5)


def peak(n):
    # The derivative of x exp(-x/2) L_{n-1}^{(1)}(x)/n.
    def slope(x):
        return exp(-x/2)*(L(n-1, 0, x) - x*L(n-1, 1, x)/(2*n))
    z = roots_genlaguerre(n-1, 1)[0][-1] if n > 1 else 0
    x = brentq(slope, z, 4*n)
    return x*exp(-x/2)*abs(L(n-1, 1, x))/n, x


def lagrange(phases, weights, t, nmax):
    # Compute the coefficient in the exponential by differentiating its series.
    moments = [sum(weights*phases**k) for k in range(1, nmax+1)]
    values = []
    for n in range(1, nmax+1):
        a = [np.exp(-n*t/2)]
        for k in range(1, n+1):
            a.append(-n*t/k * sum(i*moments[i-1]*a[k-i] for i in range(1, k+1)))
        values.append(-a[n]/(n*t))
    return np.array(values)


print("(1) D = 1: maximum of nt |tau(B_t^n)| at the last critical point")
for n in (1, 2, 3, 5, 10, 20, 50, 100, 200):
    value, x = peak(n)
    print(f"   n={n:3d}: {value:.8f} at nt = {x:.8f}")
    assert value <= 2/np.e + 1e-10
for n in range(1, 31):
    phases = np.exp(2j*np.pi*np.arange(n)/n)
    value = 2*abs(lagrange(phases, np.ones(n)/n, 2/n, n)[-1])
    assert abs(value - 2/np.e) < 1e-10
print("   Uniform nth roots at t=2/n attain 2/e for n=1,...,30.")

def moments_subordination(phases, weights, t, nmax, r=0.9, M=1024):
    """tau((B_t D)^n), n=1..nmax, from H = H_0(z exp(-t H/2)), by FFT on |z|=r."""
    z = r*np.exp(2j*np.pi*np.arange(M)/M)
    H0 = lambda w: np.sum(weights[None, :]*(1+w[:, None]*phases[None, :])/(1-w[:, None]*phases[None, :]), axis=1)
    # continuation in t from 0 for stability
    H = H0(z)
    for s in np.linspace(0, t, 60)[1:]:
        for _ in range(200):
            Hn = H0(z*np.exp(-s*H/2))
            if np.max(abs(Hn-H)) < 1e-13: break
            H = 0.5*H + 0.5*Hn
        H = Hn
    c = np.fft.fft(H)/M
    return np.array([c[n]/(2*r**n) for n in range(1, nmax+1)])

def ubm(N, t, size, steps=150):
    dt = t/steps
    B = np.broadcast_to(np.eye(N, dtype=complex), (size, N, N)).copy()
    for _ in range(steps):
        G = (rng.standard_normal((size, N, N)) + 1j*rng.standard_normal((size, N, N)))/2
        H = (G + np.conj(np.transpose(G, (0, 2, 1))))*np.sqrt(dt/N)
        w, v = np.linalg.eigh(H)
        B = ((v*np.exp(1j*w)[:, None, :]) @ np.conj(np.transpose(v, (0, 2, 1)))) @ B
    return B

print("(2) random spectral measures for D: max over n<=30 of n t |tau((B_t D)^n)|")
worst = 0
error = 0
for trial in range(40):
    k = rng.integers(1, 6)
    ph = np.exp(2j*np.pi*rng.random(k)); w = rng.random(k); w /= w.sum()
    for t in (0.05, 0.2, 0.7):
        m = moments_subordination(ph, w, t, 30)
        error = max(error, np.max(abs(m - lagrange(ph, w, t, 30))))
        worst = max(worst, max(n*t*abs(m[n-1]) for n in range(1, 31)))
print(f"   worst value over 40 measures and t = 0.05, 0.2, 0.7: {worst:.4f} (bound 2/e)")
assert error < 1.e-9 and worst < 2/np.e + 1.e-9
print(f"   Maximum difference between subordination and Lagrange inversion: {error:.2e}")
ph = np.exp(2j*np.pi*np.array([0.0, 0.3, 0.55])); w = np.array([0.5, 0.3, 0.2]); t = 0.4
m = moments_subordination(ph, w, t, 4)
N, S = 120, 60
D = np.diag(np.repeat(ph, (w*N).astype(int)))
B = ubm(N, t, S)
sim = [np.mean([np.trace(np.linalg.matrix_power(B[s] @ D, n))/N for s in range(S)]) for n in range(1, 5)]
print("   subordination vs matrices (N=120):", np.round(m, 4), np.round(sim, 4))

print("(3) products with different D_j, one or two motions (N=120, 40 samples)")
N, S = 120, 40
for t in (0.1, 0.3):
    B1, B2 = ubm(N, t, S), ubm(N, t, S)
    for pattern in ([1, 1, 1, 1], [1, 2, 1, 2, 1, 2], [1, 1, 2, 1, 1, 1, 2, 1]):
        m = len(pattern)
        # Each D_j has independent uniform mth roots of unity on the diagonal.
        Ds = [np.diag(np.exp(2j*np.pi*rng.integers(0, m, N)/m)) for _ in range(m)]
        vals = []
        for s in range(S):
            X = np.eye(N, dtype=complex)
            for j, i in enumerate(pattern):
                X = X @ (B1[s] if i == 1 else B2[s]) @ Ds[j]
            vals.append(np.trace(X)/N)
        v = abs(np.mean(vals))
        print(f"   t={t}, pattern {pattern}: |tau| ~ {v:.4f}, bound 1/(mt) = {1/(m*t):.4f}")
