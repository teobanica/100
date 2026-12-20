# Brownian perturbations of free group characters

The four programs come with sample outputs named after the program,
for instance `chords-output.txt`. Run the following in this directory.

```sh
python3 -m pip install numpy scipy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 chords.py
python3 chord_bound.py
python3 brownian_mc.py
python3 free_bound.py
```

Only `free_bound.py` needs SciPy. The first program uses just the Python
standard library and runs on Python 3.8 or later. We tested the full set
with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The last two programs
can take several minutes. The thread limits help with small matrices.
The random seeds are fixed. Numerical results can vary slightly across
platforms. The simulations illustrate the formulas in the paper.

## Exact chord calculations

The program `chords.py` checks only the combinatorics.

Sections 6 and 8 treat words with one positive and one negative occurrence
of each edge. The script uses identity edge matrices. The sign of an integer
specifies the orientation of a traversal. Different edges need different
absolute values, even if they have the same generator label.

The script expands the expected normalized trace as an exact polynomial
in q = exp(-t) and 1/N^2. The constant term in 1/N^2 is the free trace.
To try a walk of your own, start Python in this folder and run

```python
from fractions import Fraction
from chords import coefficients, trace

terms = coefficients([1, 2, -1, -2])
print(terms)                           # (genus, degree of q) -> coefficient
print(trace(terms, Fraction(1, 2)))     # free limit
print(trace(terms, Fraction(1, 2), 3))  # matrix size 3
```

For each subset the script counts boundary circles after switching the two
continuations at every selected chord. It also checks planarity directly
by testing whether any two selected chords have interlacing endpoints.
The number of subsets grows as 2 to the power of the number of edges.
The tests cover all pairings through five chords, the six-chord figure
in section 6, a commutator of disjoint loops and a two-handle example.

## The girth bound

The program `chord_bound.py` enumerates 3000 rooted walks in which each
used edge occurs once in each direction. It starts at vertex 0 on K4,
K33, the cube, the Petersen graph and the Heawood graph, and at vertices
0, 1 and 2 on three theta graphs. The output gives the length cutoff for
each graph. The program counts the subsets of noncrossing chords by size.
It checks the resulting probabilities at 300 values of gt from 0.001 to 3
and separately at gt = 2 log(2). These are finite grid tests.

## Matrix Brownian motion

The program `brownian_mc.py` uses NumPy and imports `chords.py`.
With seed 2012, it approximates unitary Brownian motion by 200 successive
exponentials of independent Hermitian Gaussian increments. It uses 40000
samples for the second moments and 20000 for each walk. The reported +-
values are sampling standard errors for the real parts. They do not measure
the error due to time discretization.

For the three paths of length one, put q = exp(-t) and F = 3q^2 - 2q^3.
The exact expectation is F + (1-F)/N^2. At t = log(2) and N = 4 this is
17/32. The two-handle test uses the full polynomial from `chords.py`.

## Powers and products

The program `free_bound.py` uses NumPy and SciPy, with seed 5. For D = 1
it locates the last critical point in x = nt between the largest zero of
the Laguerre polynomial and 4n, using Brent's method. Section 3 explains
why this gives the global maximum in absolute value. At n = 200 the
maximum is about 0.14485250 at x = 785.09616032.

For D uniform on the nth roots of unity the program checks equality at
t = 2/n for n from 1 to 30. For 40 random spectral measures, it compares
the moments from Lagrange inversion with those obtained by solving the
subordination equation on a circle and using a discrete Fourier transform.
The largest difference in the sample output is below 5e-15.

The final simulations use 120 by 120 unitary matrices with 150 time steps.
They compare powers with the free limit and illustrate products with
different intervening unitaries. For the latter the paper proves the
bound 1/(mt). The optimal constant for general products is open.

The graph and simulation programs are adapted from independent checks
by Claude Opus.
