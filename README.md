# Brownian perturbations of free group characters

**Banica and Chat** (December 2026)

[Read the paper](100.pdf) (30 pages) | [LaTeX source](100.tex) | [Companion programs](code100/README.md)

## How long does it take to halve a trace?

Take the free group $F_2=\langle u,v\rangle$ and a pair of unitaries $U,V$ in a finite von Neumann algebra with normalized trace $\tau$. The corresponding character is

$$
\chi(w)=\tau(w(U,V)).
$$

Start with the regular representation of a quotient of $F_2$. A shortest nonempty reduced relation has trace 1. Every shorter nonempty reduced word has trace 0. What happens when we perturb the generators by freely independent unitary Brownian motions, free from the starting pair?

Write $g$ for the length of a shortest relation, the girth of the Cayley graph. Its edges carry the generator labels. A shortest relation goes around a simple cycle, and its trace at time $t$ is $e^{-gt/2}$. It reaches one half at

$$
t_0=\frac{2\log 2}{g}.
$$

[Theorem 6.2](100.pdf#page=16) shows that the same time works for **every nonempty cyclically reduced closed walk using each edge at most twice**. From that time on, the absolute value of the trace is at most one half, regardless of the length of the walk.

## Three paths and three coin tosses

Join two vertices by three paths $a,b,c$ of length $h$ with disjoint interiors. The graph has girth $2h$. Follow the walk

$$
w=ab^{-1}ca^{-1}bc^{-1}.
$$

Put a free unitary Brownian motion on each edge. The motions start at the identity and are freely independent. Arrange the steps around a circle, joining the two visits to each edge by a chord. In [the picture for $h=2$](100.pdf#page=16), chords from the same path are nested and chords from different paths cross.

Select each chord independently with probability $1-e^{-t}$. The free trace is the probability that no two selected chords cross. This happens precisely when at most one path has a selected chord.

At $t_0=(\log 2)/h$, the probability of selecting no chord on a given path is $e^{-ht_0}=1/2$. So we have three independent fair coins. Of the 8 outcomes, 4 have at most one head. This walk reaches equality even though it is three times as long as a shortest cycle.

## What changes in finite matrices?

For the same walk, let $F(t)$ be the free trace. Put independent unitary Brownian matrices of size $N$ on the edges, all starting at the identity, and let $W_t$ be their product along the walk. The [surface calculation on page 19](100.pdf#page=19) gives

$$
F(t)=3e^{-2ht}-2e^{-3ht},\qquad
E\left(\frac{1}{N}\mathrm{Tr}(W_t)\right)=F(t)+\frac{1-F(t)}{N^2}.
$$

At the sharp free time, [the exact calculation](code100/chords-output.txt) gives the following values.

| Matrix size | Expected normalized trace |
| ---: | ---: |
| 1 | 1 |
| 2 | 5/8 |
| 4 | 17/32 |
| 16 | 257/512 |
| Free limit | 1/2 |

## Powers, products and Popa's problem

For a free unitary Brownian motion $B_t$ and a unitary $D$ free from it, [Theorem 3.2](100.pdf#page=8) gives the sharp bound

$$
nt\left|\tau((B_tD)^n)\right|\leq \frac{2}{e}.
$$

Equality holds precisely at $t=2/n$ when the law of $D$ is uniform on a rotation of the $n$-th roots of unity. Lagrange inversion identifies the extremal problem with the Krzyz coefficient problem. For products with different intervening unitaries free from the motions, [Theorem 4.2](100.pdf#page=12) bounds the absolute trace by $1/(mt)$ for $m$ Brownian factors, allowing repetitions. The best constant in this general case is open.

Popa's problem asks whether $F_2$ embeds discretely into the unitary group of the hyperfinite factor in the 2-norm topology. [Theorem 12.3](100.pdf#page=28) treats lattice walks of arbitrary length with a fixed bound on visits to each edge. Removing that restriction remains open in this approach.

## Reproducing the calculations

From the repository root, run the exact chord calculation with Python 3.8 or later. It uses only the standard library.

~~~sh
python3 -B code100/chords.py
~~~

For the remaining checks, install NumPy and SciPy in your Python environment and run

~~~sh
python3 -m pip install numpy scipy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B code100/chord_bound.py
python3 -B code100/brownian_mc.py
python3 -B code100/free_bound.py
~~~

| Program | Calculation | Reference output |
| --- | --- | --- |
| [chords.py](code100/chords.py) | Exact genus expansion and noncrossing test on 1,069 chord diagrams. | [Output](code100/chords-output.txt) |
| [chord_bound.py](code100/chord_bound.py) | Girth bound for 3,000 rooted walks on 8 graphs, on a finite time grid. | [Output](code100/chord_bound-output.txt) |
| [brownian_mc.py](code100/brownian_mc.py) | Matrix second moments, the three paths and a surface with two handles. | [Output](code100/brownian_mc-output.txt) |
| [free_bound.py](code100/free_bound.py) | Laguerre extrema, Lagrange inversion, subordination and matrix simulations. | [Output](code100/free_bound-output.txt) |

The last two programs can take several minutes. The [program notes](code100/README.md) give the seeds, tested versions and sampling details. The final digits of numerical results can vary across platforms.

