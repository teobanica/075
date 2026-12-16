# The inner faithfulness problem for quotient space models

**Banica, GPT and Claude, December 2026**

We study inner faithfulness for matrix models of quantum homogeneous spaces $G\to X$, coming from invariant subalgebras of $Pol(G)$. The main results are as follows.

- **Relative inner faithfulness.** With the action given, the absence of nontrivial fixed columns is equivalent to recovery of the invariant integral by Cesàro averages of convolution powers.
- **Intermediate quotients.** For a quotient $G/H$, every model factors through a least intermediate quotient $L/H$. Relative inner faithfulness implies $L=G$. The converse holds classically, but fails for a character of $C(S_N^+/S_{N-1}^+)$ at each $N\geq4$.
- **Finite spaces.** For transitive $G\subset S_N^+$, a model is inner faithful precisely when a graph built from the orbitals is connected. This gives a quantum analogue of Higman's criterion.
- **Free Stiefel manifolds.** For the first $r < N$ columns of $O_N^+$, degrees 2 and 4 suffice to test inner faithfulness. Degree 2 alone suffices if and only if $r < N-d$, with $d$ the largest proper divisor of $N$.
- **Spheres.** For $N\geq3$, a model of the classical, half-liberated or free real sphere is inner faithful precisely when $X_1^2\neq1$.
- **Affine images.** A least affine homogeneous image can fail to exist already for 4 points in $S^3$.

The paper also treats affine relations, marked crossed products, and the recovery of coefficient spaces with torus fibers.

## Contents

- the paper, PDF and LaTeX source
- 12 Python programs, each with its saved output (.txt)
- LICENSE (MIT)

## Programs

| File | Content | Section |
| --- | --- | --- |
| quotients.py | Enumerates characters and normal subgroups for the 2 quotient tests | 4 |
| stabilizer.py | Computes fixed dimensions through degree 3 for N=4,5 | 4 |
| separation.py | Checks the 2-block character, cubic observable and tensor-square line by exact arithmetic for N=4,5,6 | 4 |
| spherequotient.py | Computes the multiplicities of u_k in C(O_N^+/O_{N-1}^+) and the extra degree 3 column | 4 |
| orbitals.py | Compares orbital connectivity, subgroup generation and 4000-step Cesàro means in 6 classical groups | 5 |
| blocks.py | Checks the 8-point action and its block stabilizer in the finite group algebra | 5 |
| points.py | Computes the intersection of the cube and the affine sphere, and its Gram matrix | 6 |
| columns.py | Tests the Jones-Wenzl recursion and the minimum first marginal by numerical linear algebra | 8 |
| stiefel.py | Tests projected tensors for distinct permutation frames | 8 |
| divisors.py | Enumerates permutation frames through N=7 by exact set operations, and tests the matrix iteration on block cycles through N=12 | 8 |
| frames.py | Recomputes the frames at N=6 from fixed columns in degrees 2,3,4, tests the degree 4 theorem on random models, and checks the cutoff r<N-d through N=7 | 8 |
| zonal.py | Compares zonal polynomials and direct tensor projections, including the values at zero | 9 |

## Running the code

All programs use Python 3 and NumPy. The saved outputs are from a run with Python 3.12.16 and NumPy 2.3.5, except frames.txt and spherequotient.txt, from a run with NumPy 2.5.3. Floating-point residuals depend on the platform.

Each program runs individually, for example `python3 divisors.py`. To rerun everything, writing a new set of outputs to a separate directory:

~~~sh
mkdir -p results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for source in *.py
do
    python3 "$source" > "results/$(basename "$source" .py).txt" || exit 1
done
~~~

Keep zonal.py next to columns.py and stiefel.py, which import its functions. Indices in the programs generally start at zero. The program frames.py takes a few minutes, and stiefel.py uses the most memory, with projection matrices of size up to 4096. The finite tests illustrate the results, and the proofs in the paper do not depend on them.
