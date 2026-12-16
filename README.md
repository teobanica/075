# The inner faithfulness problem for quotient space models

Computations accompanying the paper. All scripts use Python 3 and NumPy.
The saved text files are the standard output from a run with Python 3.12.16
and NumPy 2.3.5, except frames.txt and spherequotient.txt, from a run with NumPy 2.5.3. Floating-point residuals depend on the platform.

Run the following commands from this folder. The loop writes a new set of
outputs to a separate directory. One BLAS thread is sufficient.

~~~sh
mkdir -p results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for source in *.py
do
    python3 "$source" > "results/$(basename "$source" .py).txt" || exit 1
done
~~~

Each script also runs individually, for example 'python3 divisors.py'.
Keep zonal.py next to columns.py and stiefel.py, which import its functions.
Indices in the scripts generally start at zero.

| Section | Script | Computation |
| --- | --- | --- |
| 4 | quotients.py | Enumerates characters and normal subgroups for the two quotient tests. |
| 4 | stabilizer.py | Computes fixed dimensions through degree 3 for N=4,5. |
| 4 | separation.py | Checks the two-block character, cubic observable and tensor-square line by exact arithmetic for N=4,5,6. |
| 4 | spherequotient.py | Computes the multiplicities of u_k in C(O_N^+/O_{N-1}^+) and the extra degree 3 column. |
| 5 | orbitals.py | Compares orbital connectivity, subgroup generation and 4000-step Cesaro means in six classical groups. |
| 5 | blocks.py | Checks the 8-point action and its block stabilizer in the finite group algebra. |
| 6 | points.py | Computes the intersection of the cube and the affine sphere, and its Gram matrix. |
| 8 | columns.py | Tests the Jones-Wenzl recursion and minimum first marginal by numerical linear algebra. |
| 8 | stiefel.py | Tests projected tensors for distinct permutation frames. None means no failure in the reported degree range. |
| 8 | divisors.py | Enumerates permutation frames through N=7 by exact set operations and tests the matrix iteration on 49 block cycles and widths through N=12. |
| 8 | frames.py | Recomputes the frames at N=6 from fixed columns in degrees 2,3,4, tests the degree 4 theorem on random models, and checks the cutoff r<N-d through N=7. |
| 9 | zonal.py | Compares zonal polynomials and direct tensor projections, including the values at zero. |

The script frames.py takes a few minutes. The tensor computations in stiefel.py use the most memory. The projection
matrices can have 4096 rows and columns. The implementation uses a singular
value threshold of 1e-9 for column spaces and 1e-8 for fixed columns.
The finite tests illustrate the results. The proofs in the paper apply
independently of numerical tolerances or enumeration bounds.
