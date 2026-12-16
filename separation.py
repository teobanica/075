"""Exact matrix checks for the character of C(S_N^+/S_{N-1}^+).

Use integer matrices U[i,j] = 2 R(u_ij), with Python indices starting at 0.
We check the identities used in the proof, not the topological generation
theorem. Run with Python 3 and NumPy.
"""
import numpy as np


def check(n):
    identity = np.eye(2, dtype=int)
    a = np.diag([1, -1])
    b = np.array([[0, 1], [1, 0]])
    U = np.zeros((n, n, 2, 2), dtype=int)
    for k, c in ((0, a), (2, b)):
        U[k, k] = U[k + 1, k + 1] = identity + c
        U[k, k + 1] = U[k + 1, k] = identity - c
    for i in range(4, n):
        U[i, i] = 2 * identity

    # Magic unitary, noncommutative image, and cyclicity of e_1.
    assert np.array_equal(U, U.swapaxes(-1, -2))
    assert np.array_equal(U @ U, 2 * U)
    for axis in (0, 1):
        assert np.all(U.sum(axis=axis) == 2 * identity)
    assert np.any(U[0, 0] @ U[2, 2] != U[2, 2] @ U[0, 0])
    assert np.array_equal(U[2, 2] @ identity[:, 0], [1, 1])

    # The right translation (34) becomes Ad(a). Thus the quotient
    # algebra acts diagonally, and its first entry agrees with the
    # counit on the first column but differs on a cubic invariant.
    perm = list(range(n))
    perm[2], perm[3] = 3, 2
    assert np.array_equal(U[:, perm], a @ U @ a)
    assert np.array_equal(U[:, 0, 0, 0], [2] + [0] * (n - 1))
    cubic = sum(U[2, j] @ U[0, 0] @ U[2, j] for j in range(1, n))
    assert np.array_equal(cubic, 4 * identity)  # 8 R(x) = 4 I

    # Check every coefficient of (R tensor R) Delta on the line
    # spanned by e_1 tensor e_2 + e_2 tensor e_1.
    v = np.array([0, 1, 1, 0])
    sigma = [1, 0] + list(range(2, n))
    for i in range(n):
        for j in range(n):
            square = sum(np.kron(U[i, k], U[k, j]) for k in range(n))
            assert np.array_equal(square @ v, 4 * (i == sigma[j]) * v)
    print(f"N={n}: magic, cyclicity and (34) verified; "
          "first column fixed, cubic value 1/2, tensor square gives (12).")


if __name__ == "__main__":
    for n in (4, 5, 6):
        check(n)
