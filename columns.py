"""Columns of the free Stiefel spaces: checks for Lemma 8.1 and Lemma 8.2.

H_n is the intersection of the kernels of R^* on adjacent legs, p_n its projection,
W = span(e_1,...,e_r), Q the projection onto W, and K_n = p_n(W^{otimes n}).
We check the Jones-Wenzl recursion with the new leg on the left,
    p_n = 1 - (d_{n-2}/d_{n-1}) C C^*  on H x H_{n-1},  C = (1 x p_{n-1})(R x 1),
compute the minimum of Tr(Q D_xi) = ||(Q x 1) xi||^2 over unit vectors xi in K_n,
compared with the bound 1 - r/(N-1) of Lemma 8.2, and show that at N = 4, r = 2
the column p_2(e_11 + e_22) has scalar first marginal D_xi = 1/4.
"""
import numpy as np
from fractions import Fraction
from itertools import product
from zonal import proj_H, dims


def wenzl_error(N, n):
    d = dims(N, n)
    pn, pn1, pn2 = proj_H(N, n), proj_H(N, n - 1), proj_H(N, n - 2)
    R = np.eye(N).reshape(N * N, 1)
    C = np.kron(np.eye(N), pn1) @ np.kron(R, np.eye(N ** (n - 2))) @ pn2
    return np.abs(pn - (np.kron(np.eye(N), pn1) - d[n - 2] / d[n - 1] * C @ C.T)).max()


def min_marginal(N, r, n):
    pn = proj_H(N, n)
    idx = [i for i, t in enumerate(product(range(N), repeat=n)) if max(t) < r]
    u, s, vt = np.linalg.svd(pn[:, idx], full_matrices=False)
    K = u[:, s > 1e-9]
    Q1 = np.kron(np.diag([1.0] * r + [0.0] * (N - r)), np.eye(N ** (n - 1)))
    return K.shape[1], np.linalg.eigvalsh(K.T @ Q1 @ K).min()


print("Jones-Wenzl recursion, max error:")
for N, n in [(3, 2), (3, 3), (3, 4), (4, 4), (5, 3)]:
    error = wenzl_error(N, n)
    assert error < 1e-10
    print(f"  N={N} n={n}: {error:.1e}")

print("Lemma 8.2: min Tr(QD) over unit vectors of K_n, against the bound 1-r/(N-1)")
for N, r, nmax in [(3, 1, 5), (5, 2, 4), (4, 2, 5), (3, 2, 5)]:
    for n in range(2, nmax + 1):
        dimK, m = min_marginal(N, r, n)
        if 2*r < N:
            assert m + 1e-10 >= 1-r/(N-1) > r/N
        f = Fraction(m).limit_denominator(1000)
        print(f"  N={N} r={r} n={n}: dim K_n={dimK:3d}  min={m:.12f} ~ {f}"
              f"  bound={1 - r / (N - 1):.4f}  r/N={r / N:.4f}")


A = np.diag([1.0, 1.0, 0.0, 0.0])
X = A - np.trace(A) / 4 * np.eye(4)
D = X @ X.T / np.trace(X @ X.T)
print("N=4, r=2: p_2(e_11+e_22) =", np.diag(X), " normalized D_xi =", np.diag(D))
assert np.allclose(D, np.eye(4)/4)
