"""Section 4: the free sphere inside the quotient space O_N^+/O_{N-1}^+.

The stabilizer H = O_{N-1}^+ of e_1 has u|_H = 1 + u', and its fixed vectors in u^{otimes k}
are spanned by e_1 on some legs and noncrossing pairings of the coordinates 2..N on the others.
We compute f_k = dim(H_k cap Fix(H)), the multiplicity of u_k in C(O_N^+/O_{N-1}^+), directly
by linear algebra, and check that the vector zeta = sum_{i>=2} e_i x e_1 x e_i lies in H_3,
is H-fixed and is orthogonal to p_3(e_1^{otimes 3}), which spans the degree 3 column space of
the free sphere. Thus the sphere has u_3 multiplicity 1, while the quotient space has 2.
Run with Python 3 and NumPy. Indices start at 0, so e_1 is the coordinate 0.
"""
import numpy as np
from itertools import combinations

TOL = 1e-9


def h_basis(N, k):
    """Orthonormal basis of H_k, the intersection of the kernels of R^* on adjacent legs."""
    if k == 0:
        return np.ones((1, 1))
    rows = []
    R = np.eye(N).reshape(N * N)
    for t in range(k - 1):
        rows.append(np.kron(np.kron(np.eye(N ** t), R[None, :]), np.eye(N ** (k - t - 2))))
    if not rows:
        return np.eye(N)
    _, s, vt = np.linalg.svd(np.vstack(rows))
    return vt[int((s > TOL).sum()):].T


def nc_pairings(points):
    if not points:
        yield []
        return
    a = points[0]
    for j in range(1, len(points), 2):
        inside, outside = points[1:j], points[j + 1:]
        for p in nc_pairings(inside):
            for q in nc_pairings(outside):
                yield [(a, points[j])] + p + q


def stabilizer_fixed(N, k):
    """Spanning vectors of the fixed space of (1 + u')^{otimes k}."""
    vecs = []
    for m in range(k + 1):
        for legs in combinations(range(k), m):
            rest = [t for t in range(k) if t not in legs]
            for pairing in nc_pairings(rest):
                T = np.zeros((N,) * k)
                for idx in np.ndindex(*(N,) * k):
                    if any(idx[t] != 0 for t in legs):
                        continue
                    if any(idx[t] == 0 for t in rest):
                        continue
                    if all(idx[a] == idx[b] for a, b in pairing):
                        T[idx] = 1
                vecs.append(T.reshape(-1))
    return np.array(vecs).T


def catalan(j):
    from math import comb
    return comb(2 * j, j) // (j + 1)


for N in (2, 3, 4, 5):
    kmax = 5 if N <= 4 else 4
    f = []
    for k in range(1, kmax + 1):
        Hk = h_basis(N, k)
        F = stabilizer_fixed(N, k)
        u, s, _ = np.linalg.svd(F, full_matrices=False)
        F = u[:, s > TOL]
        # dimension of the intersection of the 2 subspaces
        sv = np.linalg.svd(Hk.T @ F, compute_uv=False)
        f.append(int((sv > 1 - 1e-9).sum()))
    print(f"N={N}: multiplicities f_k of u_k in C(O_N^+/O_(N-1)^+), k=1..{kmax}: {f}")
    assert f[:3] == [1, 1, 2]
    zeta = np.zeros((N, N, N))
    for i in range(1, N):
        zeta[i, 0, i] = 1
    zeta = zeta.reshape(-1)
    H3 = h_basis(N, 3)
    assert np.allclose(H3 @ (H3.T @ zeta), zeta)
    e = np.zeros(N ** 3)
    e[0] = 1
    p3e = H3 @ (H3.T @ e)
    assert abs(p3e @ zeta) < 1e-12 and np.linalg.norm(p3e) > 0.1
    print(f"  zeta lies in H_3, is orthogonal to p_3(e_1^3), and |p_3(e_1^3)|^2 = {p3e @ p3e:.6f}")
