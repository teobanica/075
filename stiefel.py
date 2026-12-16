"""Free Stiefel spaces beyond 2r < N: the evaluation at a permutation matrix g, restricted
to the first r columns of O_N^+, has a fixed column in degree n when some nonzero xi in
K_n = p_n(W^{otimes n}) satisfies g^{otimes n} xi = xi. For each (N,r) with N/2 <= r < N we
list the distinct permutation frames passing the test in degree 2 (no nonzero subspace V of W
with gV = V), grouped by the first degree with a fixed column (None if none found).
We also check that p_4(R_W x R_W) is nonzero and fixed, at N = 2r, for g swapping W and W^perp,
and that the half-liberated fixed vector of degree 6 lies in K_6 only for r = N at N = 3.
"""
import numpy as np
from itertools import product, permutations
from collections import Counter
from zonal import proj_H


def perm_power(g, n, N):
    digits = np.array(list(product(range(N), repeat=n)))
    img = np.zeros(N ** n, dtype=int)
    for t in range(n):
        img = img * N + np.array(g)[digits[:, t]]
    # Output row j is input row inverse(j). Avoid the dense permutation matrix.
    return np.argsort(img)


def column_space(N, r, n, P):
    idx = [i for i, t in enumerate(product(range(N), repeat=n)) if max(t) < r]
    u, s, vt = np.linalg.svd(P[:, idx], full_matrices=False)
    return u[:, s > 1e-9]


def fixed_columns(g, N, K, n):
    sv = np.linalg.svd(K[perm_power(g, n, N)] - K, compute_uv=False)
    return int((sv < 1e-8).sum())


def degree_two_passes(g, N, r):
    X = np.zeros((N, r))
    for a in range(r):
        X[g[a], a] = 1
    J = np.eye(N)[:, :r]
    return np.linalg.matrix_rank(np.kron(X, X) - np.kron(J, J)) == r * r


print("Distinct permutation frames passing the test in degree 2, by first degree with a fixed column:")
for N, r, nmax in [(2, 1, 6), (3, 2, 6), (4, 2, 6), (4, 3, 5), (5, 3, 5), (5, 4, 4)]:
    P = {n: proj_H(N, n) for n in range(3, nmax + 1)}
    K = {n: column_space(N, r, n, P[n]) for n in P}
    seen = {}
    for g in permutations(range(N)):
        key = g[:r]
        if key in seen or not degree_two_passes(g, N, r):
            continue
        seen[key] = next((n for n in range(3, nmax + 1) if fixed_columns(g, N, K[n], n) > 0), None)
    counts = dict(Counter(seen.values()))
    expected = {(2,1): {4:1}, (3,2): {4:2}, (4,2): {None:4, 4:2},
                (4,3): {4:6}, (5,3): {None:24}, (5,4): {4:24}}
    assert counts == expected[(N, r)], (N, r, counts)
    print(f"  N={N} r={r} (degrees up to {nmax}): {counts}")

print("Boundary vector p_4(R_W x R_W) at N = 2r, for g swapping W and W^perp:")
for r in [1, 2]:
    N = 2 * r
    P4 = proj_H(N, 4)
    RW = sum(np.kron(np.eye(N)[a], np.eye(N)[a]) for a in range(r))
    xi = P4 @ np.kron(RW, RW)
    g = [(i + r) % N for i in range(N)]
    fixed = np.allclose(xi[perm_power(g, 4, N)], xi)
    assert np.linalg.norm(xi) > 1e-8 and fixed
    print(f"  N={N}: |xi|={np.linalg.norm(xi):.6f}, fixed: {fixed}")


def pairing_vector(pairs, N, n):
    v = np.zeros(N ** n)
    for idx in product(range(N), repeat=n):
        if all(idx[a] == idx[b] for a, b in pairs):
            v[np.ravel_multi_index(idx, (N,) * n)] = 1
    return v


print("Half-liberated fixed vectors in H_6 (pairings joining odd and even positions), N=3:")
N, n = 3, 6
P6 = proj_H(N, n)
F = np.array([P6 @ pairing_vector(list(zip(range(0, n, 2), p)), N, n)
              for p in permutations(range(1, n, 2))]).T
u, s, vt = np.linalg.svd(F, full_matrices=False)
F = u[:, s > 1e-9]
print(f"  dimension in H_6: {F.shape[1]}")
for r in range(1, N + 1):
    K = column_space(N, r, n, P6)
    sv = np.linalg.svd(np.hstack([F, -K]), compute_uv=False)
    assert F.shape[1] == 1 and (sv < 1e-8).sum() == int(r == N)
    print(f"  r={r}: intersection with K_6 has dimension {int((sv < 1e-8).sum())}")
