"""Section 8: independent tensor checks of the degree 4 theorem and of the divisor criterion.

For the first r columns of O_N^+ a fixed column in degree n is a nonzero xi in
K_n = p_n(W^{otimes n}) with pi(u_n xi) = xi tensor 1. For a model given by a direct sum of
characters at orthogonal matrices g_j this means g_j^{otimes n} xi = xi for every j. For the
2 by 2 model of the half-liberated group at unitary matrices g_j, it means that xi is fixed
by g_j tensor conj(g_j) tensor ... and by the conjugate pattern, in even degrees n.

The spaces H_n are built recursively as the kernels of the contractions on adjacent legs, and
fixed vectors are found by compressing to K_n, so that nothing here uses the Jones-Wenzl
recursion or the projection routine of zonal.py.

Part 1. All distinct permutation frames at N=6, r=3,4,5: tests in degrees 2, 3, 4.
Part 2. Random models (signed permutations, rotations of finite order, half-liberated models):
        whenever degrees 2 and 4 pass, no fixed column appears up to the maximal degree.
Part 3. For N<=7 and 1<=r<N, the cutoff r<N-d of Theorem E against the permutation search.
Run with Python 3 and NumPy. Indices start at 0.
"""
import numpy as np
from itertools import permutations
from math import gcd

rng = np.random.default_rng(2026)
TOL = 1e-8


def h_basis(N, nmax):
    """Orthonormal bases B[n] of H_n inside (C^N)^{otimes n}, n=0..nmax."""
    B = {0: np.ones((1, 1)), 1: np.eye(N)}
    R = np.eye(N).reshape(N * N)
    for n in range(2, nmax + 1):
        prev = np.kron(B[n - 1], np.eye(N))            # H_{n-1} tensor H, isometry
        con = np.kron(np.eye(N ** (n - 2)), R[None, :]) @ prev
        _, s, vt = np.linalg.svd(con)
        rank = int((s > TOL).sum())
        B[n] = prev @ vt[rank:].T
    return B


def k_basis(B, N, r, n):
    """Orthonormal basis of K_n = p_n(W^{otimes n})."""
    if n == 0:
        return np.ones((1, 1))
    grid = np.indices((N,) * n).reshape(n, -1)
    cols = np.where(grid.max(axis=0) < r)[0]
    M = B[n].T[:, cols]                                  # coordinates of p_n e_I, I in W^n
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    return B[n] @ u[:, s > 1e-9]


def apply_legs(mats, Q, N):
    """Apply mats[0] on leg 1, mats[1] on leg 2, ... to the columns of Q."""
    n = len(mats)
    T = Q.reshape((N,) * n + (Q.shape[1],))
    for leg, g in enumerate(mats):
        T = np.moveaxis(np.tensordot(g, T, axes=([1], [leg])), 0, leg)
    return T.reshape(N ** n, Q.shape[1])


def fixed_dim(Q, patterns, N):
    """Dimension of the common fixed space in span(Q) of the given leg patterns."""
    if Q.shape[1] == 0:
        return 0
    rows = [Q.conj().T @ apply_legs(p, Q, N) - np.eye(Q.shape[1]) for p in patterns]
    s = np.linalg.svd(np.vstack(rows), compute_uv=False)
    return int((s < 1e-7).sum())


def char_patterns(gs, n):
    return [[g] * n for g in gs]


def half_patterns(gs, n):
    if n % 2:
        return None                                       # odd powers are off-diagonal
    pats = []
    for g in gs:
        pats.append([g if t % 2 == 0 else g.conj() for t in range(n)])
        pats.append([g.conj() if t % 2 == 0 else g for t in range(n)])
    return pats


def first_failures(N, r, gs, kind, K, nmax):
    out = []
    for n in range(1, nmax + 1):
        pats = char_patterns(gs, n) if kind == "char" else half_patterns(gs, n)
        if pats is not None and fixed_dim(K[n], pats, N) > 0:
            out.append(n)
    return out


def perm_matrix(g):
    N = len(g)
    P = np.zeros((N, N))
    P[list(g), list(range(N))] = 1
    return P


# Part 1
print("Part 1. Distinct permutation frames at N=6 (fixed column tests by tensors):")
N = 6
B = h_basis(N, 4)
for r in (3, 4, 5):
    K = {n: k_basis(B, N, r, n) for n in (1, 2, 3, 4)}
    seen, stats = set(), {"pass 2, fail 4": 0, "pass 2 and 4": 0, "fail 2": 0}
    for g in permutations(range(N)):
        if g[:r] in seen:
            continue
        seen.add(g[:r])
        fails = first_failures(N, r, [perm_matrix(g)], "char", K, 4)
        assert 3 not in fails or 2 in fails or 4 in fails
        if 2 in fails:
            stats["fail 2"] += 1
        elif 4 in fails:
            stats["pass 2, fail 4"] += 1
        else:
            stats["pass 2 and 4"] += 1
    print(f"  r={r}: {len(seen)} frames, dim K_4={K[4].shape[1]}: {stats}")

# Part 2
print("Part 2. Random models: if degrees 2 and 4 pass, all degrees up to nmax pass.")


def signed_perm(N):
    return perm_matrix(rng.permutation(N)) * rng.choice([-1, 1], N)


def finite_rotation(N):
    g = np.eye(N)
    i, j = rng.choice(N, 2, replace=False)
    t = 2 * np.pi / rng.choice([3, 4, 5, 6])
    g[np.ix_([i, j], [i, j])] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return g @ signed_perm(N)


def unitary(N):
    z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    q, _ = np.linalg.qr(z)
    return q


def torsion_unitary(N):
    return np.diag(np.exp(2j * np.pi * rng.integers(0, 6, N) / 6)) @ perm_matrix(rng.permutation(N))


for N, nmax, trials in ((2, 8, 60), (3, 7, 60), (4, 6, 40), (5, 5, 20)):
    B = h_basis(N, nmax)
    for r in range(1, N):
        K = {n: k_basis(B, N, r, n) for n in range(1, nmax + 1)}
        tally = {}
        for t in range(trials):
            kind = "char" if t % 3 else "half"
            if kind == "char":
                gs = [rng.choice([signed_perm, finite_rotation])(N) for _ in range(rng.integers(1, 3))]
            else:
                gs = [rng.choice([unitary, torsion_unitary])(N) for _ in range(rng.integers(1, 3))]
            fails = first_failures(N, r, gs, kind, K, nmax)
            if 2 not in fails and 4 not in fails:
                assert not fails, (N, r, kind, fails)
            key = min(fails) if fails else None
            tally[key] = tally.get(key, 0) + 1
        print(f"  N={N} r={r} degrees 1..{nmax}: first failing degree {dict(sorted(tally.items(), key=str))}")

# Part 3
print("Part 3. Cutoff r<N-d, d the largest proper divisor, against permutation frames:")
for N in range(2, 8):
    d = max(gcd(N, a) for a in range(1, N))
    B = h_basis(N, 4)
    found = []
    for r in range(1, N):
        K = {n: k_basis(B, N, r, n) for n in (2, 4)}
        seen, hit = set(), False
        for g in permutations(range(N)):
            if g[:r] in seen:
                continue
            seen.add(g[:r])
            P = perm_matrix(g)
            if fixed_dim(K[2], [[P] * 2], N) == 0 and fixed_dim(K[4], [[P] * 4], N) > 0:
                hit = True
                break
        found.append(hit)
        assert hit == (r >= N - d), (N, r)
    print(f"  N={N}, d={d}: degree 4 needed for r = {[r for r, h in enumerate(found, 1) if h]}")
