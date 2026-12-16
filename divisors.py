"""Section 8: the finite algebra test and the sharp threshold for r<N.

Exhaust all distinct permutation frames through N=7 by exact finite-set
operations. Check the predicted threshold against the first failures, and
against the linear-algebra iteration for the block cycles through N=12.
The small-frame enumeration is independent of projection/tensor SVDs.
"""
from itertools import permutations
from math import gcd
import numpy as np


def exact_dimension(g, r):
    # The degree-two test passes iff every cycle meets V. Equivalently
    # the sets g^j V cover all coordinates. In that case the invariant
    # algebra in D consists of diagonal matrices constant on each of
    # these sets: intersect all conjugates of D along the finite orbit.
    N = len(g)
    blocks = [{i} for i in range(N)]
    V = set(range(r, N))
    seen = set()
    while frozenset(V) not in seen:
        seen.add(frozenset(V))
        meet = [b for b in blocks if not b.isdisjoint(V)]
        blocks = [b for b in blocks if b.isdisjoint(V)] + [set.union(*meet)]
        V = {g[i] for i in V}
    if len(set().union(*seen)) < N:
        return None
    return len(blocks)


def matrix_iteration(g, r):
    # In a basis of matrix units conjugation permutes ordered pairs.
    N = len(g)
    P = np.eye(N)[:, g]
    T = np.kron(P, P)
    J = np.eye(N)[:, :r]
    W = np.kron(J, J)
    assert np.linalg.matrix_rank(T @ W - W) == r*r
    I_V = np.diag([0]*r + [1]*(N-r)).ravel()/np.sqrt(N-r)
    Q = np.column_stack((W, I_V))
    for _ in range(r*r+1):
        R = T @ Q
        residual = R - Q @ (Q.T @ R)
        _, s, vh = np.linalg.svd(residual, full_matrices=False)
        if max(s) < 1e-8:
            return Q.shape[1]
        Q = Q @ vh[s < 1e-8].T
    raise AssertionError("Iteration did not stabilize")


def block_cycle(N, k):
    # t blocks of size k, cycled so that their last elements wrap around.
    t = N // k
    order = [b*k+i for i in range(k) for b in range(t)]
    g = [0]*N
    for a, b in zip(order, order[1:]+order[:1]):
        g[a] = b
    return tuple(g)


for N in range(2, 8):
    failures = []
    for r in range(1, N):
        seen = set()
        fail = 0
        for g in permutations(range(N)):
            if g[:r] in seen:
                continue
            seen.add(g[:r])
            d = exact_dimension(g, r)
            if d is not None and d > 1:
                assert N % d == 0 and N // d >= N-r
                fail += 1
        failures.append(fail)
    divisor = max(gcd(N, a) for a in range(1, N))
    assert [r for r, f in enumerate(failures, 1) if f] == list(range(N-divisor, N))
    print(f"N={N}: pass 2, fail 4 by r=1,...,{N-1}: {failures}")

checks = 0
for N in range(2, 13):
    for k in range(1, N):
        if N % k:
            continue
        g = block_cycle(N, k)
        for r in range(N-k, N):
            d = exact_dimension(g, r)
            assert d == matrix_iteration(g, r) and d >= N//k
            checks += 1
print(f"Verified {checks} block cycles/widths through N=12 by matrix iteration.")
