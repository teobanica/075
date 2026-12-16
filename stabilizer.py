"""The quotient space S_N^+/S_{N-1}^+: dimensions of the fixed spaces of the stabilizer
H = S_{N-1}^+ (u_11 = 1) in u^{otimes k}, from noncrossing partitions on the points 2..N,
compared with sum_j binom(k,j) Catalan(j), and the resulting dimensions f_k of the
H-fixed spaces of the irreducible representations u_k of S_N^+."""
import numpy as np
from itertools import product, combinations
from math import comb


def noncrossing_partitions(points):
    points = list(points)
    if not points:
        yield []
        return
    first, rest = points[0], points[1:]
    for size in range(len(rest) + 1):
        for others in combinations(rest, size):
            block = [first, *others]
            gaps, prev = [], first
            for b in list(others) + [None]:
                stop = b if b is not None else max(points) + 1
                gaps.append([p for p in rest if prev < p < stop and p not in others])
                prev = b if b is not None else prev
            for parts in product(*[list(noncrossing_partitions(g)) for g in gaps]):
                yield [block] + [blk for part in parts for blk in part]


def fixed_dimension(N, k):
    vectors = []
    for legs in range(k + 1):
        for A in combinations(range(k), legs):
            rest = [i for i in range(k) if i not in A]
            for part in noncrossing_partitions(rest):
                v = np.zeros(N ** k)
                for idx in product(range(N), repeat=k):
                    if any(idx[a] != 0 for a in A) or any(idx[i] == 0 for i in rest):
                        continue
                    if all(len({idx[i] for i in blk}) == 1 for blk in part):
                        v[np.ravel_multi_index(idx, (N,) * k)] = 1
                vectors.append(v)
    return np.linalg.matrix_rank(np.array(vectors))


catalan = [1, 1, 2, 5, 14]
for N in (4, 5):
    dims = [int(fixed_dimension(N, k)) for k in range(1, 4)]
    predicted = [sum(comb(k, j) * catalan[j] for j in range(k + 1)) for k in range(1, 4)]
    assert dims == predicted == [2, 5, 15]
    print(f"N={N}: H-fixed dimensions in u^k, k=1,2,3: {dims}; formula: {predicted}")
    f1 = dims[0] - 1
    f2 = dims[1] - 2 - 3 * f1
    f3 = dims[2] - 5 - 9 * f1 - 5 * f2
    assert (f1, f2, f3) == (1, 0, 1)
    print(f"H-fixed dimensions of u_1, u_2, u_3: {f1}, {f2}, {f3}")
