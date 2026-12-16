"""The 4 points of Theorem 6.1: X = {-1,1}^4/2, Y = {x_1+x_2+x_3-2x_4 = 1/2}.
Lists the intersection, its Gram matrix D, det D, and D(1,1,1,1)^t."""
import numpy as np
from itertools import product

X = [np.array(s) / 2 for s in product([1, -1], repeat=4)]
Z = [x for x in X if abs(x @ np.array([1, 1, 1, -2]) - 0.5) < 1e-12]
Z.sort(key=lambda x: -x[3])
for z in Z:
    print("point 2x =", (2 * z).astype(int))
M = np.array(Z).T
D = M.T @ M
print("Gram matrix:\n", D)
print("det D =", round(np.linalg.det(D), 12), "  D(1,1,1,1)^t =", D @ np.ones(4))
assert len(Z) == 4 and np.allclose(D @ np.ones(4), [-0.5, 0.5, 0.5, 0.5])
assert np.isclose(np.linalg.det(D), 0.25)
