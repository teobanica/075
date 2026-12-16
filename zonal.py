"""Zonal polynomials of the free sphere: phi_n = P_n(x_1).

For O_N^+ with N >= 2, let xi_n = p_n e_1^{otimes n}, with p_n the projection onto H_n.
For a real unit vector y, the value of phi_n at the point y is
    <p_n y^{otimes n}, p_n e_1^{otimes n}> / ||p_n e_1^{otimes n}||^2.
We check that this equals P_n(y_1), where P_0 = 1, P_1 = t and
    t P_n = (1 - s_n) P_{n+1} + s_n P_{n-1},
    s_{2k} = d_{k-1}(d_k - d_{k-1}) / d_{2k},  s_{2k-1} = d_{k-1}(d_{k-1} - d_{k-2}) / d_{2k-1},
and that P_{2k}(0) = (-1)^k / (d_k - d_{k-1}), P_{2k+1}(0) = 0.
"""
import numpy as np


def proj_H(N, n):
    """Projection onto H_n, the intersection of the kernels of R^* on adjacent legs."""
    if n <= 1:
        return np.eye(N ** n)
    Rs = np.eye(N).reshape(1, N * N)
    A = np.vstack([np.kron(np.kron(np.eye(N ** k), Rs), np.eye(N ** (n - k - 2)))
                   for k in range(n - 1)])
    u, s, vt = np.linalg.svd(A)
    ker = vt[(s > 1e-9).sum():].T
    return ker @ ker.T


def dims(N, m):
    d = [1, N]
    while len(d) <= m:
        d.append(N * d[-1] - d[-2])
    return d


def s_coeff(N, n):
    d = dims(N, n + 1)
    dd = lambda j: 0 if j < 0 else d[j]
    k = (n + 1) // 2
    if n % 2 == 0:
        return dd(k - 1) * (dd(k) - dd(k - 1)) / dd(n)
    return dd(k - 1) * (dd(k - 1) - dd(k - 2)) / dd(n)


def zonal(N, nmax, t):
    P = [1.0, t]
    for n in range(1, nmax):
        s = s_coeff(N, n)
        P.append((t * P[n] - s * P[n - 1]) / (1 - s))
    return P


def tensor_power(v, n):
    out = np.array([1.0])
    for _ in range(n):
        out = np.kron(out, v)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    worst = 0.0
    for N, nmax in [(2, 8), (3, 6), (4, 5), (5, 4)]:
        d = dims(N, nmax)
        projections = {n: proj_H(N, n) for n in range(1, nmax + 1)}
        e1 = np.zeros(N); e1[0] = 1
        for t in [0.0, 0.3, -0.7, rng.uniform(-1, 1)]:
            y = rng.normal(size=N); y[0] = 0; y *= np.sqrt(1 - t * t) / np.linalg.norm(y); y[0] = t
            P = zonal(N, nmax, t)
            for n in range(1, nmax + 1):
                pn = projections[n]
                a = pn @ tensor_power(e1, n)
                value = (pn @ tensor_power(y, n)) @ a / (a @ a)
                worst = max(worst, abs(value - P[n]))
        P0 = zonal(N, nmax, 0.0)
        print(f"N={N}: P_n(0) =", " ".join(f"{x:+.6f}" for x in P0[1:]))
        print("      formula =", " ".join(f"{0 if n % 2 else (-1) ** (n // 2) / (d[n // 2] - d[n // 2 - 1]):+.6f}"
                                     for n in range(1, nmax + 1)))
        assert all(abs(P0[n] - (0 if n % 2 else (-1)**(n//2)/(d[n//2]-d[n//2-1]))) < 1e-10
                   for n in range(1, nmax+1))
    assert worst < 1e-10
    print(f"max |phi_n(y) - P_n(y_1)| over all tests: {worst:.2e}")
