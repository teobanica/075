"""Exact check of the eight-point action of the dual of S4 extended by Z2.

The algebra basis is (g,t) for g tensor delta_t. All matrix entries in U
are multiplied by 4, so only integer arithmetic is needed. No dependencies.
"""
from collections import Counter
from itertools import permutations, product


def multiply(g, h):
    return tuple(g[k] for k in h)


def swap(i, j):
    p = list(range(4))
    p[i-1], p[j-1] = p[j-1], p[i-1]
    return tuple(p)


def subgroup(gens):
    found, pending = {identity}, [identity]
    while pending:
        h = pending.pop()
        for g in gens:
            k = multiply(g, h)
            if k not in found:
                found.add(k)
                pending.append(k)
    return found


def scaled(n, v):
    return {key: n * a for key, a in v.items() if n * a}


def total(vectors):
    v = Counter()
    for x in vectors:
        v.update(x)
    return scaled(1, v)


def times(x, y):
    v = Counter()
    for (g, r), a in x.items():
        for (h, s), b in y.items():
            if r == s:
                v[multiply(g, h), r] += a * b
    return scaled(1, v)


def tensor(x, y):
    return {(i, j): a * b for i, a in x.items() for j, b in y.items()}


def coproduct(x):
    v = Counter()
    for (g, t), a in x.items():
        for r in K:
            h = multiply(twist, multiply(g, twist)) if r else g
            v[(g, r), (h, r ^ t)] += a
    return scaled(1, v)


def entry(row, col):
    i, c, d = row
    j, e, f = col
    a, b = pairs[i]
    s, t = (-1)**(c + e), (-1)**(d + f)
    return {(identity, i ^ j): 1, (a, i ^ j): s,
            (b, i ^ j): t, (multiply(a, b), i ^ j): s*t}


K = (0, 1)
X = list(product(K, repeat=3))
identity = tuple(range(4))
one = {(identity, r): 1 for r in K}
twist = swap(2, 3)
pairs = [(swap(1, 2), swap(3, 4)), (swap(1, 3), swap(2, 4))]
U = {(x, y): entry(x, y) for x in X for y in X}
for v in U.values():
    assert v and all(multiply(g, g) == identity for g, _ in v)
for x in X:
    for row in ([U[x, y] for y in X], [U[y, x] for y in X]):
        assert total(row) == scaled(4, one)
        for i, v in enumerate(row):
            for j, w in enumerate(row):
                assert times(v, w) == (scaled(4, v) if i == j else {})
    for y in X:
        assert scaled(4, coproduct(U[x, y])) == total(
            tensor(U[x, z], U[z, y]) for z in X)
print("8 points, 64 nonzero entries: magic and coproduct verified")

# The sector projections and four generating transpositions are recovered.
base = (0, 0, 0)
for i in K:
    assert total(U[x, base] for x in X if x[0] == i) == {(identity, i): 4}
    for bit, g in enumerate(pairs[i], 1):
        assert total(scaled((-1)**x[bit], U[x, (j, 0, 0)])
                     for x in X if x[0] == i for j in K) == {(g, t): 4 for t in K}
S4 = set(permutations(identity))
assert subgroup([g for pair in pairs for g in pair]) == S4
print("Faithful action: the entries generate the 48-dimensional algebra")

for i, c in product(K, repeat=2):
    for j, e, f in X:
        q = total(U[(i, c, d), (j, e, f)] for d in K)
        assert q == {(identity, i ^ j): 2, (pairs[i][0], i ^ j): 2*(-1)**(c+e)}
block = total(U[base, (0, 0, d)] for d in K)
a0 = pairs[0][0]
assert block == {(identity, 0): 2, (a0, 0): 2}
conjugates = {swap(g[0]+1, g[1]+1) for g in S4}
assert a0 in conjugates and subgroup(conjugates) == S4
print("4 invariant blocks of size 2: fixing the base block kills Z2 and S4")
