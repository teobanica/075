"""Quotient spaces of group duals: inner faithfulness versus intermediate quotients.

For G the dual of a finite group Gamma and Theta a normal subgroup, C(G/H) = C*(Theta).
For a character chi of Theta, with kernel K, we compare:
  relative inner faithfulness: K is trivial,
  least quotient is the full space: K contains no nontrivial normal subgroup of Gamma.
Theta is taken to be an elementary abelian 2-group, so its characters are the
multiplicative maps Theta -> {1,-1}.
"""
from itertools import product


def compose(g, h):
    return tuple(g[h[i]] for i in range(len(g)))


def inverse(g):
    inv = [0] * len(g)
    for i, gi in enumerate(g):
        inv[gi] = i
    return tuple(inv)


def closure(gens):
    n = len(gens[0])
    ident = tuple(range(n))
    seen, todo = {ident}, [ident]
    while todo:
        g = todo.pop()
        for s in gens:
            h = compose(s, g)
            if h not in seen:
                seen.add(h)
                todo.append(h)
    return seen


def subgroups(theta):
    elems = sorted(theta)
    ident = tuple(range(len(elems[0])))
    others = [g for g in elems if g != ident]
    result = []
    for mask in product([0, 1], repeat=len(others)):
        S = {ident} | {g for g, m in zip(others, mask) if m}
        if all(compose(a, b) in S for a in S for b in S):
            result.append(frozenset(S))
    return result


def characters(theta):
    elems = sorted(theta)
    for values in product([1, -1], repeat=len(elems)):
        chi = dict(zip(elems, values))
        if all(chi[compose(a, b)] == chi[a] * chi[b] for a in elems for b in elems):
            yield chi


def compare(name, gamma, theta):
    ident = tuple(range(len(next(iter(gamma)))))
    normal = [S for S in subgroups(theta) if len(S) > 1 and
              all(compose(compose(g, s), inverse(g)) in S for g in gamma for s in S)]
    stats = {"total": 0, "relative": 0, "least": 0, "least only": 0}
    for chi in characters(theta):
        K = {g for g in theta if chi[g] == 1}
        c1 = K == {ident}
        c4 = not any(S <= K for S in normal)
        stats["total"] += 1
        stats["relative"] += c1
        stats["least"] += c4
        stats["least only"] += c4 and not c1
    print(f"{name:34s} |Gamma|={len(gamma):3d} |Theta|={len(theta)}  {stats}")


# dihedral group of order 8 on the vertices of a square, Theta = {1, r^2, s, r^2 s}
r = (1, 2, 3, 0)
s = (0, 3, 2, 1)
D4 = closure([r, s])
r2 = compose(r, r)
compare("D_4, Theta = <r^2, s>", D4, closure([r2, s]))
# symmetric group S_4, Theta = Klein group V_4
S4 = closure([(1, 0, 2, 3), (1, 2, 3, 0)])
compare("S_4, Theta = V_4", S4, closure([(1, 0, 3, 2), (2, 3, 0, 1)]))
# hyperoctahedral group H_3 on 6 points (i, i+3 antipodal), Theta = sign changes Z_2^3
flips = [tuple((j + 3) % 6 if j % 3 == a else j for j in range(6)) for a in range(3)]
H3 = closure(flips + [(1, 0, 2, 4, 3, 5), (0, 2, 1, 3, 5, 4)])
compare("H_3, Theta = Z_2^3 (sign changes)", H3, closure(flips))
