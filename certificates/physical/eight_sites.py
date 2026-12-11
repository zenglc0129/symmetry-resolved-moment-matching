"""Eight-site exact rank, Laurent and finite-field certificates."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import math

import numpy as np
import sympy as sp

from chain import generate

Z = sp.Symbol("z")
SQ2, SQ17 = sp.sqrt(2), sp.sqrt(17)


def components():
    states = sorted(sum(1<<j for j in occ) for occ in combinations(range(8),4))
    adjacency = {}
    def bit(w,j):
        return (w>>(j%8))&1
    for w in states:
        adjacency[w] = {w^(1<<j)^(1<<((j+1)%8)) for j in range(8)
                        if bit(w,j)!=bit(w,j+1) and bit(w,j-1)==bit(w,j+2)}
    unvisited = set(states)
    while unvisited:
        stack = [min(unvisited)]
        seen = set(stack)
        while stack:
            w = stack.pop()
            for nxt in adjacency[w]-seen:
                seen.add(nxt)
                stack.append(nxt)
        unvisited.difference_update(seen)
        ws = sorted(seen)
        fourth = np.array([[4*int(v in adjacency[w]) for v in ws] for w in ws])
        for i,w in enumerate(ws):
            fourth[i,i] = sum(1-2*(bit(w,j)^bit(w,j+2)) for j in range(8))
        yield ws, fourth, [np.array([bit(w,j) for w in ws]) for j in (0,4)]


def qmul(a,b):
    # Pairs of integer matrices denote A+sqrt(2)*B.
    return (a[0]@b[0]+2*(a[1]@b[1]), a[0]@b[1]+a[1]@b[0])


def verify_gram(ws, fourth, occ):
    assert len(ws)==12 and not np.any(fourth%4)
    h = (fourth//4).astype(object)
    eye = np.eye(len(ws),dtype=object)
    hh = h@h
    assert not np.any(h@(hh-4*eye)@(hh-8*eye))
    # Three real polynomials give 256 times the projections for squared H.
    p0 = 8*(hh-4*eye)@(hh-8*eye)
    p4 = 16*hh@(8*eye-hh)
    p8 = 8*hh@(hh-4*eye)
    assert np.array_equal(p0+p4+p8,256*eye)
    v4, v8 = h@p4, h@p8
    assert not np.any(v4%4) and not np.any(v8%8)
    sub = np.ix_(np.flatnonzero(occ[1]),np.flatnonzero(occ[0]))
    one, two = p0[sub], p4[sub]//2
    three = (v4//4)[sub]
    four, five = p8[sub]//2,(v8//8)[sub]
    ident = np.eye(len(one),dtype=object)
    distinct_tau = set()
    for x,y in product(range(1,14),repeat=2):
        # Forward and reversed characters scaled by 256*x*y.
        a = x*y*one + (x*x+1)*y*two+(y*y+1)*x*four
        b = (x*x-1)*y*three
        c = (y*y-1)*x*five
        g0,g1 = qmul((a+b,c),((a-b).T,-c.T))
        den = (256*x*y)**2
        t0,t1 = np.trace(g0)-2*den,np.trace(g1)
        prod1 = qmul((g0,g1),(g0-den*ident,g1))
        a0,a1 = qmul(prod1,(2*g0-t0*ident,2*g1-t1*ident))
        assert not (np.any(a0) or np.any(a1))
        distinct_tau.add((Fraction(t0,2*den),Fraction(t1,2*den)))
    assert len(distinct_tau)>1
    return {"min_state":min(ws),"grid_pairs":169,"distinct_tau_on_grid":len(distinct_tau)}


def counts(blocks):
    # Determine rank minima directly from bit occupancies without using the field data.
    up = down = single_up = single_down = 0
    live = Counter()
    rows = []
    for words, _, occ in blocks:
        b = len(words)
        p, q = map(lambda x: int(x.sum()), occ)
        u, v = abs(b-p-q), abs(p-q)
        rows.append([min(words), b, p, q, u, v])
        up += u
        down += v
        if b == 1:
            single_up += u
            single_down += v
        else:
            live[b] += b-u-v
    assert (single_up,single_down,up,down,live) == (6,8,14,8,{12:24,16:24})
    forced = up**2 + down**2
    minima = [forced + sum(live.values()), forced + 2*live[16]+live[12],
              forced + 2*sum(live.values())]
    assert minima == [308,332,356]
    return dict(columns=["min_word","b","p","q","u","v"], rows=rows,
                frozen_endpoints=[single_up,single_down], forced_endpoints=[up,down],
                component_structural_reflection=minima)


def energy_labels(h):
    """Factor in characteristic zero before any reduction to a finite field."""
    polynomial = h.charpoly(Z).as_expr()
    roots = sp.roots(polynomial, Z)
    assert sum(roots.values()) == h.rows
    labels = {}
    for value, multiplicity in roots.items():
        twice = sp.expand(2 * value)
        b, c = twice.coeff(SQ2), twice.coeff(SQ17)
        a = sp.expand(twice - b * SQ2 - c * SQ17)
        assert all(v.is_Integer for v in (a, b, c))
        labels[tuple(map(int, (a, b, c)))] = int(multiplicity)
    return str(sp.factor(polynomial)), sorted(labels.items())


def multiply(left, right):
    a, b = left
    c, d = right
    return a @ c + 2 * (b @ d), a @ d + b @ c


def gram_proof(h, group):
    """Exact coefficient test by injective Kronecker substitution and integer packing."""
    rows = [j for j, s in enumerate(group) if s & 16]
    cols = [j for j, s in enumerate(group) if s & 1]
    assert len(rows) == len(cols) == 6
    projections = {}
    complete = sp.zeros(h.rows)
    for energy, power in [(0, 0), (2, 1), (-2, -1), (2*SQ2, 13), (-2*SQ2, -13)]:
        kernel = sp.Matrix.hstack(*(h - energy * sp.eye(h.rows)).nullspace())
        p = kernel * (kernel.T * kernel).inv() * kernel.T
        p = p.applyfunc(sp.radsimp)
        complete += p
        compressed = (32 * p.extract(rows, cols)).applyfunc(sp.expand)
        b = compressed.applyfunc(lambda v: v.coeff(SQ2))
        a = (compressed - b * SQ2).applyfunc(sp.expand)
        assert all(t.is_Integer for t in list(a) + list(b))
        projections[power] = tuple(np.array([int(v) for v in m], dtype=object).reshape(6, 6)
                                   for m in (a, b))
    assert (complete - sp.eye(h.rows)).applyfunc(sp.simplify).is_zero_matrix
    # The weighted l1 norm of a+b sqrt(2) is bounded by |a|+2|b|.
    m = int(sum(abs(a) + 2 * abs(b) for a, b in projections.values()).max())
    g, scale = 6*m*m, 32**2
    bound = 36*g*(g+scale)*(8*g+2*scale)
    radix = 1 << (2*bound + 1).bit_length()
    def packed(sign):
        return tuple(sum(mat[i] * radix**(13 + sign*k) for k, mat in projections.items())
                     for i in range(2))
    forward = packed(1)
    reverse = tuple(x.T for x in packed(-1))
    ga, gb = multiply(forward, reverse)
    identity = np.eye(6, dtype=object)
    den = scale * radix**26
    ta, tb = int(np.trace(ga)) - 2*den, int(np.trace(gb))
    first_two = multiply((ga, gb), (ga - den*identity, gb))
    residual = multiply(first_two, (2*ga - ta*identity, 2*gb - tb*identity))
    assert all(not np.any(x) for x in residual)
    coeff = {}
    for degree in range(53):
        aa, bb = ((t + radix//2) % radix - radix//2 for t in (ta, tb))
        if aa or bb:
            j, i = divmod(degree-26+6, 13)
            assert abs(i-6) + abs(j) <= 2
            coeff[str((i-6, j))] = [aa, bb]
        ta, tb = (ta-aa)//radix, (tb-bb)//radix
    assert ta == tb == 0 and len(coeff) > 1
    return dict(min_word=group[0], matrix_bound=m, coefficient_bound=bound,
                radix=radix, residual_zero=True, tau_scaled_2048=coeff)


def reflect(w):
    return sum(((w >> k) & 1) << ((-k) % 8) for k in range(8))


def build_blocks():
    _, graph, _, colors, groups = generate(8)
    blocks, proofs, report = [], [], []
    plus, minus, frozen = 0, 0, 0
    for group in groups:
        h = sp.Matrix([[int(t in graph[s]) for t in group] for s in group])
        for j, s in enumerate(group):
            h[j, j] = sp.Rational(sum(colors[s]), 4)
        assert h.is_symmetric() and all(v.is_Integer for v in h)
        characteristic, energies = energy_labels(h)
        blocks.append((group, h, [e for e, count in energies]))
        row = dict(min_word=group[0], members=group, charpoly=characteristic, energies=energies,
                   flip_min=min(w ^ 255 for w in group), reflection_min=min(map(reflect, group)))
        if len(group) == 1:
            plus += int(bool(group[0] & 1) == bool(group[0] & 16))
            minus += int(bool(group[0] & 1) != bool(group[0] & 16))
            frozen += 1
        elif len(group) == 12:
            proofs.append(gram_proof(h, group))
            plus += 4
            minus += 4
        else:
            assert len(group) == 16 and set(map(reflect, group)) == set(group)
            row["pieces"] = []
            for parity in (1, -1):
                reps = [w for w in group if w < reflect(w) or (w == reflect(w) and parity == 1)]
                n = len(reps)
                p, q = [sum(bool(w & site) for w in reps) for site in (1, 16)]
                u, v = abs(n-p-q), abs(p-q)
                plus += u
                minus += v
                row["pieces"].append([parity, n, p, q, u, v, n-u-v])
        report.append(row)
    large = [r for r in report if len(r["members"]) == 16]
    exceptional = [r for r in report if len(r["members"]) == 12]
    assert len(large) == len(exceptional) == 2 and frozen == 14
    assert large[0]["flip_min"] == large[1]["min_word"]
    assert exceptional[0]["reflection_min"] == exceptional[1]["min_word"]
    paired = sum(piece[-1] for piece in large[0]["pieces"])
    assert (plus, minus, paired) == (22, 16, 12)
    numerator = plus**2 + minus**2 + 4*paired + 2*4**2
    return blocks, dict(components=report, gram=proofs, plus=plus, minus=minus,
                        paired_interior=paired, lower_numerator=numerator)


def eval_matrix(coefs, h, prime):
    eye = np.eye(len(h), dtype=np.int64)
    result = np.zeros_like(h)
    for c in coefs:
        result = (result @ h + (int(c) % prime) * eye) % prime
    return result


def reduced_charpoly(w, prime):
    """Interpolate det(zI-W) from exact scalar determinants, no spectral solver."""
    n = len(w)
    values = [int((x*sp.eye(n) - sp.Matrix(w)).det(method="domain-ge")) % prime
              for x in range(n+1)]
    coeff = sp.Matrix([[pow(x, j, prime) for j in range(n+1)]
                       for x in range(n+1)]).inv_mod(prime) * sp.Matrix(values)
    return sp.Poly.from_list([int(c) % prime for c in reversed(list(coeff))], Z, modulus=prime)


def specialization(blocks, prime, roots, character):
    assert 70 < prime < 5000 and sp.isprime(prime)
    assert [(s*s) % prime for s in roots] == [2, 17] and all(v % prime for v in character)
    p2, p17 = roots
    combined = sp.Poly(1, Z, modulus=prime)
    checks = []
    matrices = []
    for group, symbolic, energies in blocks:
        h = np.array(symbolic.tolist(), dtype=np.int64) % prime
        xs = [(a + b*p2 + c*p17) * pow(2, -1, prime) % prime for a,b,c in energies]
        assert len(xs) == len(set(xs))
        ys = [pow(character[0],a,prime)*pow(character[1],b,prime)*pow(character[2],c,prime) % prime
              for a,b,c in energies]
        inverse = sp.Matrix([[pow(x, i, prime) for i in range(len(xs))]
                             for x in xs]).inv_mod(prime)
        coeff = inverse * sp.Matrix(ys)
        u = eval_matrix(reversed(list(coeff)), h, prime)
        assert np.array_equal(u, u.T)
        ui = np.array(sp.Matrix(u).inv_mod(prime).tolist(), dtype=np.int64)
        assert np.array_equal((u @ ui) % prime, np.eye(len(group), dtype=np.int64))
        a = np.array([1-2*(w & 1) for w in group], dtype=np.int64)
        b = np.array([1-2*((w >> 4) & 1) for w in group], dtype=np.int64)
        w = (((u*a) @ ui) * b) % prime
        matrices.append(w)
        cpoly = reduced_charpoly(w, prime)
        assert cpoly.LC() == 1
        combined *= cpoly
        checks.append(dict(min_word=group[0], reduced_energies=xs,
                           charpoly=[int(v) % prime for v in cpoly.all_coeffs()]))
    assert combined.degree() == 70
    # Repeated differentiation and gcd lower every positive multiplicity by one.
    layers, current = [], combined
    while current.degree():
        nxt = current.gcd(current.diff())
        layers.append(current.degree()-nxt.degree())
        current = nxt
    hist = {i+1: a-b for i,(a,b) in enumerate(zip(layers, layers[1:]+[0])) if a>b}
    radical = combined.exquo(combined.gcd(combined.diff()))
    semisimple = all(not np.any(eval_matrix(radical.all_coeffs(), w, prime)) for w in matrices)
    total = sum(n*k*k for k,n in hist.items())
    return dict(prime=prime, roots=roots, character=character, blocks=checks,
                charpoly=[int(v)%prime for v in combined.all_coeffs()], gcd_layers=layers,
                histogram=hist, radical_annihilates=semisimple, numerator=total)


def newton(w, p):
    eye = np.eye(len(w), dtype=np.int64)
    current, coeffs, powers = eye, [1], [0]
    for k in range(1, len(w)+1):
        current = (current @ w) % p
        powers.append(int(np.trace(current)) % p)
        ck = -sum(coeffs[k-j]*powers[j] for j in range(1, k+1))
        coeffs.append(ck*pow(k, -1, p) % p)
    return coeffs
    

def projector_check(grid_blocks, lower, field):
    """Use the independent site graph and spectral projectors for a second route."""
    p = field["prime"]
    r2, r17 = field["roots"]
    z = field["character"]
    sector = [1]
    denominators = []
    for (words, fourth, occ), labels, expected in zip(
            grid_blocks, lower["components"], field["blocks"], strict=True):
        assert labels["members"] == words
        assert not np.any(fourth % 4)
        h = fourth.astype(np.int64) // 4
        n = len(words)
        eye = np.eye(n, dtype=np.int64)
        energies = labels["energies"]
        target = sp.prod((Z - (a+b*SQ2+c*SQ17)*sp.Rational(1,2))**m
                         for (a,b,c),m in energies)
        assert sp.expand(sp.Matrix(h.tolist()).charpoly(Z).as_expr()-target) == 0
        reduced = [(a+b*r2+c*r17)*pow(2,-1,p) % p for (a,b,c),m in energies]
        assert len(set(reduced)) == len(reduced)
        assert reduced == expected["reduced_energies"]
        u, ui, complete = (np.zeros_like(h) for _ in range(3))
        denoms = []
        for ((a,b,c),_), e in zip(energies,reduced):
            q, den = eye, 1
            for f in reduced:
                if e != f:
                    q = (q @ (h-f*eye)) % p
                    den = den*(e-f) % p
            assert den
            denoms.append(den)
            q = q*pow(den,-1,p) % p
            assert np.array_equal((q @ q) % p,q) and not np.any((h @ q-e*q) % p)
            complete += q
            v = math.prod(pow(t,j,p) for t,j in zip(z,(a,b,c))) % p
            u = (u + q*v) % p
            ui = (ui + q*pow(v,-1,p)) % p
        assert np.array_equal(complete % p,eye)
        assert np.array_equal((u @ ui) % p,eye) and np.array_equal((ui @ u) % p,eye)
        w = (((u*(1-2*occ[0])) @ ui)*(1-2*occ[1])) % p
        coeffs = newton(w,p)
        assert coeffs == expected["charpoly"]
        sector = [int(c) % p for c in np.convolve(sector,coeffs)]
        denominators.append(denoms)
    assert len(sector) == 71 and sector == field["charpoly"]
    polynomial = sp.Poly.from_list(sector,Z,modulus=p)
    hist = {int(m): int(factor.degree()) for factor,m in polynomial.sqf_list()[1]}
    assert hist == field["histogram"] == {2:12,4:2,16:1,22:1}
    assert sum(count*m*m for m,count in hist.items()) == 820
    return denominators


def verify():
    grid_blocks = list(components())
    ranks = counts(grid_blocks)
    grids = [verify_gram(*b) for b in grid_blocks if len(b[0]) == 12]
    assert [g["min_state"] for g in grids] == [43,86]
    assert all(g["grid_pairs"] == g["distinct_tau_on_grid"] == 169 for g in grids)
    symbolic, lower = build_blocks()
    assert lower["lower_numerator"] == 820 and len(lower["gram"]) == 2
    assert all(row["residual_zero"] and row["tau_scaled_2048"]["(1, 0)"] == [-128,0]
               for row in lower["gram"])
    # This degree-four element certifies the independence of the three frequencies.
    minimal = sp.Poly(Z**4-38*Z**2+225, Z, domain=sp.QQ)
    assert minimal.is_irreducible and sp.expand(minimal.eval(SQ2+SQ17)) == 0
    inputs = [(1033,(404,91),(3,5,11)), (2857,(200,659),(5,7,13)), (1327,(255,584),(2,7,19))]
    fields = []
    for args in inputs:
        witness = specialization(symbolic,*args)
        witness["projector_denominators"] = projector_check(grid_blocks,lower,witness)
        assert witness["numerator"] == lower["lower_numerator"]
        assert witness["radical_annihilates"] and len(witness["blocks"]) == 18
        fields.append(witness)
    return dict(ranks=ranks,interpolation=grids,lower=lower,fields=fields,
                block_polynomials_cross_checked=sum(len(f["blocks"]) for f in fields),
                commutator_rank_lower_bound=70**2-lower["lower_numerator"])
