"""Generate the six-site Lie algebra from the labelled exchange and diagonal controls.

The 35 witnesses comprise 32 right-nested brackets and three diagonal generators.
Exact rational elimination identifies pivots. Bareiss elimination evaluates the
corresponding integer minors before any row operations. Input consists of the
six-site exchange rule and the half-filling constraint.
"""
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

L = 6
mask = (1 << L) - 1
words = [w for w in range(mask+1) if w.bit_count() == 3]

def z(w, i):
    return 1 - 2*((w >> (i % L)) & 1)

def swap(w, i):
    if z(w, i) == z(w, i+1) or z(w, i-1) != z(w, i+2):
        return None
    return w ^ (1 << i) ^ (1 << ((i+1) % L))

def dsign(w, i):
    return z(w, i)*z(w, i+2)

remaining = set(words)
components = []
while remaining:
    start = min(remaining)
    remaining.remove(start)
    comp, queue = [start], [start]
    while queue:
        w = queue.pop()
        for i in range(L):
            t = swap(w, i)
            if t is not None:
                assert swap(t, i) == w and swap(w ^ mask, i) == (t ^ mask)
                if t in remaining:
                    remaining.remove(t)
                    comp.append(t)
                    queue.append(t)
    components.append(sorted(comp))

mobile = [c for c in components if len(c) > 1]
assert all(sorted(w ^ mask for w in c) == c for c in mobile)
reps = [[w for w in c if w < (w ^ mask)] for c in mobile]
frozen = [c[0] for c in components if len(c) == 1 and c[0] < (c[0] ^ mask)]
assert reps == [[11, 13, 19], [22, 25, 26]]
assert frozen == [7, 14, 21, 28]
assert all(z(w, 0)*z(w, 3) == -1 for w in frozen)
probe_signs = [[z(w, 0)*z(w, 3) for w in group] for group in reps]
assert probe_signs == [[1, 1, -1], [1, 1, -1]]

# Each word is i**phase times four real row-major 3x3 matrices and four
# scalar entries. Phase one is imaginary symmetric. Phase zero is real skew.
def generator(kind, i):
    blocks = []
    for group in reps:
        for parity in (1, -1):
            M = [0]*9
            for col, w in enumerate(group):
                if kind == "D":
                    M[4*col] = -dsign(w, i)
                else:
                    t = swap(w, i)
                    if t is not None:
                        row = group.index(min(t, t ^ mask))
                        M[3*row+col] = -(1 if t < (t ^ mask) else parity)
            blocks.extend(M)
    blocks.extend([-dsign(w, i) if kind == "D" else 0 for w in frozen])
    return 1, tuple(blocks)

def bracket(A, B):
    p, X = A
    q, Y = B
    sign = -1 if p+q == 2 else 1
    result = []
    for b in range(0, 36, 9):
        for i in range(3):
            for j in range(3):
                result.append(sign*sum(
                    X[b+3*i+k]*Y[b+3*k+j] - Y[b+3*i+k]*X[b+3*k+j]
                    for k in range(3)))
    return (p+q) % 2, tuple(result + [0]*4)

def coordinates(T):
    p, X = T
    adj_sign = 1 if p else -1
    assert len(X) == 40
    result = []
    for b in range(0, 36, 9):
        assert all(X[b+3*i+j] == adj_sign*X[b+3*j+i]
                   for i in range(3) for j in range(3))
        result.extend([X[b+4*i] if p else 0 for i in range(3)])
        for k in (1, 2, 5):
            result.extend((0, X[b+k]) if p else (X[b+k], 0))
    assert p or not any(X[-4:])
    return result + list(X[-4:])

def characters(T):
    x = coordinates(T)
    return [sum(x[b:b+3]) for b in range(0, 36, 9)] + x[-4:]

def pivot_insert(row, basis):
    row = list(map(Fraction, row))
    for j in sorted(basis):
        if row[j]:
            row = [a-row[j]*b for a,b in zip(row, basis[j])]
    for j, a in enumerate(row):
        if a:
            basis[j] = [x/a for x in row]
            return j
    return None

def det(A):
    # Fraction-free elimination with independently chosen pivot rows.
    A = [list(row) for row in A]
    n = len(A)
    assert n and all(len(row) == n for row in A)
    previous, sign = 1, 1
    for k in range(n-1):
        pivot = next((i for i in range(k, n) if A[i][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            sign = -sign
        a = A[k][k]
        for i in range(k+1, n):
            for j in range(k+1, n):
                numerator = a*A[i][j] - A[i][k]*A[k][j]
                assert numerator % previous == 0
                A[i][j] = numerator // previous
        previous = a
    return sign*A[-1][-1]

def minor(rows):
    pivots, chosen = {}, []
    for i, row in enumerate(rows):
        if pivot_insert(row, pivots) is not None:
            chosen.append(i)
    columns = sorted(pivots)
    matrix = [[rows[i][j] for j in columns] for i in chosen]
    value = det(matrix)
    assert value
    return dict(rank=len(chosen), rows=chosen, columns=columns, determinant=value)

generators = {kind+str(i):generator(kind, i) for kind in ("K", "D") for i in range(6)}
chars = {name:characters(T) for name,T in generators.items()}
for i in range(6):
    assert chars["K"+str(i)] == [0]*8
    c = chars["D"+str(i)]
    assert c[:4] == [1]*4 and c[6] == -1 and c[4]+c[5]+c[7] == 1
    assert c == chars["D"+str(i % 3)]
assert minor(list(chars.values()))["rank"] == 3
assert abs(det([[chars["D"+str(i)][j] for j in (4, 5, 7)] for i in range(3)])) == 4

# Exact edge signatures for an elementary proof independent of rank elimination.
edges = []
for i in range(6):
    _, K = generators["K"+str(i)]
    _, D = generators["D"+str(i)]
    support = [(b, r, c) for b in range(4) for r,c in combinations(range(3), 2)
               if K[9*b+3*r+c]]
    assert len(support) == 2
    b, r, c = support[0]
    assert b % 2 == 0 and support[1] == (b+1,r,c)
    pos = 9*b+3*r+c
    assert K[pos] == -1
    assert D[9*b+4*r] == -D[9*b+4*c]
    edges.append(dict(bond=i, owner=reps[b//2][0], edge=[r,c], minus_sign=K[pos+9]//K[pos],
                      D_difference=D[9*b+4*c]-D[9*b+4*r]))
for group in reps:
    local = [e for e in edges if e["owner"] == group[0]]
    assert sorted(e["edge"] for e in local) == [[0,1],[0,2],[1,2]]
    assert sum(e["minus_sign"] < 0 for e in local) % 2 == 1

# Words are right-nested. Work in the full joint coordinates throughout.
basis, witnesses, vectors = {}, [], []
def offer(word, T):
    assert not any(characters(T))
    row = coordinates(T)
    if pivot_insert(row, basis) is not None:
        witnesses.append(word)
        vectors.append(T)

for a,b in combinations(generators, 2):
    offer([a,b], bracket(generators[a], generators[b]))
for i, saved in enumerate(vectors):
    for name, G in generators.items():
        offer([name] + witnesses[i], bracket(G, saved))
    if len(basis) == 32:
        break
assert len(basis) == 32
bracket_rows = list(map(coordinates, vectors))
words35 = witnesses + [["D0"],["D1"],["D2"]]
rows35 = bracket_rows + [coordinates(generators[w[0]]) for w in words35[-3:]]
for word, row in zip(words35, rows35):
    current = generators[word[-1]]
    for name in word[-2::-1] if len(word) > 1 else ():
        current = bracket(generators[name], current)
    assert coordinates(current) == row

minors = dict(commutators=minor(bracket_rows), mobile=minor([r[:36] for r in rows35]),
              full=minor(rows35), sector_traces=minor(list(chars.values())))
assert [r["rank"] for r in minors.values()] == [32, 33, 35, 3]
out = dict(
    arithmetic="Exact integers and fractions. Signed determinants by Bareiss elimination.",
    L=6, sector="half filling, site zero is least significant bit", components=components,
    pair_representatives=reps, probe_signs=probe_signs, frozen_pair_representatives=frozen,
    block_order=["11+","11-","22+","22-","7","14","21","28"],
    coordinates="Zero based. Each mobile block uses Im diagonal, then Re,Im for entries 01,02,12. Four frozen Im scalars follow.",
    generators={k:coordinates(v) for k,v in generators.items()},
    generator_order=list(generators), generator_convention="-i times the named Hermitian matrix",
    sector_traces_divided_by_i=chars, edges=edges,
    words="From right to left, [a,b,c] means [a,[b,c]]. First 32 rows are brackets.",
    word_list=words35, integer_rows=rows35,
    minor_conventions="Zero-based indices, original rows and listed columns. Trace minor uses rows in generator_order.",
    minors=minors)
# Read the reference only after constructing every entry from the spin rules.
reference = json.loads(Path(__file__).with_name("lie_certificate.json").read_text(encoding="utf-8"))
assert out == reference, "The reconstructed certificate differs from the reference."
if __name__ == "__main__":
    for name, entry in minors.items():
        print(name, entry["rank"], entry["determinant"])
