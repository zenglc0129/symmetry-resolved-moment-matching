"""Blockwise XNOR sampling and exact trace recurrences for the three Haar laws."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
import csv
import json

import numpy as np

SIZES = {6:512,8:192,10:72,12:24}
MODES = ["component","partners","algebra","fixed_H"]
TIMES = [1.37,30.,34.,38.,40.,45.,50.]
WIDTHS = [1e-9,1e-7,1e-5]

@lru_cache(None)
def jacobi(k,a,b):
    """Exact T_j multiplication in monic Jacobi basis, through order four."""
    def shift(v):
        y = defaultdict(Q)
        for i,z in v.items():
            h = 2*i+a+b
            y[i+1] += z
            if h:
                y[i] += z*Q(a*a-b*b,h*(h+2))
            if i:
                y[i-1] += z*Q(4*i*(i+a)*(i+b)*(i+a+b),h*h*(h*h-1))
        return y
    cols = []
    for i in range(k+4):
        col = [{i:Q(1)}]
        col.append(shift(col[0]))
        for j in range(2,5):
            poly = shift(col[-1])
            col.append({r:2*poly.get(r,0)-col[-2].get(r,0)
                        for r in set(poly)|set(col[-2])})
        cols.append(col[1:])
    mu = [sum((cols[i][j].get(i,0) for i in range(k)),Q()) for j in range(4)]
    cov = [[sum((cols[i][j].get(r,0)*cols[r][l].get(i,0)
                 for i in range(max(k-4,0),k) for r in range(k,k+4)),Q())
            for l in range(4)] for j in range(4)]
    assert all(cov[i][j] == cov[j][i] for i in range(4) for j in range(4))
    return mu,cov


def moment_law(row,mode):
    d = row["d"]
    mean = [Q(row["u"]+(-1)**j*row["v"]) for j in range(1,5)]
    cov = [[Q() for _ in range(4)] for _ in range(4)]
    dR = row["u"]**2 + row["v"]**2
    mean1 = Q()
    var1 = Q()
    packets = []
    for block in row["blocks"]:
        if block["frozen"]:
            mean1 += block["u"]-block["v"]
            continue
        n,p,q,k = (block[key] for key in ("b","p","q","k"))
        if mode != "component" and block["owner"] != block["id"]:
            continue
        weight = 2 if block["kind"] == "paired" and mode != "component" else 1
        is_folded = mode == "algebra" and block["kind"] == "self"
        mean1 += Q(weight*(n-2*p)*(n-2*q),n)
        if is_folded:
            assert p == q == n//2 and n == 2*k
            mu = [Q()]*4
            joint = [[Q(min(j+1,k),2) if j == l else Q() for l in range(4)] for j in range(4)]
            var1 += 2
        else:
            mu,joint = jacobi(k,block["v"],block["u"])
            var1 += Q(weight**2*16*p*(n-p)*q*(n-q),n*n*(n*n-1))
        packets.append(dict(id=block["id"],law="folded" if is_folded else "jacobi",
                            k=k,weight=weight,plus=block["u"],minus=block["v"]))
        dR += 2*weight**2*k
        for j in range(4):
            mean[j] += 2*weight*mu[j]
            for l in range(4):
                cov[j][l] += 4*weight**2*joint[j][l]
    assert mean[0] == mean1 and cov[0][0] == var1
    assert sum(2*x["k"]*x["weight"] for x in packets)+row["u"]+row["v"] == d
    return dict(dR_min=dR,R_min=str(Q(dR,d)),mean=[str(z/d) for z in mean],
                covariance=[[str(z/d**2) for z in r] for r in cov],packets=packets)


def read_table(record,table):
    L,d = record["L"],record["d"]
    members = {v["component"]:v["words"] for v in record["configuration_components"]}
    blocks = []
    for r in table:
        if int(r["L"]) != L:
            continue
        i = int(r["component"])
        words = members[i]
        b = len(words)
        p = sum(w&1 for w in words)
        q = sum((w>>(L//2))&1 for w in words)
        u,v = abs(b-p-q),abs(p-q)
        k = (b-u-v)//2
        for key,value in zip(["b","p_A","q_B","u_plus","v_minus","k_component"],[b,p,q,u,v,k]):
            assert value == int(r[key])
        assert Q(r["component_mass"]) == Q(b,d) and 2*k+u+v == b
        assert sorted(w^((1<<L)-1) for w in words) == members[int(r["flip_component"])]
        blocks.append(dict(id=i,owner=int(r["class_owner"]),flip=int(r["flip_component"]),
                      b=b,p=p,q=q,u=u,v=v,k=k,kind=r["kind"],frozen=b==1))
    assert len(blocks) == record["K"] and sum(x["b"] for x in blocks) == d
    assert sum(x["u"] for x in blocks) == record["u"] and sum(x["v"] for x in blocks) == record["v"]
    return dict(L=L,d=d,u=record["u"],v=record["v"],blocks=blocks),members


def eigensystem(L,words):
    index = {w:i for i,w in enumerate(words)}
    h = np.zeros((len(words),len(words)),dtype=np.float64)
    for i,w in enumerate(words):
        z = [1-2*((w>>b)&1) for b in range(L)]
        for j in range(L):
            k = (j+1)%L
            h[i,i] += z[j]*z[(j+2)%L]/4
            if z[j] != z[k] and z[j-1] == z[(j+2)%L]:
                v = w^(1<<j)^(1<<k)
                h[index[v],i] += 1
    assert np.array_equal(h,h.T)
    return np.linalg.eigh(h)


def prepare(row,members):
    L = row["L"]
    mask = (1<<L)-1
    layout, groups = [], []
    offset = 0
    for x in row["blocks"]:
        if x["owner"] != x["id"]:
            continue
        key = x["id"]
        kind = x["kind"]
        if kind == "paired":
            parts = [members[key],[w^mask for w in members[key]]]
        elif kind == "self":
            reps = [w for w in members[key] if w < (w^mask)]
            parts = [reps+[w^mask for w in reps]]
        else:
            # Frozen physical components are one dimensional. Pair adjacent
            # representatives with their complements even inside the quartet.
            points = [v["id"] for v in row["blocks"] if v["owner"] == key]
            parts = [[u] for w in points if w < (w^mask) for u in (w,w^mask)]
        group, traces = [], []
        for words in parts:
            a = np.array([1-2*(w&1) for w in words],dtype=np.float64)
            b = np.array([1-2*((w>>(L//2))&1) for w in words],dtype=np.float64)
            energy,vectors = eigensystem(L,words)
            group.append((a,b,energy,vectors))
            layout.append(dict(component=min(words),kind=kind,offset=offset,words=words))
            offset += len(words)
        aa = np.concatenate([v[0] for v in group])
        bb = np.concatenate([v[1] for v in group])
        if kind == "self":
            n = len(aa)//2
            perm = np.roll(np.arange(2*n),n)
            assert np.array_equal(aa[:n],-aa[n:]) and np.array_equal(bb[:n],-bb[n:])
            determinant = int(np.prod(aa[:n]*bb[:n]))
            for j in range(L):
                # Every labeled control contributes zero parity-trace difference.
                traces.append([sum((w^(1<<j)^(1<<((j+1)%L))) == (w^mask)
                                    for w in parts[0]),sum(w == (w^mask) for w in parts[0])])
            assert not np.any(traces)
            layout[-1].update(control_det_C=determinant,parity_trace_differences=traces)
            if L == 6:
                assert determinant == -1
        elif kind == "paired":
            perm = np.roll(np.arange(len(aa)),len(aa)//2)
        else:
            perm = np.arange(len(aa))^1
        assert np.max(np.abs(aa+aa[perm])) == np.max(np.abs(bb+bb[perm])) == 0
        groups.append((kind,group))
    assert offset == row["d"]
    return layout,groups

def haar(n,g):
    a = g.standard_normal((n,n))+1j*g.standard_normal((n,n))
    q,r = np.linalg.qr(a)
    diag = np.diag(r)
    return q*(diag/np.abs(diag))


def power_traces(w):
    w2 = w@w
    return np.array([np.trace(w),np.trace(w2),np.einsum("ij,ji->",w2,w),
                     np.einsum("ij,ji->",w2,w2)])


def cap(matrix):
    return float(np.max(np.abs(matrix)))


def binning(angles,width):
    y = np.mod(angles,2*np.pi)
    plus = np.minimum(y,2*np.pi-y) <= width/2
    minus = np.abs(y-np.pi) <= width/2
    middle = np.sort(y[~(plus|minus)])
    counts = []
    start = None
    for t in middle:
        if start is None or t-start > width or (t>np.pi and start<np.pi):
            counts.append(1)
            start = t
        else:
            counts[-1] += 1
    u,v = int(plus.sum()),int(minus.sum())
    assert u+v+sum(counts)==len(angles)
    return u,v,u*u+v*v+sum(x*x for x in counts),dict(Counter(counts))


def sample(groups,mode,seed,t,L,d):
    g = np.random.Generator(np.random.PCG64(seed)) if seed is not None else None
    phases, Tr, folded_checks = [], np.zeros(4,dtype=np.complex128), []
    uerr = werr = flip = algebra = radial = fold = det_error = 0.
    for kind,group in groups:
        if kind in ("frozen4","frozen2"):
            count = len(group)
            if mode == "fixed_H":
                scalars = np.exp(-1j*t*np.array([w[2][0] for w in group]))
            else:
                repeat = 1 if mode == "component" else 2 if mode == "partners" else count
                scalars = np.repeat(np.exp(2j*np.pi*g.random(count//repeat)),repeat)
            f = cap(scalars-scalars[np.arange(count)^1])
            flip = max(flip,f)
            algebra = max(algebra,cap(scalars-scalars[0]))
            uerr = max(uerr,cap(np.abs(scalars)**2-1))
            for a,b,_,_ in group:
                z = a[0]*b[0]
                phases.append(np.array([0. if z>0 else np.pi]))
                Tr += np.array([z,1.,z,1.])
            continue
        n = len(group[0][0])
        if mode == "fixed_H":
            Us = [(v*np.exp(-1j*t*e))@v.T for _,_,e,v in group]
        elif kind == "paired" and mode in ("partners","algebra"):
            Q0 = haar(n,g)
            Us = [Q0,Q0]
        elif kind == "self" and mode == "algebra":
            Qp,Qm = haar(n//2,g),haar(n//2,g)
            Us = [np.block([[Qp+Qm,Qp-Qm],[Qp-Qm,Qp+Qm]])/2]
        else:
            Us = [haar(n,g) for _ in group]
        if kind == "self":
            perm = np.roll(np.arange(n),n//2)
            f = cap(Us[0]-Us[0][np.ix_(perm,perm)])
        else:
            f = cap(Us[0]-Us[1])
        flip,algebra = max(flip,f),max(algebra,f)
        for U,(a,b,_,_) in zip(Us,group):
            eye = np.eye(n)
            W = ((U*a)@U.conj().T)*b
            uerr = max(uerr,cap(U@U.conj().T-eye))
            werr = max(werr,cap(W@W.conj().T-eye))
            lambdas = np.linalg.eigvals(W)
            radial = max(radial,cap(np.abs(lambdas)-1))
            phases.append(np.sort(np.angle(lambdas)))
            block_tr = power_traces(W)
            Tr += block_tr
            if kind == "self" and mode in ("algebra","fixed_H"):
                h = n//2
                qp,qm = U[:h,:h]+U[:h,h:],U[:h,:h]-U[:h,h:]
                C = ((qp*a[:h])@qm.conj().T)*b[:h]
                projected = 2*power_traces(C).real
                fold = max(fold,cap(block_tr-projected)/n)
                if mode == "fixed_H":
                    det_error = max(det_error,float(abs(np.linalg.det(C)-np.prod(a[:h]*b[:h]))))
                if L == 6:
                    folded_checks.append(projected/n)
    phi = np.concatenate(phases)
    assert len(phi) == d
    m = Tr/d
    phase_m = np.array([np.mean(np.exp(1j*j*phi)) for j in range(1,5)])
    metrics = dict(u_unitarity=uerr,w_unitarity=werr,flip_commutator=flip,
                   algebra_commutator=algebra,probe_flip_anticommutator=0.,
                   eigenvalue_radius=radial,trace_phase=cap(m-phase_m),trace_imag=cap(m.imag),
                   folded_block_error=fold,control_self_det_error=det_error)
    assert max(v for k,v in metrics.items() if k not in ("flip_commutator","algebra_commutator")) < 2e-10
    if mode in ("algebra","fixed_H"):
        assert max(flip,algebra)<2e-10
    if L == 6 and mode == "fixed_H":
        assert m[1].real >= .1-1e-12 and min(c[1] for c in folded_checks)>=-.5-1e-12
    bins = [binning(phi,w) for w in WIDTHS]
    return phi,m.real,metrics,bins,folded_checks


def sample_key(L, mode, index):
    """A fixed-time observation has no random stream."""
    if mode == "fixed_H":
        return None, TIMES[index]
    return 4020000000+L*100000+MODES.index(mode)*10000+index, None


def simulate(systems, output):
    """Recompute the archived streams into a fresh destination."""
    rows, angles, layouts = [], {}, {}
    for L, (row, words) in systems.items():
        d = row["d"]
        layout, groups = prepare(row, words)
        layouts[L] = layout
        for mode in MODES:
            allphi = []
            size = len(TIMES) if mode == "fixed_H" else SIZES[L]
            for j in range(size):
                seed, t = sample_key(L, mode, j)
                phi, m, defects, bins, twoblocks = sample(groups, mode, seed, t, L, d)
                rec = dict(L=L, mode=mode, sample=j, seed=seed, t=t,
                           **{f"m{k+1}":float(v) for k,v in enumerate(m)}, **defects)
                for k in range(2):
                    for r in range(4):
                        rec[f"six_self{k+1}_m{r+1}"] = float(twoblocks[k][r]) if twoblocks else None
                for width, (u,v,dR,hist) in zip(WIDTHS, bins):
                    assert u >= row["u"] and v >= row["v"]
                    rec.update({f"up_{width}":u, f"vm_{width}":v, f"dR_{width}":dR,
                                f"hist_{width}":json.dumps(hist, sort_keys=True, separators=(",",":"))})
                rows.append(rec)
                allphi.append(phi)
            angles[f"L{L}_{mode}"] = np.array(allphi)
            print(f"L={L}, {mode}, {size} spectra", flush=True)
    with (output/"d2_draws.tsv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output/"d2_phases.npz").open("xb") as f:
        np.savez_compressed(f, **angles)
    return layouts
