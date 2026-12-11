"""Exact fixed-charge word counts and the frozen-state correction."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb

import sympy as sp

from chain import generate


FULL_LENGTHS = (4,6,8,10,12,14,16,18,20,32,64,96)


def integer(x):
    assert x.denominator == 1
    return x.numerator


def core_histograms(limit):
    # Count positive and negative spin runs, each at least two sites.
    # The tuple records odd + runs, odd - runs, staggered sum and next phase.
    state=Counter({(0,0,0,1):1})
    cores={}
    for r in range(1,limit//4+1):
        nextstate=Counter()
        for (a,b,j,c),multiplicity in state.items():
            for oddp,oddm in product((0,1),repeat=2):
                j1=j+c*oddp
                c1=c*(-1)**oddp
                j2=j1-c1*oddm
                c2=c1*(-1)**oddm
                nextstate[a+oddp,b+oddm,j2,c2]+=multiplicity
        state=nextstate
        assert sum(state.values())==4**r
        for l in range(2*r,limit//2+1):
            # l is half of the reduced chain length.
            ways={}
            for a in range(r+1):
                rem=l-2*r-a
                if rem>=0 and rem%2==0:
                    ways[a]=comb(r-1+rem//2,r-1)
            marks=Counter()
            for (a,b,j,c),mult in state.items():
                if a in ways and b in ways:
                    assert c==1
                    wt=mult*ways[a]*ways[b]*l
                    marks[j]+=wt
                    marks[-j]+=wt
            counts={j:integer(Q(n,r)) for j,n in marks.items()}
            assert sum(counts.values())==integer(Q(2*l,r)*comb(l-r-1,r-1)**2)
            cores[2*l,r]=counts
    return cores


def reinsert(L,cores):
    # The two alternating words have no boundary.
    frozen=Counter({0:2})
    hist=Counter({0:2})
    for (ell,r),core in cores.items():
        if ell>L:
            continue
        m=ell-2*r
        added=(L-ell)//2
        ratio=Q(L,ell)*comb(m+added-1,m-1)
        for j,ct in core.items():
            hist[j]+=integer(ratio*ct)
            if added==0:
                frozen[j]+=ct
    assert all(hist[j]==hist[-j] for j in hist)
    return hist,frozen


def seam(L):
    # A state is the physical spin before a site and the spin at that site.
    # The charge marks the central spin of an allowed triple.
    n=L//2
    pairs=list(product((-1,1),repeat=2))
    paths=Counter({(s,s,0):1 for s in pairs})
    for _ in range(n):
        follow=Counter()
        for (x,(h,i),q),c in paths.items():
            for j in (-1,1):
                if h!=i and j!=i:
                    continue
                follow[x,(i,j),q+int(i>0)]+=c
        paths=follow
    signs=Counter({(-1)**n:2})
    for (x,y,q),c in paths.items():
        signs[x[1]*y[1]]+=c*paths[y,x,n-q]
    return signs[1],signs[-1]


def variance(L):
    n=L//2
    d=comb(L,n)
    num=8*n*sum((n-k-2)*comb(2*k,k) for k in range(n-2))
    # Independent same-color motif covariance, evaluated with rational arithmetic.
    motif=Q()
    for h in range(n-2):
        left=L-2*h-3
        motif+=2*comb(left,n-h-3)*(1-2*h+Q(3,left))
    assert num==L*motif
    EB2=Q(num,d)
    return dict(L=L,d=d,B2_sum=num,motif_B2_sum=integer(L*motif),
                E_B2=str(EB2))


def full_counts(L,cores):
    result=variance(L)
    n=L//2
    d=result["d"]
    h,frozen=reinsert(L,cores)
    assert sum(h.values())==d
    pos,neg=seam(L)
    f=sum(frozen.values())
    assert pos+neg==f
    assert f==2+sum(Q(L,r)*comb(n-r-1,r-1)**2 for r in range(1,n//2+1))
    assert all(h[j]>=v for j,v in frozen.items())
    sf2=sum(j*j*v for j,v in frozen.items())
    sa2=sum(j*j*v for j,v in h.items())
    sf1=sum(abs(j)*v for j,v in frozen.items())
    sa1=sum(abs(j)*v for j,v in h.items())
    assert sa2==result["B2_sum"]
    mobile=integer(Q(sa1-sf1,L))
    u=pos+(mobile if n%2==0 else 0)
    v=neg+(mobile if n%2 else 0)
    M=Q(f,d)+Q(sa2-sf2,L*L*d)
    F=Q(f+mobile,d)
    S=Q(2*(u*u+v*v),d*d)
    assert F==Q(u+v,d)
    corr=Q(f,d)-Q(sf2,L*L*d)
    assert M==Q(sa2,L*L*d)+corr and 0<=corr<=Q(f,d)
    result.update(all_B=dict(sorted(h.items())),frozen_B=dict(sorted(frozen.items())),
                  sum_abs_B=sa1,frozen_sum_abs_B=sf1,frozen_sum_B2=sf2,
                  frozen=f,fp=pos,fm=neg,u=u,v=v,M_A=str(M),F=str(F),S_forced=str(S),
                  additive_frozen_M=str(corr))
    return result


def graph_check(stored,counts):
    # Each mark is a site and an ordered composition of mobile pairs.
    L=stored["L"]
    n=L//2
    hist,frozen=Counter(),Counter()
    total_marks,periodic_groups=0,0
    for item in stored["configuration_components"]:
        words=item["words"]
        m=len(words)
        Jsum=0
        site=[0]*L
        stable=set()
        marks=set()
        for x in words:
            z=[1-2*((x>>i)&1) for i in range(L)]
            s=[v*(-1)**i for i,v in enumerate(z)]
            site=[a+b for a,b in zip(site,z)]
            Jsum+=sum(s)
            cut=[j for j in range(L) if s[j-1]!=s[j]]
            gaps=[(cut[(i+1)%len(cut)]-j)%L for i,j in enumerate(cut)]
            B=sum(s[j] for j,g in zip(cut,gaps) if g%2==0)
            stable.add(B)
            hist[B]+=1
            if m==1:
                frozen[B]+=1
                assert not cut or max(gaps)<=2
                continue
            assert cut and max(gaps)>=3
            labels=tuple((j%2,s[j],g%2) for j,g in zip(cut,gaps))
            parts=tuple((g-1)//2 for g in gaps)
            if x==words[0]:
                base=labels
                h=sum(labels[j:]+labels[:j]==base for j in range(len(cut)))
                periodic_groups+=int(h>1)
                expected=n*comb(sum(parts)+len(parts)-1,len(parts)-1)
            found=0
            for i,j in enumerate(cut):
                if labels[i:]+labels[:i]==base:
                    key=(j,parts[i:]+parts[:i])
                    assert key not in marks
                    marks.add(key)
                    found+=1
            assert found==h
        assert len(stable)==1
        if m>1:
            assert Jsum==B*m and len(marks)==expected==h*m
            assert all(L*value==(-1)**i*B*m for i,value in enumerate(site))
            total_marks+=len(marks)
    assert hist==counts["all_B"] and frozen==counts["frozen_B"]
    return dict(components=stored["K"],marked_mobile_lifts=total_marks,
                nontrivial_decorated_stabilizers=periodic_groups)


def frozen_center(limit):
    # y=qz. Track Laurent polynomials in q via their signed exponents.
    c={0:{0:1}}
    for i in range(1,limit//2+1):
        p=defaultdict(int)
        for k,v in c[i-1].items():
            p[k+1]+=v
            p[k-1]+=v
        for back,mult in [(2,1),(3,2),(4,-1)]:
            for k,v in c.get(i-back,{}).items():
                p[k]+=mult*v
        c[i]=dict(p)
    return {2*n:8*n*c.get(n-3,{}).get(0,0) for n in range(2,1+limit//2)}


def determinants():
    # Check the two displayed transfer determinants directly, with x=exp(w).
    x,z,q = sp.symbols("x z q")
    def T(s):
        return sp.Matrix([[0,x**(-s),0,1],[0,1,1,0],[0,q,0,q*x**s],[q,0,0,q]])
    pairs = list(product((-1,1),repeat=2))
    def U(s):
        return sp.Matrix([[q**int(b==1)*x**(s*b) if b==c and (a==b or c==d) else 0
                           for c,d in pairs] for a,b in pairs])
    actual = [sp.expand((sp.eye(4)-z*f(1)*f(-1)).det()) for f in (T,U)]
    formulas = [(1-q*z)**2*(1-(1+q)**2*z)-q**3*z**3*(x-1/x)**2,
                1-(1+q**2)*z-q**2*z**2-q**3*z**3*(x**2+x**(-2))+q**4*z**4]
    for p,expected in zip(actual,formulas):
        assert sp.expand(p-expected) == 0
        assert sp.diff(p,x).subs(x,1) == 0
        assert sp.expand(-(sp.diff(p,x)+sp.diff(p,x,2)).subs(x,1)) == 8*q**3*z**3
    # For each rational expression, propagate r_n(q) in increasing order of z.
    # Keep the even lengths 4 through 96.
    def central(num,den):
        steps=sp.Poly(1-den,z,q).terms()
        assert all(i>0 for (i,j),c in steps)
        terms=sp.Poly(num,z,q).terms()
        acc=[]
        for n in range(49):
            row=Counter({j:int(c) for (i,j),c in terms if i==n})
            for (i,j),v in steps:
                if i<=n:
                    for h,c in acc[n-i].items():
                        row[h+j]+=int(v)*c
            acc.append(row)
        return [row[n] for n,row in enumerate(acc)]
    full,frozen=(p.subs(x,1) for p in actual)
    return dict(all_P=str(actual[0]),frozen_P=str(actual[1]),variable="x=exp(w)",
                second_numerator="8*q**3*z**3"),central(8*q**3*z**3,full),\
           central(8*q**3*z**3,frozen),central(-z*sp.diff(frozen,z),frozen)


def verify():
    det, full, frozen, counts = determinants()
    cores = core_histograms(96)
    center = frozen_center(96)
    rows, details = [], {}
    for n in range(2,49):
        L = 2*n
        d = comb(L,n)
        f = counts[n]+2
        bsum, fsum = n*full[n], n*frozen[n]
        assert f == 2+sum(Q(L,r)*comb(n-r-1,r-1)**2 for r in range(1,n//2+1))
        assert bsum == variance(L)["B2_sum"]
        core = sum(j*j*v for (ell,r),c in cores.items() if ell==L for j,v in c.items())
        assert fsum == center[L] == core
        delta = Q(f,d)-Q(fsum,L**2*d)
        M = Q(bsum,L**2*d)+delta
        assert 0 <= delta <= Q(f,d)
        rows.append(dict(L=L,d=d,frozen=f,T_n_2=bsum,J_n=fsum,delta_fr=str(delta),M_A=str(M)))
        if L not in FULL_LENGTHS:
            continue
        detail = full_counts(L,cores)
        assert detail["M_A"] == str(M) and detail["additive_frozen_M"] == str(delta)
        assert detail["frozen"] == f and detail["frozen_sum_B2"] == fsum
        if L <= 12:
            groups = generate(L)[-1]
            graph = dict(L=L,K=len(groups),configuration_components=[dict(words=g) for g in groups])
            detail["fresh_graph"] = graph_check(graph,detail)
            # Form endpoint ranks and the projected mean directly from components.
            up = down = 0
            projected = Q()
            for group in groups:
                b = len(group)
                p = sum(w & 1 for w in group)
                q = sum((w >> n) & 1 for w in group)
                up += abs(b-p-q)
                down += abs(p-q)
                projected += Q((b-2*p)**2,b*d)
            assert (up,down) == (detail["u"],detail["v"]) and projected == M
        details[L] = detail
    assert len(rows) == 47 and len(details) == 12
    y = sp.Symbol("y")
    series = y**3/(1-y)**2
    sums = [sp.cancel(s).subs(y,sp.Rational(1,4)) for s in (series,y*series.diff(y))]
    assert sums == [sp.Rational(1,36),sp.Rational(11,108)]
    return dict(transfer=det,geometric_sums=list(map(str,sums)),constant=str(4*sums[1]),
                exact_coefficients=rows,full_checks=details)
