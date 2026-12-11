"""Three folded roots at the hard wall, z=(1,4,9). Sorted-sector integral, using no small differences of raw traces."""
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import sys,json,hashlib,math
from functools import lru_cache
Z=math.pi**3/32
@lru_cache(None)
def gl(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (1+x)/2,w/2
def law(k,gamma,C,N,n,nr):
    delta=2.**-k;g=C*2.**(-k*gamma);w=delta/g**2;w1=w*g;lam=g**3/delta
    assert 14.1*g<.5 and w<.25
    # U and B=V-U are in a rectangle. Use L=(q-p^2/2)/w=A(U)+B as the outer variable.
    z,wz=gl(n);x,y=np.meshgrid(z,z,indexing='ij');W=wz[:,None]*wz[None,:]
    A=lambda u:(1-14*g)*u-.5*delta*u*u
    lo,hi=A(-1.5),A(1.5);b=.375
    assert lo<-b and hi>b
    total=0.
    for sign in (-1,1):
        span=hi if sign>0 else -lo
        for last in (False,True):
            L=sign*(span-b+2*b*x if last else (span-b)*x**4)
            dL=2*b if last else 4*(span-b)*x**3
            c=np.maximum(lo,L-b);d=np.minimum(hi,L+b)
            S=c+(d-c)*y
            U=2*S/((1-14*g)+np.sqrt((1-14*g)**2-2*delta*S))
            B=L-S;V=U+B
            p=14+w1*U;q=98+w*V;D=w*L
            rad=np.sqrt(p*p+6*D)
            a=-2*D/(p+rad);top=(p+rad)/3;h=(2*p-rad)/6
            def value(r):
                return abs(a)*(np.sinh(r)**2 if sign==1 else np.cosh(r)**2)
            maxr=(np.arcsinh if sign==1 else np.arccosh)(np.sqrt(h/abs(a)))
            minr=np.zeros_like(maxr)
            if N==3:
                # p3 increases up to the first collision y1=y2 at h.
                def row(r):
                    s=value(r)
                    p3=(3*p*q-p**3+3*s*(p*p-2*p*s+2*s*s-q))/2
                    return -10*U-16*B+32*lam/3*(p3-794)
                def cut(level):
                    v0=minr;v1=maxr
                    for _ in range(48):
                        mid=.5*(v0+v1);low=row(mid)<level
                        v0=np.where(low,mid,v0);v1=np.where(low,v1,mid)
                    return np.where(row(minr)>=level,minr,np.where(row(maxr)<=level,maxr,.5*(v0+v1)))
                minr,maxr=cut(-1),cut(1)
            assert np.all(maxr>=minr)
            f=0.
            for u,du in zip(*gl(nr)):
                r=minr+u*(maxr-minr);s=value(r)
                diff=np.sqrt(.75*abs(a)*(np.cosh(r)**2 if sign==1 else np.sinh(r)**2)*(top-s))
                t=(p-s)*.5-diff;v=(p-s)*.5+diff
                num=(s-t)**2*v*(1-g*v)+(s-v)**2*t*(1-g*t)+(2*diff)**2*s*(1-g*s)
                den=np.sqrt(.75*(top-s)*(1-g*s)*t*(1-g*t)*v*(1-g*v))
                f+=du*num/den
            total+=np.sum(W*dL*(d-c)/(1-14*g-delta*U)*(maxr-minr)*f)/Z
    assert total>0 and math.isfinite(total)
    return dict(n=n,nr=nr,ratio=float(total),logP=4.5*math.log(g)+math.log(w1)+math.log(w)+math.log(total),
                log_inverse=math.log(1/w),g=g,w1=w1,w2=w,lam=lam)
def cases():
    for k in [24,36,48,72,96,144,192,288,384]:
        yield k,.4,1.,2
    for k in [48,96,192,288]:
        yield k,.4,1.,3
    for lam in [1/192,11/576,1/40]:
        for k in [48,96,192,288]:
            yield k,1/3,lam**(1/3),3
def main(dest):
    f=Path(dest);assert not f.exists()
    now=lambda:datetime.now(timezone.utc).isoformat()
    d=dict(template=[1,4,9],start=now(),sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),Z=Z,
           N2_slope=72*7**1.5/math.pi**3,rule='signed D, inverse hyperbolic coordinate, Gauss-Legendre',rows=[])
    for k,gamma,C,N in cases():
        trials=[law(k,gamma,C,N,n,nr) for n,nr in ([(8,24),(14,48),(22,84)] if N==2 else [(12,32),(24,56),(44,88)])]
        gap=abs(trials[-2]['ratio']/trials[-1]['ratio']-1)
        d['rows'].append(dict(k=k,gamma=gamma,C=C,N=N,trials=trials,relative_change=gap))
        print(k,N,'lambda %.5g'%trials[-1]['lam'],'ratio %.9g'%trials[-1]['ratio'],'diff %.3g'%gap,flush=True)
    print('Predicted',d['N2_slope'])
    d['stop']=now()
    f.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':main(sys.argv[1])
