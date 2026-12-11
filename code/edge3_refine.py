"""Split both outer coordinates at every entry and exit of the third row."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import hashlib,json,sys
from datetime import datetime,timezone
from edge3_global import gl,Z
def partition(k,gamma,C,n,nr):
    delta=2.**-k;g=C*2.**(-k*gamma);w=delta/g**2;lam=g**3/delta;w1=w*g
    b=.375;A=lambda u:(1-14*g)*u-.5*delta*u*u
    inv=lambda t:2*t/((1-14*g)+np.sqrt((1-14*g)**2-2*delta*t))
    def setup(L,U):
        p=14+w1*U;D=w*L;q=p*p/2+D;rad=np.sqrt(p*p+6*D)
        a=-2*D/(p+rad);h=(2*p-rad)/6
        return p,q,a,h,(p+rad)/3
    def ends(L,U,high):
        p,q,a,h,_=setup(L,U)
        s=h if high else np.maximum(0,a)
        return -10*U-16*(L-A(U))+32*lam/3*((3*p*q-p**3+3*s*(p*p-2*p*s+2*s*s-q))/2-794)
    # A+B=L. The edges U=+-1.5 and B=+-3/8 and the two extreme cubic
    # values subdivide this trapezoid. Calls with L=0 use the continuous edge values.
    knots=[0.]
    for u in [-1.5,1.5]:
        for v in [-b,b]:knots.append(A(u)+v)
    for uedge in (True,False):
        for sign in [-1,1]:
            const=sign*(1.5 if uedge else b)
            low,high=(-b,b) if uedge else (-1.5,1.5)
            def pt(t):return (A(const)+t,const) if uedge else (A(t)+const,t)
            for upper in (True,False):
                for target in (-1,1):
                    def f(t):return ends(*pt(t),upper)-target
                    if f(low)*f(high)<0:knots.append(pt(brentq(f,low,high,xtol=1e-14))[0])
    knots=sorted(set(knots))
    x,wx=gl(n)
    z=x**3*(10+x*(-15+6*x));weights=wx*30*x*x*(1-x)**2
    arrays=[]
    for low,high in zip(knots,knots[1:]):
        if high-low<1.e-13:continue
        # Evaluate both tails without subtracting nearly equal values.
        L=(low+(high-low)*z) if abs(low)<abs(high) else (high-(high-low)*z)
        left=np.maximum(-1.5,inv(L-b));right=np.minimum(1.5,inv(L+b))
        cuts=[left,right]
        for upper in (False,True):
            for target in (-1,1):
                a=left.copy();h=right.copy()
                for _ in range(48):
                    mid=.5*(a+h);mask=ends(L,mid,upper)<target
                    a,h=np.where(mask,mid,a),np.where(mask,h,mid)
                cuts.append(.5*(a+h))
        boundaries=np.sort(np.array(cuts),axis=0)
        for u0,u1 in zip(boundaries,boundaries[1:]):
            if np.max(u1-u0)<1e-13:continue
            U=u0[:,None]+(u1-u0)[:,None]*z
            wt=(high-low)*(u1-u0)[:,None]*weights[:,None]*weights
            arrays.append(np.stack([np.broadcast_to(L[:,None],U.shape),U,wt]).reshape(3,-1))
    L,U,W=np.concatenate(arrays,axis=1)
    p,q,a,h,top=setup(L,U);neg=L<0
    aa=abs(a)
    def value(r):return aa*(np.sinh(r)**2+neg)
    hi=np.arcsinh(np.sqrt(np.maximum(0,h/aa-neg.astype(float))))
    def row(r):
        s=value(r)
        return -10*U-16*(L-A(U))+32*lam/3*((3*p*q-p**3+3*s*(p*p-2*p*s+2*s*s-q))/2-794)
    def cut(level):
        l=0*hi;r=hi
        for _ in range(48):
            mid=.5*(l+r);sel=row(mid)<level
            l,r=np.where(sel,mid,l),np.where(sel,r,mid)
        return np.where(row(0)>=level,0,np.where(row(hi)<=level,hi,.5*(l+r)))
    r0,r1=cut(-1),cut(1);assert np.all(r1>=r0)
    total=0.
    for z,dz in zip(*gl(nr)):
        r=r0+z*(r1-r0);s=value(r)
        diff=np.sqrt(.75*aa*(np.sinh(r)**2+(~neg))*(top-s))
        t=(p-s)*.5-diff;v=(p-s)*.5+diff
        num=(s-t)**2*v*(1-g*v)+(s-v)**2*t*(1-g*t)+(2*diff)**2*s*(1-g*s)
        den=np.sqrt(.75*(top-s)*(1-g*s)*t*(1-g*t)*v*(1-g*v))
        total+=dz*np.sum(W*(r1-r0)*num/den)/Z
    return dict(order=n,inner=nr,ratio=float(total),partitions=len(knots)-1,g=g,w=w,lam=lam)
def main(path):
    root=Path(path);out=root/'edge3_graded.json';assert not out.exists()
    stamp=lambda:datetime.now(timezone.utc).isoformat()
    hist=dict(start=stamp(),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=[])
    for row in json.loads((root/'edge3.json').read_text('utf8'))['rows']:
        if row['N']==2:continue
        k,ga,C=map(row.get,('k','gamma','C'))
        t=[partition(k,ga,C,n,r) for n,r in [(8,24),(14,44),(22,68)]]
        diff=abs(t[-2]['ratio']/t[-1]['ratio']-1)
        print(k,'lam %.5g'%t[-1]['lam'],'ratio %.11g'%t[-1]['ratio'],'diff %.3g'%diff,flush=True)
        hist['rows'].append(dict(k=k,gamma=ga,C=C,trials=t,relative_change=diff))
    hist['stop']=stamp();out.write_text(json.dumps(hist,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':main(sys.argv[1])
