"""Full folded-U(4) trace box. Exact sector changes, deterministic double quadrature.

Run in an empty output directory. No Monte Carlo or fitted exponents.
The interval implementation resolves tiny products before assembling x_i.
"""
import numpy as np
from pathlib import Path
from functools import lru_cache
import json,math,time,sys,hashlib
from datetime import datetime,timezone
Z=math.pi**2/32
LEAD=20/(3*Z**2)
TEMPLATES={'sym':[-2.,-1.,1.,2.], 'skew':[-2.,-.5,.75,1.75]}
@lru_cache(None)
def nodes(k):
    x,w=np.polynomial.legendre.leggauss(k)
    return (1+x)*.5,w*.5

def intervals(R2,t):
    # q = u^2 / R^2 solves q sqrt(1-2q)=s at both ends.
    s=np.abs(t)/R2**1.5
    assert np.all((s>0)&(s<.13))
    lo=s.copy();hi=.5+0*s
    for _ in range(9):
        lo-=(lo*np.sqrt(1-2*lo)-s)*np.sqrt(1-2*lo)/(1-3*lo)
        hi-=(hi**2*(1-2*hi)-s*s)/(2*hi*(1-3*hi))
    assert np.allclose(lo*np.sqrt(1-2*lo)/s,1,rtol=2e-14,atol=0)
    assert np.max(abs(hi**2*(1-2*hi)-s*s))<1e-15
    return .5*np.log(R2*lo),.5*np.log(R2*hi)

def restrict4(lo,hi,Y,t,r2,mu,g4,p4):
    # Along this ordered sector p4 increases monotonically in log u.
    base=4*mu**4+24*mu**2*r2+96*mu*t+4*r2**2-p4
    def gap(s):
        u2=np.exp(2*s)
        return 32*g4*(base+16*(u2*(r2-u2)+t*t/u2))-8*Y
    def cut(target):
        x=lo.copy();y=hi.copy()
        for _ in range(46):
            mid=(x+y)*.5; below=gap(mid)<target
            x=np.where(below,mid,x);y=np.where(below,y,mid)
        return np.where(gap(lo)>=target,lo,np.where(gap(hi)<=target,hi,.5*(x+y)))
    return cut(-1),cut(1)

def integrate_z(L,H,t,r2,mu,g,k):
    # The 24 chambers at fixed product sign are related by permutations
    # of the four physical roots. Average the full weight over the six
    # choices of the first Jacobi pair, and multiply by 24 outside.
    z,dz=nodes(k);res=0.
    for zi,wi in zip(z,dz):
        u=np.exp(L+zi*(H-L));u2=u*u
        B=r2-u2; D=np.sqrt(B*B-4*(t/u)**2)
        a2=(B+D)*.5; a=np.sqrt(a2);v=t/(u*a);v2=v*v
        x0=.5+g*mu
        x=(x0+g*(a+u+v), x0+g*(a-u-v), x0+g*(-a+u-v), x0+g*(-a-u+v))
        x1,x2,x3,x4=x
        den=np.sqrt(x1*(1-x1)*x2*(1-x2)*x3*(1-x3)*x4*(1-x4))
        def weight(h,i,j,l):return h*i*(1-j)*(1-l)+(1-h)*(1-i)*j*l
        shape=((u2-v2)**2*weight(x1,x2,x3,x4)
               +(a2-v2)**2*weight(x1,x3,x2,x4)
               +(a2-u2)**2*weight(x1,x4,x2,x3))/(6*den)
        res+=wi*shape/D
    return res*(H-L)

def ratio(template,k,gamma,C,N,order,zorder):
    y=np.array(TEMPLATES[template]);assert y.sum()==0
    p2,p3,p4=[float(sum(y**q)) for q in (2,3,4)]
    delta=math.exp2(-k);g=C*math.exp2(-k*gamma); w1,w2,w3=[delta/g**j for j in [1,2,3]]
    assert g*math.sqrt(p2+w2)<.5 and N in (3,4)
    # M=mu/w1. S=6M-24g^2 p2(y) M+64g^2 w1^2 M^3.
    # r=192(abc-p3*/24)/w3 so the third test is |r-S|<=1.
    Ycuts=[-.5,.5];g4=g**4/delta
    if N==4:
        assert template=='sym'
        Ycuts+= [a for a in [(-288*g4-1)/8,(-288*g4+1)/8] if -.5<a<.5]
        Ycuts=sorted(set(Ycuts))
    z,dz=nodes(order);rr,ss,yy=np.meshgrid(z,z,z,indexing='ij')
    w=dz[:,None,None]*dz[None,:,None]*dz[None,None,:]
    value=0.
    for y0,y1 in zip(Ycuts,Ycuts[1:]):
        if y1-y0<1.e-14:continue
        Y=y0+(y1-y0)*yy;P=p2+w2*Y
        A=6-24*g*g*P;B=64*g*g*w1*w1;maxS=.5*A+.125*B
        assert np.min(maxS)>1
        for sign in (1,-1):
            for tail in (False,True):
                r=maxS-1+2*rr if tail else (maxS-1)*rr**4
                dr=2. if tail else 4*(maxS-1)*rr**3
                Slo=r-1;Shi=np.minimum(r+1,maxS)
                S=sign*(Slo+ss*(Shi-Slo)); M=S/A
                for _ in range(3):M-=(M*(A+B*M*M)-S)/(A+3*B*M*M)
                assert np.max(abs(M))<=.5+2e-15
                mu=w1*M;t=p3/24+w3*(sign*r)/192;r2=P/4-mu*mu
                L,H=intervals(r2,t)
                if N==4:L,H=restrict4(L,H,Y,t,r2,mu,g4,p4)
                F=integrate_z(L,H,t,r2,mu,g,zorder)
                value+=np.sum(F*w*(y1-y0)*dr*(Shi-Slo)/(192*(A+3*B*M*M)))
    R=float(value*24*32/Z**2)
    assert np.isfinite(R) and R>0
    return dict(ratio=R,logP=math.log(R)+8*math.log(g)+sum(map(math.log,(w1,w2,w3))),
                g=g,w=[w1,w2,w3],log_inverse_w3=-math.log(w3))

def cases():
    for label in TEMPLATES:
        for k in [24,48,72,96,144,192,288,384]:yield label,k,7/24,1.,3
    for gamma in [.24,.25,.26,.32,1/3]:
        for k in [48,144,288]: yield 'sym',k,gamma,1.,3
    for cap in [1.,4.,5.,6.]:
        for k in [48,96,192,288]: yield 'sym',k,.25,(cap/288)**.25,4

def main(out):
    stamp=lambda:datetime.now(timezone.utc).isoformat()
    start=time.perf_counter()
    out=Path(out);out.mkdir(parents=True,exist_ok=True); a=out/'four_global.json'
    assert not a.exists()
    raw=dict(start=stamp(),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numpy=np.__version__,
             method='ordered Hadamard chambers, constrained cubic, log(u), tensor Gauss-Legendre',
             templates=TEMPLATES,log='natural',precision='float64',predicted_N3_slope=LEAD,rows=[])
    for label,k,gamma,C,N in cases():
        row=dict(template=label,k=k,gamma=gamma,C=C,N=N,delta=math.exp2(-k),trials=[])
        for order,zorder in ([(6,20),(10,36),(16,60)] if N==3 else [(6,24),(10,44),(16,72)]):
            answer=ratio(label,k,gamma,C,N,order,zorder)
            row['trials'].append(dict(order=order,zorder=zorder,**answer))
        row['rel_difference']=abs(row['trials'][-2]['ratio']/answer['ratio']-1)
        print(label,k,round(gamma,6),round(C,6),N,'ratio %.10f'%answer['ratio'],'order difference %.3g'%row['rel_difference'],flush=True)
        raw['rows'].append(row)
    raw.update(stop=stamp(),seconds=time.perf_counter()-start)
    a.write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(len(raw['rows']),'boxes. N=3 predicted coefficient',LEAD)
if __name__=='__main__':main(sys.argv[1])
