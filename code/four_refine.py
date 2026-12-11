"""Re-evaluate the critical fourth test with a graded Y partition.

The fourth trace clips the u integral at the wall. Cluster Y nodes at all
limiting entry and exit values, including the other end of the sector.
"""
from pathlib import Path
from datetime import datetime,timezone
import math,hashlib,json,sys
import four_global as fg
import numpy as np
from four_global import TEMPLATES,Z,nodes,intervals,restrict4,integrate_z
def graded(template,k,gamma,C,N,order,zorder):
    y=np.array(TEMPLATES[template]);assert y.sum()==0
    p2,p3,p4=[float(sum(y**q)) for q in (2,3,4)]
    delta=math.exp2(-k);g=C*math.exp2(-k*gamma); w1,w2,w3=[delta/g**j for j in [1,2,3]]
    assert g*math.sqrt(p2+w2)<.5 and N in (3,4)
    # M=mu/w1. S=6M-24g^2 p2(y) M+64g^2 w1^2 M^3.
    # r=192(abc-p3*/24)/w3 so the third test is |r-S|<=1.
    Ycuts=[-.5,.5];g4=g**4/delta
    if N==4:
        assert template=='sym'
        Ycuts+= [a for a in [(-288*g4-1)/8,(-288*g4+1)/8,(512*g4-1)/8,(512*g4+1)/8] if -.5<a<.5]
        Ycuts=sorted(set(Ycuts))
    z,dz=nodes(order);rr,ss,yy=np.meshgrid(z,z,z,indexing='ij')
    w=dz[:,None,None]*dz[None,:,None]*dz[None,None,:]
    value=0.
    for y0,y1 in zip(Ycuts,Ycuts[1:]):
        if y1-y0<1.e-14:continue
        eta=yy**4/(yy**4+(1-yy)**4)
        det=4*eta*(1-eta)/(yy*(1-yy))
        Y=y0+(y1-y0)*eta;P=p2+w2*Y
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
                value+=np.sum(F*w*det*(y1-y0)*dr*(Shi-Slo)/(192*(A+3*B*M*M)))
    R=float(value*24*32/Z**2)
    assert np.isfinite(R) and R>0
    return dict(ratio=R,logP=math.log(R)+8*math.log(g)+sum(map(math.log,(w1,w2,w3))),
                g=g,w=[w1,w2,w3],log_inverse_w3=-math.log(w3))

def main(path):
    p=Path(path)/'four_refined.json';assert not p.exists()
    fn=graded
    stamp=lambda:datetime.now(timezone.utc).isoformat()
    hashes={Path(f).name:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [__file__,fg.__file__]}
    d=dict(start=stamp(),sha256=hashes,rule='fourth power rational grading, both ends, Gauss-Legendre',rows=[])
    for s in [1.,4.,5.,6.]:
        for k in [48,96,192,288]:
            C=(s/288)**.25
            row=dict(k=k,gamma=.25,N=4,C=C,cap=s,trials=[])
            for n,q in [(12,32),(18,48),(26,64)]:
                out=fn('sym',k,.25,C,4,n,q)
                row['trials'].append(dict(order=n,zorder=q,**out))
            diff=abs(row['trials'][-2]['ratio']/out['ratio']-1)
            row.update(rel_difference=diff)
            d['rows'].append(row)
            print(s,k,out['ratio'],diff,flush=True)
    d['stop']=stamp()
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':main(sys.argv[1])
