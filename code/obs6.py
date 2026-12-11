"""Exact moment constants and one shared U(3)^2 sample on the two active L=6 components."""
from pathlib import Path
from datetime import datetime,timezone
from math import pi,gamma,sqrt
import numpy as np
import hashlib,json,sys

def leading(B):
    n=3*B;h=(n-1)/2
    return (64/pi**3)**B*sqrt(n)*pi**h*(n/8)**(h+B)/gamma(1+h+B)
def wilson(x,n):
    z=1.959963984540054
    p=x/n;a=p+z*z/(2*n);b=z*sqrt(p*(1-p)/n+z*z/(4*n*n));d=1+z*z/n
    return [max(0,(a-b)/d),min(1,(a+b)/d)]
def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=out/'trace_pairs.npy';meta=out/'summary.json';assert not raw.exists() and not meta.exists()
    stamp=lambda:datetime.now(timezone.utc).isoformat()
    seed=467131029;N=2**17;batch=2048
    rng=np.random.Generator(np.random.PCG64(seed))
    info=dict(start=stamp(),seed=seed,stream='NumPy PCG64',version=np.__version__,draws=N,batch=batch,
              shape=[N,2,2],keys=['draw','active_component_11_then_22','m1_then_m2'],
              law='two independent U(3), paired with adjoints, 8 fixed minus signs',
              precision='complex128/float64',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    obs=np.empty((N,2,2));err=0.
    for i in range(0,N,batch):
        shape=(batch,2,3,3)
        X=(rng.standard_normal(shape)+1j*rng.standard_normal(shape))/sqrt(2)
        Q,R=np.linalg.qr(X);d=R.diagonal(axis1=-2,axis2=-1)
        Q=Q*(d/abs(d))[...,None,:]
        err=max(err,float(np.max(abs(Q.conj().swapaxes(-1,-2)@Q-np.eye(3)))))
        obs[i:i+batch,:,0]=np.trace(Q,axis1=-2,axis2=-1).real/3
        obs[i:i+batch,:,1]=np.trace(Q@Q,axis1=-2,axis2=-1).real/3
    np.save(raw,obs,allow_pickle=False)
    info.update(max_unitary_defect=err,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                mean=obs.mean(axis=0).tolist(),population_covariance=np.cov(obs.reshape(N,-1).T,bias=True).tolist(),
                leading_resolved=leading(1)**2,leading_pooled=leading(2),power_resolved=6,power_pooled=5.5)
    e=obs-np.array([0.,-1.])
    sep=np.max(abs(e),axis=(1,2));pool=np.max(abs(e.mean(axis=1)),axis=1)
    assert err<4e-14 and np.max(pool-sep)<1e-14
    info['events']=[]
    for eps in [.25,.3125,.375,.4375,.5,.625,.75,.875,1.]:
        row={'eps_active':eps,'eps_physical':.6*eps}
        for name,mask in [('separate',sep<=eps),('pooled',pool<=eps),('pooled_only',(pool<=eps)&(sep>eps))]:
            n=int(mask.sum());row[name]={'hits':n,'frequency':n/N,'Wilson95':wilson(n,N)}
        assert row['separate']['hits']+row['pooled_only']['hits']==row['pooled']['hits']
        info['events'].append(row)
        print(eps,*(row[k]['hits'] for k in ['separate','pooled','pooled_only']))
    info.update(stop=stamp())
    meta.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print('defect',err,'leading coefficients',leading(1)**2,leading(2))
if __name__=='__main__':main(sys.argv[1])
