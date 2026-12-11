"""Independent scalar limits for four roots. Two coordinates for the one-trace, two-root counterexample."""
from math import sqrt,asin,cos,sin,pi,log,exp,log1p
from scipy.integrate import quad
from pathlib import Path
from datetime import datetime,timezone
import json,sys,hashlib
def test2(k,tol):
    eps=2.**(-k);ell=log(1/eps)
    # U(2) circular center phase is uniform given the magnitude of half its trace.
    def radial(s):
        r=eps*exp(s)
        return sqrt(max(0,1-r*r))*asin(exp(-s))*exp(s)
    a,ea=quad(radial,0,ell,epsabs=tol,epsrel=tol,limit=300)
    one=2/pi*(sqrt(1-eps*eps)+asin(eps)/eps)+8/pi**2*a
    # Reflect the second folded root about 1/2. For x >= y, integrate y exactly.
    # Use x=sin(phi)^2. Symmetry about x=1-y duplicates the lower half of the strip.
    def angle(phi):
        x=sin(phi)**2
        psi=asin(sqrt(max(0,x-eps)))
        ds=eps/sin(phi+psi) if x>eps else sin(phi)
        return (asin(min(ds,1))+cos(2*phi)*cos(phi+psi)*ds)/eps
    p=asin(sqrt(eps))
    # Split the whole triangle, scaling the two edge pieces near 0 and pi/2.
    b,eb=quad(lambda t:angle(t*p)*p,0,1,epsabs=tol,epsrel=tol,limit=300)
    def bulk(u):
        r=p*exp(u)
        x=sin(r)**2
        ds=eps/sin(r+asin(sqrt(max(0,x-eps))))
        left=asin(ds)+cos(2*r)*cos(r+asin(sqrt(max(0,x-eps))))*ds
        q=asin(sqrt(min(1,x+eps)));dh=eps/sin(r+q)
        right=asin(dh)+cos(2*r)*cos(r+q)*dh
        return r*(left+right)/eps
    c,ec=quad(bulk,0,log((pi/4)/p),epsabs=tol,epsrel=tol,limit=300)
    def upper(t):
        r=t*p;q=asin(sqrt(sin(r)**2+eps));dh=eps/sin(r+q)
        return p*(asin(dh)+cos(2*r)*cos(r+q)*dh)/eps
    d,ed=quad(upper,0,1,epsabs=tol,epsrel=tol,limit=300)
    two=8/pi**2*(b+c+d)
    return dict(k=k,tolerance=tol,log_inverse=ell,radial_P_over_delta=one,Jacobi_P_over_delta=two,
                relative_gap=abs(two/one-1),internal_error_estimates=[8/pi**2*ea,8/pi**2*(eb+ec+ed)])
def width(c):return max(0.,min(.25,(5-abs(c))/8))
def scalar(cap):
    # q=u^2/(5/2) ranges from 0 to 1/2. Subtract the pole width first.
    r=2.5;lam=cap/288;Z=pi*pi/32
    knots=[0,.5]
    for c in (-5.,-3.,3.,5.):
        t=(c+cap)/(32*lam*16*r*r)
        if 0<t<.25:knots.append(.5*(1-sqrt(1-4*t)))
    knots=sorted(set(knots));base=width(cap)
    def integ(q):
        h=-cap+32*lam*16*r*r*q*(1-q)
        return 8/Z**2*r/3*(1/(1-q)-3*q)*(width(h)-base)/q
    vals=[quad(integ,a,b,epsabs=1e-10,epsrel=1e-11) for a,b in zip(knots,knots[1:])]
    return base,sum(a for a,b in vals),sum(b for a,b in vals)
def main(root):
    loc=Path(root);four=loc/'four'
    dest=loc/'constant_checks.json';assert not dest.exists()
    out=dict(time=datetime.now(timezone.utc).isoformat(),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             two=[test2(k,t) for k in (8,16,32,64,128,256) for t in (1e-8,1e-11)],four=[])
    C3=20480/(3*pi**4);b3=C3*(log(192*2.5**1.5)-7*log(2)/3)
    out.update(slope=C3,intercept=b3)
    for d in json.loads((four/'four_refined.json').read_text('utf8'))['rows']:
        last=d['trials'][-1];f,b,e=scalar(d['cap'])
        test=f*(b3+C3*last['log_inverse_w3'])+b
        out['four'].append(dict(k=d['k'],cap=d['cap'],slope=f*C3,intercept=b+f*b3,scalar_error_estimate=e,
                                finite=last['ratio'],expansion=test,relative_difference=abs(last['ratio']/test-1)))
    print('two algorithms maximum relative discrepancy',max(a['relative_gap'] for a in out['two']))
    for a in out['two'][1::2]:print(a['k'],a['radial_P_over_delta'],a['Jacobi_P_over_delta'])
    for a in out['four'][3::4]:print(a)
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':main(sys.argv[1])
