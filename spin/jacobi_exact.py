"""Reference check independent of the three-term and Fourier recurrences.

Expand shifted Jacobi polynomials by their explicit finite coefficients.
Use the *two half-weight Jacobi factors* also for self-flip components.
No floating-point arithmetic in the moment and covariance comparisons.
"""
from functools import lru_cache
from fractions import Fraction as Q
from math import comb,prod,factorial


@lru_cache(None)
def binom(x,j):
    if j<0:return 0
    if j==0:return Q(1)  # Includes binom(-1,0) for the constant arcsine polynomial.
    if x.denominator==1:return Q(comb(int(x),j))
    return prod(x-i for i in range(j))/Q(factorial(j))


@lru_cache(None)
def jac(k,a,b):
    # J_k(a,b) has x^a(1-x)^b weight. P_n^(b,a)(2x-1).
    @lru_cache(None)
    def coeff(n,p):
        if p<0 or p>n:return 0
        return (-1)**(n-p)*binom(n+a,n-p)*binom(n+a+b+p,p)
    @lru_cache(None)
    def norm(n):
        # Integrate by parts in Rodrigues, divide by B(1+a,1+b).
        return coeff(n,n)*prod((a+1+i)*(b+1+i) for i in range(n))/prod((a+b+2+i) for i in range(2*n))
    polys=[[-1,2],[1,-8,8],[-1,18,-48,32],[1,-32,160,-256,128]]
    means=[Q() for _ in polys];cov=[[Q() for _ in polys] for _ in polys]
    for n in range(k):
        C=[{} for _ in polys]
        for j,P in enumerate(polys):
            for l in range(n+j+1,n-1,-1):
                num=sum(x*coeff(n,l-u) for u,x in enumerate(P))-sum(t*coeff(v,l) for v,t in C[j].items())
                C[j][l]=num/coeff(l,l)
            means[j]+=C[j][n]
        for l in range(k,n+5):
            f=norm(l)/norm(n)
            for i in range(4):
                for j in range(4):cov[i][j]+=f*C[i].get(l,0)*C[j].get(l,0)
    return means,cov


def folded(n):
    r=n//2;t=Q(1,2)
    return [(r+1,-t,-t),(r,t,t)] if n%2 else [(r,t,-t),(r,-t,t)]


def evaluate(tab,mode):
    d=int(tab[0]['d']);U,V=[sum(int(a[s]) for a in tab) for s in ['u_plus','v_minus']]
    mean=[Q(U+(-1)**i*V,d) for i in range(1,5)];cov=[[Q() for _ in mean] for _ in mean]
    num=U*U+V*V
    for r in tab:
        k=int(r['k_component'])
        if not k:continue
        if mode!='component' and r['is_owner']=='0':continue
        copies=2 if mode!='component' and r['kind']=='paired' else 1
        groups=folded(k) if mode=='algebra' and r['kind']=='self' else [(k,Q(r['v_minus']),Q(r['u_plus']))]
        num+=2*k*copies**2
        w=Q(2*copies,d)
        for spec in groups:
            y,z=jac(*spec)
            for i in range(4):
                mean[i]+=w*y[i]
                for j in range(4):cov[i][j]+=w*w*z[i][j]
    return dict(dR_min=num,mean=list(map(str,mean)),covariance=[list(map(str,a)) for a in cov])
