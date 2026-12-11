"""Check six-site probability factors and the singular-fiber constants in S2-S7.

All tests use exact arithmetic. Decimal approximations are for display only.
"""
import itertools
import json
import sympy as s
from sympy import Matrix, Rational as Q, gamma, sqrt, pi, simplify, factorial
from fractions import Fraction as F

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

checks={}
def eq(label,got,want):
    residual=simplify(got-want)
    assert residual==0,(label,got,want,residual)
    assert label not in checks
    checks[label]=dict(value=str(got),residual=str(residual))
def Z(k,a,b):
    # Gram determinant of the monomials against the Jacobi measure.
    return simplify(factorial(k)*Matrix(k,k,lambda i,j:
        gamma(a+1+i+j)*gamma(b+1)/gamma(a+b+2+i+j)).det())
def powers(y,k):
    return [s.expand(sum(x**j for x in y)) for j in range(1,k+1)]
def rows(n,t,N):
    # Reconstruct from the original shifted Chebyshev rows, before any row operations.
    x=s.Symbol('x')
    return Matrix(N,N,lambda i,j:s.expand(s.chebyshevt(i+1,2*(t+x)-1)/n).coeff(x,j+1))
def jac(outputs,inputs):
    return s.factor(Matrix(outputs).jacobian(inputs).det())
# S3 and S4. Two-variable midpoint example, then six-site leading constants.
h=Q(1,2)
zA=Z(2,-h,-h); zB=Z(1,h,h); z3=zA*zB
eq('S4 Z2 arcsine',zA,pi**2/4)
eq('S4 Z1 semicircle',zB,pi/8)
V=s.Symbol('V')
eq('S3 folded midpoint',s.integrate(2*4/pi**2,(V,-1/sqrt(8),1/sqrt(8))),4*sqrt(2)/pi**2)
eq('S3 ordinary midpoint',s.integrate(2*(2*V)**2/Z(2,0,0),(V,-1/sqrt(8),1/sqrt(8))),sqrt(2))
def active(B):
    k=3*B
    # Integrate the monomials of the B orthonormal contrast axes on the ball
    # by squaring coordinates and using the Dirichlet integral with a slack variable.
    exps=[Q(3,2)]*B+[h]*(k-1-B)
    unit_ball=s.prod(gamma(t) for t in exps)/gamma(1+sum(exps))
    return simplify(sqrt(k)*(2/z3)**B*2**B*unit_ball*Q(k,8)**sum(exps))
eq('S4 separate coefficient',active(1)**2,243/(4*pi**4))
eq('S4 pooled coefficient',active(2),2304*sqrt(2)/(35*pi**4))
# S2 active determinant and physical witness for both mobile blocks.
c=(1+s.I*sqrt(3))/2
detplus=simplify((c*s.diag(1,1,-1)).det())
eq('S2 witness det(V+)',detplus,1)
eq('S2 det(C)',s.expand(c**3),-1)
for j,target,reached in [(1,-Q(2,5),-Q(1,10)),(2,-Q(1,5),Q(1,10))]:
    physical=lambda r:simplify((8*(-1)**j+12*s.re(s.expand(r**j)))/20)
    eq('S2 target m'+str(j),physical(s.I),target)
    eq('S2 pulse witness m'+str(j),physical(c),reached)
    eq('S2 physical deviation '+str(j),abs(physical(c)-target),Q(3,10))
eq('S2 tolerance conversion',Q(12,20)*h,Q(3,10))
# S6: recover both changes of variables by determinant ratios without solving any row.
mu,u,X,Y,g=s.symbols('mu u X Y g',positive=True)
y4=(mu-u+(X-Y)/2,mu-u-(X-Y)/2,mu+u+(X+Y)/2,mu+u-(X+Y)/2)
coord4=(mu,u,X,Y)
p4=powers(y4,4)
eq('S6 centered P3',s.expand(p4[2]-3*mu*p4[1]+8*mu**3),6*u*X*Y)
j4=abs(jac(y4,coord4))
j42=s.factor(j4/abs(jac([*p4[:2],X,Y],coord4)))
eq('S6 |dy/d(P1,P2,X,Y)|',j42,1/(8*u))
j43=s.factor(j4/jac([*p4[:3],X],coord4))
# This signed expression is evaluated in the positive-X chart with 4u^2>Y^2.
if j43.subs({u:1,Y:0,X:1})<0: j43=-j43
eq('S6 |dy/d(P1,P2,P3,X)| for X>0',j43,1/(48*X*(u*u-Y*Y/4)))
a=sqrt(Q(5,2)); z4a=Z(2,h,-h); z4b=Z(2,-h,h)
eq('S6 Zpair positive left',z4a,pi**2/32)
eq('S6 Zpair negative left',z4b,pi**2/32)
simple4=powers((-2,-1,1,2),4)
double4=powers((-a,-a,a,a),4)
assert simple4==[0,10,0,34] and double4==[0,10,0,25]
values4=[]
for left in itertools.combinations(range(4),2):
    point=[-a if i in left else a for i in range(4)]
    squared=(point[1]-point[0])**2*(point[3]-point[2])**2
    if squared:
        # Products are positive for sufficiently small g, so squared ratio 1 gives ratio 1.
        odds=[(h+g*t)/(h-g*t) for t in point]
        eq('S6 exact wall cancellation '+str(left),s.cancel(odds[0]*odds[1]/(odds[2]*odds[3])),1)
    values4.append(int(squared))
assert sorted(values4)==[0,0,100,100,100,100]
r4=rows(4,h,4)
vol4=simplify(8/abs(r4[:3,:3].det()))
eq('S6 three-test volume',vol4,1)
jlog4=s.cancel(X*j43).subs({u:a,Y:0})
c4=simplify(2*sum(values4)*jlog4*vol4/(z4a*z4b))
eq('S6 three-test logarithmic coefficient',c4,20480/(3*pi**4))
eq('S6 current fourth row U2',r4[3,1],-8)
eq('S6 current fourth row lambda',r4[3,3]*(double4[3]-simple4[3]),-288)
assert not (r4[3,0] or r4[3,2])
radius2=1/abs(r4[1,1]); radius4=1/abs(r4[3,1])
speed4=abs(r4[3,3]*(double4[3]-simple4[3])/r4[3,1])
eq('S6 center contact',radius4/speed4,Q(1,288))
eq('S6 last contact',(radius2+radius4)/speed4,Q(5,288))
def length(lam):
    center=-speed4*lam
    return max(s.S.Zero,min(radius2,center+radius4)-max(-radius2,center-radius4))
grid4=[0,1,3,4,5,6]
lengths={str(i):str(length(Q(i,288))) for i in grid4}
assert list(lengths.values())==['1/4','1/4','1/4','1/8','0','0']
# Independent double antiderivative for E log|3A+B| on the physical box.
G=lambda x:x*x*s.log(abs(x))/2-3*s.S(x)**2/4
Elog=s.expand_log((G(4)-G(2)-G(-2)+G(-4))/12,force=True)
eq('S6 E log absolute cubic linear form',Elog,7*s.log(2)/3-Q(3,2))
shift=s.expand_log(s.log(24*a**3)+s.log(8)-Elog-Q(3,2),force=True)
eq('S6 normalized additive constant in brackets',shift,s.expand_log(s.log(24*a**3)+2*s.log(2)/3,force=True))
# S7: recover the half-plane chart and both surviving labels.
p,d,v=s.symbols('p d v',positive=True)
y3=(v**2,(p-v**2)/2+d,(p-v**2)/2-d)
t=v*sqrt(p-Q(3,2)*v**2)
X3,Y3=sqrt(2)*d+t,sqrt(2)*d-t
eq('S7 P2-p^2/2',s.expand(powers(y3,2)[1]-p*p/2),s.expand(X3*Y3))
j3=abs(jac(y3,(p,d,v)))
eq('S7 |dy/d(p,d,v)|',j3,2*v)
jxy=s.simplify(1/abs(jac((p,X3,Y3),(p,d,v)).subs(v,0)))
eq('S7 |d(p,d,v)/d(p,X,Y)| at v=0',jxy,1/(2*sqrt(2*p)))
simple3=powers((1,4,9),3); double3=powers((0,7,7),3)
assert simple3==[14,98,794] and double3==[14,98,686]
# Evaluate squared density after the v-Jacobian. Squaring avoids spurious square-root signs.
vals3=[]
for zero in range(3):
    yy=[y3[1],y3[2]]
    yy.insert(zero,y3[0])
    a1,a2,b=yy
    density_sq=(a1-a2)**4*b/(a1*a2)*(1-g*b)/((1-g*a1)*(1-g*a2))*j3**2
    val=s.cancel(density_sq.subs({p:14,d:0})).subs(v,0)
    vals3.append(sqrt(val))
assert vals3==[98,98,0]
r3=rows(3,s.S.Zero,3)
vol3=simplify(4/abs(r3[:2,:2].det()))
eq('S7 first-two rectangle area',vol3,Q(9,4))
c3=simplify(2*h*sum(vals3)*jxy.subs(p,14)*vol3/z3)
eq('S7 two-test logarithmic coefficient',c3,504*sqrt(7)/pi**3)
U,B,L=s.symbols('U B lambda')
strip=r3[2,0]*U+r3[2,1]*(B+U)+r3[2,2]*(double3[2]-simple3[2])*L
eq('S7 third row up to sign',strip,-10*U-16*B-1152*L)
assert r3[1,0]+r3[1,1]==0
hu,hb=F(1/abs(r3[0,0])),F(1/abs(r3[1,1]))
su,sb,speed=map(lambda x:F(abs(strip.coeff(x))),(U,B,L))
H=hu*su+hb*sb
assert (hu,hb,H)==(F(3,2),F(3,8),21)
eq('S7 center contact',1/speed,Q(1,1152))
eq('S7 last contact',(H+1)/speed,Q(11,576))
# Intersect a rational polygon with two exact half-planes. No sampled grid in U or B.
def clip(poly,evaluate):
    q=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        va,vb=evaluate(*a),evaluate(*b)
        if va>=0: q.append(a)
        if (va>=0)!=(vb>=0):
            q.append(tuple(x+(y-x)*va/(va-vb) for x,y in zip(a,b)))
    return q
def area(lam):
    poly=[(-hu,-hb),(hu,-hb),(hu,hb),(-hu,hb)]
    for sign in (1,-1):
        poly=clip(poly,lambda u,b:1+sign*(-su*u-sb*b-speed*lam))
    return abs(sum((x*v-y*u for (x,y),(u,v) in zip(poly,poly[1:]+poly[:1])),F(0)))/2
# Cross-check by integrating the convolution of two uniform densities on lengths 30 and 12.
def cum(t):
    return sum((-1)**(i+j)*max(F(0),t-i*2*su*hu-j*2*sb*hb)**2
               for i,j in itertools.product((0,1),repeat=2))/(2*su*sb)
areas={}
for q in map(F,['0','1/2','3','4','5','6','10','21/2','11','72/5']):
    val=area(q/576)
    assert val==cum(H+1-speed*q/576)-cum(H-1-speed*q/576)
    if 10<=q<=11: assert val==(22-2*q)**2/320
    areas[str(q)]=dict(area=str(val),fraction=str(val/F(vol3)))
assert areas['0']['area']=='3/20' and areas['0']['fraction']=='1/15'
assert areas['11']['area']==areas['72/5']['area']=='0'
assert len(checks) == 40
if __name__ == "__main__":
    print(json.dumps(dict(checks=checks, length_by_s288=lengths, area_by_s576=areas),
                     indent=2, sort_keys=True))
