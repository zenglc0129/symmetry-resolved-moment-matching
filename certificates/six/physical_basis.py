"""Check all 35 witnesses in the 20-state spin basis before projection."""
from pathlib import Path
from itertools import combinations
import json
import sympy as s

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

path = Path(__file__).with_name("lie_certificate.json")
data = json.loads(path.read_text(encoding="utf-8"))
states=[sum(1<<j for j in row) for row in combinations(range(6),3)]
def bit(i,x):return (x>>(i%6))&1
def ket(x):return s.eye(20)[:,states.index(x)]
mat={}
for i in range(6):
    k=s.zeros(20);d=s.zeros(20)
    for j,x in enumerate(states):
        # Sites read left to right beginning at i-1.
        window=''.join(str(bit(t,x)) for t in range(i-1,i+3))
        if window in ('0010','0100','1011','1101'):
            y=x^(1<<i)^(1<<((i+1)%6));k[states.index(y),j]=-s.I
        d[j,j]=s.I*(2*(bit(i,x)^bit(i+2,x))-1)
    mat['K'+str(i)]=k;mat['D'+str(i)]=d
basis=[s.Matrix.hstack(*(ket(x)+sign*ket(63-x) for x in reps))
       for reps in ([11,13,19],[22,25,26]) for sign in (1,-1)]
fr=[7,14,21,28]
def reduce_physical(M):
    assert M+M.H==s.zeros(20)
    result=[];traces=[]
    for B in basis:
        X=B.T*M*B/2
        assert M*B==B*X
        result.extend([s.im(X[i,i]) for i in range(3)])
        traces.append(s.im(s.trace(X)))
        for i,j in combinations(range(3),2):result.extend([s.re(X[i,j]),s.im(X[i,j])])
    for x in fr:
        z=(ket(x).T*M*ket(x))[0]
        for v in [x,63-x]:assert M*ket(v)==z*ket(v)
        result.append(s.im(z));traces.append(s.im(z))
    assert all(s.sympify(v).is_Integer for v in result+traces)
    return [int(v) for v in result],[int(v) for v in traces]
def physical(word):
    X=mat[word[-1]]
    for j in reversed(word[:-1]):X=mat[j]*X-X*mat[j]
    return X
T=[]
for name in data['generator_order']:
    entries,tr=reduce_physical(mat[name]);assert entries==data['generators'][name]
    assert tr==data['sector_traces_divided_by_i'][name];T.append(tr)
    assert tr[0]==tr[1]==tr[2]==tr[3]==tr[4]+tr[5]+tr[7]==-tr[6]
V=[reduce_physical(physical(w))[0] for w in data['word_list']]
assert V==data['integer_rows']
checked={}
for name,d in data['minors'].items():
    if name == 'sector_traces':
        a = s.Matrix(T)
    elif name == 'commutators':
        a = s.Matrix(V[:32])
    elif name == 'mobile':
        a = s.Matrix(V)[:, :36]
    elif name == 'full':
        a = s.Matrix(V)
    else:
        raise ValueError("Unknown minor")
    assert a.rank() == d['rank']
    x=a.extract(d['rows'],d['columns'])
    det=int(x.det(method='domain-ge'))
    assert det==d['determinant']!=0 and x.shape==(d['rank'],d['rank'])
    checked[name]=dict(order=x.rows,det=det)
    if __name__ == "__main__":
        print(name,x.rows,det)
assert s.Matrix(V).rank()==35 and s.Matrix(T).rank()==3
assert len(V) == 35 and set(checked) == {"commutators", "mobile", "full", "sector_traces"}
