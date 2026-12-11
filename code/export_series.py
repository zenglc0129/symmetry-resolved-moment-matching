"""Export tidy plotted series from stored results without fitting parameters."""
from pathlib import Path
import json,csv,os,math,sys
from fractions import Fraction as Q
from argparse import ArgumentParser
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads((root/p).read_text('utf8'))
def save(folder,name,rows):
    f=folder/(name+'.tsv')
    with f.open('w',encoding='utf8',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print(name,len(rows))
def export(target):
    target.mkdir(parents=True,exist_ok=True)
    r=[]
    def add(n,N,group,k,ell,val,diag,source):
        r.append(dict(n=n,N=N,group=group,k=k,log_inverse=ell,ratio=val,relative_order_change=diag,source=source))
    p='data/raw/four/four_global.json'
    for t in read(p)['rows']:
        if t['N']!=3 or t['gamma']!=7/24:continue
        v=t['trials'][-1]
        add(4,3,t['template'],t['k'],v['log_inverse_w3'],v['ratio'],t['rel_difference'],p)
    p='data/raw/four/four_refined.json'
    for t in read(p)['rows']:
        v=t['trials'][-1]
        add(4,4,'cap'+str(int(t['cap'])),t['k'],v['log_inverse_w3'],v['ratio'],t['rel_difference'],p)
    p='data/raw/edge3.json'
    for t in read(p)['rows']:
        if t['N']!=2:continue
        v=t['trials'][-1]
        add(3,2,'resonant',t['k'],v['log_inverse'],v['ratio'],t['relative_change'],p)
    p='data/raw/edge3_graded.json'
    for t in read(p)['rows']:
        v=t['trials'][-1]
        if t['gamma']==.4:continue
        idx=min([3,11,14.4],key=lambda i:abs(i-576*v['lam']))
        assert abs(idx-576*v['lam'])<1.e-10
        add(3,3,'cap'+str(idx),t['k'],-math.log(v['w']),v['ratio'],t['relative_change'],p)
    p='data/raw/edge_triple.json'
    for t in read(p)['rows']:
        add(3,2,'strip'+str(t['z'][-1]),t['k'],t['log_inverse_w2'],t['ratio'],t['relative_order_change'],p)
    save(target,'singular',r)
    rows=[];src=read('data/raw/obs6/summary.json')
    for t in src['events']:
        for u in ['separate','pooled','pooled_only']:
            a=t[u];l,h=a['Wilson95']
            rows.append(dict(epsilon=t['eps_active'],full_delta=t['eps_physical'],event=u,draws=src['draws'],
                             hits=a['hits'],frequency=a['frequency'],low=l,high=h))
    save(target,'obs6',rows)
    rows=[]
    for t in read('data/raw/exact_moments.json'):
        rows.append(dict(L=t['L'],mode=t['mode'],dR=t['dR_min'],m1=t['mean'][0],var_exact=t['covariance'][0][0],
                         var_m1=float(Q(t['covariance'][0][0]))))
    save(target,'reference',rows)
if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('--out',required=True,type=Path)
    export(parser.parse_args().out)
