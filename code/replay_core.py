"""Re-evaluate the trace samples and singular-fiber integrals in a fresh temporary output tree.

Usage: python code/replay_core.py [--report PATH] [--quick]
The current archive is never used as an output area by a numerical program.
"""
from pathlib import Path
import os,sys,math,json,hashlib,time,subprocess,tempfile,argparse
from datetime import datetime,timezone
root=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--report',type=Path)
    ap.add_argument('--quick',action='store_true')
    args=ap.parse_args()
    if args.report and args.report.exists():raise FileExistsError(args.report)
    env=os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONUTF8','PYTHONDONTWRITEBYTECODE'):env[k]='1'
    env['CUDA_VISIBLE_DEVICES']=''
    report=dict(start=utc(),backend='CPU',quick=args.quick,runs=[],precision='float64/complex128')
    # Output argument can be a directory or a single file. Relative paths within
    # this table are shared with the original data/raw tree.
    jobs=[
      ('obs6','obs6','obs6/summary.json'),
      ('four_global','four','four/four_global.json'),
      ('four_refine','four','four/four_refined.json'),
      ('check_constants','.','constant_checks.json'),
      ('edge3_global','edge3.json','edge3.json'),
      ('edge3_refine','.','edge3_graded.json'),
      ('edge_strip','.','edge_triple.json')]
    with tempfile.TemporaryDirectory(prefix='trace_replay_') as name:
        tmp=Path(name)
        for script,arg,rel in jobs[:1] if args.quick else jobs:
            start=time.monotonic();file=root/'code'/(script+'.py')
            p=subprocess.run([sys.executable,str(file),str(tmp/arg)],env=env,cwd=root,capture_output=True,timeout=600)
            if p.returncode:
                print(p.stdout.decode('utf8','replace')[-1200:],p.stderr.decode('utf8','replace')[-1200:])
                p.check_returncode()
            a=root/'data/raw'/rel;b=tmp/rel
            old=json.loads(a.read_text('utf8'));new=json.loads(b.read_text('utf8'))
            ignore={'utc','seconds','start','stop','numpy','version','time'}
            stats=dict(comparisons=0,integer_checks=0,fp_changed=0,maximum_scaled_error=0.)
            def match(x,y,path=''):
                if isinstance(x,dict):
                    assert set(x)==set(y),(script,path)
                    for k in x:
                        if not path and k in ignore:continue
                        if k=='raw_sha256' and script=='obs6':continue
                        match(x[k],y[k],path+'/'+k)
                elif isinstance(x,list):
                    assert len(x)==len(y)
                    for i,(xx,yy) in enumerate(zip(x,y)):match(xx,yy,path+'/'+str(i))
                elif isinstance(x,float):
                    er=abs(x-y)/max(1.,abs(x),abs(y))
                    assert math.isfinite(er) and er<1.e-8,(script,path,x,y)
                    stats['comparisons']+=1;stats['fp_changed']+=int(x!=y)
                    stats['maximum_scaled_error']=max(stats['maximum_scaled_error'],er)
                else:
                    assert x==y,(script,path,x,y)
                    if isinstance(x,int):stats['integer_checks']+=1
            match(old,new)
            if script=='obs6':
                import numpy as np
                u,v=[r/'obs6/trace_pairs.npy' for r in [root/'data/raw',tmp]]
                assert old['raw_sha256']==sha(u) and new['raw_sha256']==sha(v)
                error=float(np.max(abs(np.load(u,allow_pickle=False)-np.load(v,allow_pickle=False))))
                assert error<1.e-12
                stats['raw_obs6_max_abs']=error;stats['npy_identical']=sha(u)==sha(v)
            report['runs'].append(dict(script=script,source_sha256=sha(file),result=rel,original_sha256=sha(a),
               replay_sha256=sha(b),elapsed_s=time.monotonic()-start,**stats))
            print(script,stats,flush=True)
    report['stop']=utc()
    if args.report:args.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Compared',len(report['runs']),'recalculated result sets.')
if __name__=='__main__':main()
