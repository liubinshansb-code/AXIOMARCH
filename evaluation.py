"""007P development replay. No proof is passed to the ranking interface."""
import sys,subprocess,tempfile,time,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import proof_backend as p
from features import phi
from samples import DATA,dump
from ranker import score

class Solver(p.Safe):
    variant='both'
    def rankbatch(self,pending,g):
        if self.kind=='007M':return [self.priority(h,g,c) for h,c,_ in pending]
        x=np.asarray([phi(h,g,c) for h,c,_ in pending])
        base=x[:,0]+8*x[:,1]+3*x[:,2]
        if self.kind=='fixed':return base
        return base-12*score(self.model,x-phi(g,g,1),self.kind)

def verify(proofs):
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'check.mm'
        path.write_bytes((DATA/'train.mm').read_bytes()+b'\n'+'\n'.join(proofs).encode())
        subprocess.run([sys.executable,'-X','utf8',str(DATA.parent/'mmverify.py'),str(path)],check=True)

def evaluate(run,folder,cfg,full=False):
    models={}
    for path in sorted(run.glob('model_*.npz')):
        with np.load(path,allow_pickle=False) as f:
            models[path.stem[6:]]=dict(f)
    if not models:raise ValueError('No checkpoint')
    options=[('007M','007M',None),('fixed','fixed',None)]
    for name,model in models.items():
        for kind in ('local','frozen','mlp'):
            options.append((name+'_'+kind,kind,model))
    cert=[];labels=list(p.A);order={n:i for i,n in enumerate(p.db.labels)}
    result={};stats=defaultdict(lambda:[0,0,0,0])
    for group,spec in p.read('development').items():
        cut=spec['cut']
        if cut not in (1000,1050,2500):raise ValueError('Unsupported history cut')
        m=Solver(cut,p.read('active')+p.read('lemmas'))
        m.w=np.load(DATA/'coordinate.npy')
        prev=labels.index(p.P[cut])
        items=list(spec['cases'].items())
        if not full:
            # Include both successes and budget failures in the regression suite.
            chosen=set()
            for success in (True,False):
                chosen.update([n for n,(ok,_) in items if ok==success][:2])
            items=[pair for pair in items if pair[0] in chosen]
        for n,expect in items:
            end=labels.index(n)
            if end<prev or n in result:raise ValueError(n)
            p.Skill.directproof.cache_clear();p.Agent.directproof.cache_clear()
            m.grow(labels[prev:end]);prev=end;m.index();m.cache={}
            g=tuple(p.A[n][3]);result[n]={}
            for key,m.kind,m.model in options:
                r=m.dual(g,cfg['search_budget'],61)
                ok=bool(r['proof'])
                if key=='007M' and cfg['search_budget']==12 and [ok,r['expanded']]!=expect:
                    raise ValueError(('007P regression',n,expect,r))
                if r['expanded']>cfg['search_budget'] or r['statement']!=' '.join(g):raise ValueError(n)
                if ok:
                    if not all(p.db.labels[x][0]=='$f' or order[x]<order[n] for x in r['proof']):
                        raise ValueError('Future statement '+n)
                    cert.append('systemCheck%d $p '%len(cert)+r['statement']+' $= '+' '.join(r['proof'])+' $.')
                result[n][key]=r
                s=stats[key];s[0]+=int(ok);s[1]+=r['expanded']
                ref=bool(result[n]['007M']['proof'])
                s[2]+=int(ok and not ref);s[3]+=int(ref and not ok)
        print(group,len(items),flush=True)
    verify(cert)
    dump(folder/'proofs.json',result)
    dump(folder/'metrics.json',dict(questions=len(result),verified=len(cert),
        columns=['solved','expanded','gained','lost'],models=dict(stats)))
    print('verified',len(cert),'records on',len(result),'development goals')
