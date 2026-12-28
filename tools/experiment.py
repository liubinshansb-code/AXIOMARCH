"""Development only. Two fixed variants, all seeds, identical candidate generator."""
import sys,time,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from system import ROOT,checked,unique,digest,dump,np
import evaluation as ev
from ranker import score
from features import phi

class Experiment(ev.Solver):
    def rankbatch(self,pending,g):
        if self.kind in ('007M','fixed'):
            return super().rankbatch(pending,g)
        x=np.asarray([phi(h,g,c) for h,c,_ in pending])
        base=np.asarray([self.priority(h,g,c) for h,c,_ in pending])
        if self.variant_mode=='residual':
            delta=score(self.model,x-phi(g,g,1),self.kind)
        else:
            # Compare against a deterministic sample of up to 8 siblings.
            refs=x[np.linspace(0,len(x)-1,min(len(x),8),dtype=int)]
            diff=(x[:,None,:]-refs).reshape(-1,x.shape[1])
            delta=score(self.model,diff,self.kind).reshape(len(x),-1).mean(1)
        return base-2*delta

def run(mode,full,run_id):
    if Path(run_id).name!=run_id or run_id=='..':raise ValueError('run ID required')
    source=ROOT/'runs'/run_id
    cfg=checked(source)
    if cfg['search_budget']!=12:raise ValueError('budget')
    reference=next((f.parent for f in sorted(source.glob('*/complete.json'))
        if f.parent.name.startswith(('eval-','audit-')) and
        json.loads((f.parent/'metrics.json').read_text())['questions']==(260 if full else 16)),None)
    if reference is None:raise ValueError('Run a matching baseline replay first')
    if digest(reference/'proofs.json')!=json.loads((reference/'complete.json').read_text())['proofs.json']:
        raise ValueError('Reference changed')
    dest=source/(mode+'-'+unique())
    dest.mkdir()
    dump(dest/'plan.json',dict(mode=mode,full=full,weight=2,refs=8,seeds=cfg['seeds'],
         budget=12,split='development',script=digest(Path(__file__)),manifest=digest(source/'manifest.json')))
    start=time.perf_counter()
    original=ev.Solver
    try:
        Experiment.variant_mode=mode
        ev.Solver=Experiment
        ev.evaluate(source,dest,cfg,full)
    finally:
        ev.Solver=original
    checked(source)
    results=json.loads((dest/'proofs.json').read_text('utf8'))
    old=json.loads((reference/'proofs.json').read_text('utf8'))
    for n,d in results.items():
        for key in ('007M','fixed'):
            if d[key]!=old[n][key]:raise ValueError((n,key))
    dump(dest/'time.json',dict(wall_seconds=time.perf_counter()-start))
    dump(dest/'complete.json',{p.name:digest(p) for p in dest.iterdir()})
    print(dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['residual','siblings'])
    p.add_argument('--full',action='store_true')
    p.add_argument('run_id')
    a=p.parse_args()
    run(a.mode,a.full,a.run_id)
