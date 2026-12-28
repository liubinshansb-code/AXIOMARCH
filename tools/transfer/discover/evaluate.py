"""Target-only evaluation. No learner updates or retraining."""
from bench import *
import json,hashlib
def event(task,x):
    a,b,c=x[...,2],x[...,3],x[...,4]
    return {'graph':a&b,'or':a|b,'asym':a&(1-b),'xor':a^b,'majority':(a+b+c>=2).astype(int)}[task]

def evaluate():
    path=HERE/'source.json'
    rows=json.loads(path.read_text())+json.loads((HERE/'gate.json').read_text())
    out=[]
    for r in rows:
        task,seed,method=r['task'],r['seed'],r['model']
        p=np.array(r['order'])
        group=[] if r['subset'] is None else sorted(p[r['subset']].tolist())
        result=[task,method,seed,str(group),int(bool(group))]
        if task=='negative':
            out.append(result+['']*7);continue
        true=[2,3,4] if task=='majority' else [2,3]
        result.append(int(group==true))
        if not group:
            out.append(result+[0]*6);continue
        w=np.array(r['weights'])
        def encode(x,order=p):
            return predict(x.reshape(-1,6)[:,order],w).reshape(x.shape[:-1])
        rng=np.random.default_rng(86401+seed)
        grids=np.array(list(product([0,1],repeat=6)))
        truth=event(task,grids)
        # One positive and one negative labeled example, no group indices supplied.
        anchor=np.array([rng.choice(np.flatnonzero(truth==k)) for k in (0,1)])
        bits=encode(grids[anchor])
        def read(x,order=p):
            return np.abs(encode(x,order)[...,None]-bits).argmin(axis=-1)
        unseen=np.delete(np.arange(64),anchor)
        good=int(np.sum(read(grids[unseen])==truth[unseen]))
        # New problem 1: weighted sum of events in variable-length streams.
        # New problem 2: index of the first matching timestep, -1 if absent.
        hits=first=wrong=flat=0
        for n in (3,11,37,97):
            x=rng.integers(2,size=(32,n,6))
            y=event(task,x)
            cost=rng.integers(1,10,size=y.shape)
            pred=read(x)
            def same(z):return int(np.sum(np.sum(z*cost,axis=1)==np.sum(y*cost,axis=1)))
            def pos(z):return np.where(z.any(1),z.argmax(1),-1)
            hits+=same(pred)
            first+=int(np.sum(pos(pred)==pos(y)))
            wrong+=same(read(x,(p+1)%6))
            flat+=same(np.zeros_like(y))
        # Change only unused context bits; compare bit outputs for each event input.
        stable=all(len(set(encode(grids)[(grids[:,true]==a).all(1)]))==1 for a in np.unique(grids[:,true],axis=0))
        out.append(result+[good,hits,first,wrong,flat,int(stable)])
    with (HERE/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('task model seed group selected exact_group unseen62 weighted128 first128 miswired128 constant128 invariant'.split())
        writer.writerows(out)
    print('source',hashlib.sha256(path.read_bytes()).hexdigest())
    for method in dict.fromkeys(r[1] for r in out):
        vals=[r for r in out if r[1]==method and r[0]!='negative']
        print(method,'selected,group,unseen,weighted,first,miswired,constant,invariant',np.sum([r[4:] for r in vals],0),
              'false',sum(r[4] for r in out if r[1]==method and r[0]=='negative'))
        print([sum(r[5] for r in vals if r[0]==t) for t in ('graph','or','majority','xor','asym')])
if __name__=='__main__':evaluate()
