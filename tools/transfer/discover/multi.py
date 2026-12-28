"""Multiple source environments and a neural student of source-only equivalence classes."""
from fresh import *
from learner import code
def identify(x,ys):
    candidates=None
    for y in ys:
        active={j for j in range(x.shape[1]) if essential(x,(j,),y)}
        options={g for g in circuit(x,y) if set(g)<active}
        candidates=options if candidates is None else candidates & options
    # Each source must induce the same equivalence classes, up to bit reversal.
    def compatible(g):
        rows=code(x[:,g]);cols=code(np.delete(x,g,axis=1))
        blocks=[]
        for y in ys:
            block=np.zeros((rows.max()+1,cols.max()+1),int)
            block[rows,cols]=y
            blocks.append(block)
        return len(np.unique(np.hstack(blocks),axis=0))==2
    candidates=[g for g in candidates if compatible(g)]
    if not candidates:return []
    k=max(map(len,candidates))
    return sorted(g for g in candidates if len(g)==k)
def student(x,y,g,seed):
    # Source labels alone define rows of equivalent responses, up to bit reversal.
    rows=code(x[:,g]);cols=code(np.delete(x,g,axis=1))
    table=np.zeros((rows.max()+1,cols.max()+1),int)
    table[rows,cols]=y
    _,target=np.unique(table,axis=0,return_inverse=True)
    target=target.ravel()
    assert target.max()==1
    patterns=np.array(list(product([0,1],repeat=len(g))))[:,::-1]
    u=np.column_stack((2*patterns-1,np.ones(len(patterns))))
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.5,(u.shape[1],16));v=rng.normal(0,.3,17)
    for step in range(600):
        h=np.tanh(u@w);r=np.column_stack((h,np.ones(len(u))))
        d=(target-1/(1+np.exp(-r@v)))/len(u)
        w+=.6*u.T@(d[:,None]*v[:-1]*(1-h*h))
        v+=.6*r.T@d
    return w,v
def infer(x,g,w,v):
    u=np.column_stack((2*x[:,g]-1,np.ones(len(x))))
    return (np.tanh(u@w)@v[:-1]+v[-1]>0).astype(int)
def experiment(start=180000,prefix="multi"):
    z=np.array(list(product([0,1],repeat=7)))
    saved={};info=[]
    for i in range(100):
        rng=np.random.default_rng(start+i)
        rule=draw(rng,4);p=rng.permutation(7)
        event=rule[z[:,2:6]@[8,4,2,1]]
        envs=[draw(rng,3) for _ in range(3)]
        ys=[f[z[:,0]*4+z[:,1]*2+event] for f in envs]
        x=z[:,p]
        for n in (1,3):
            groups=identify(x,ys[:n])
            g=groups[0] if len(groups)==1 else None
            if g is not None:
                w,v=student(x,ys[0],g,714)
                saved[f'{i}_{n}_w']=w;saved[f'{i}_{n}_v']=v
            info.append(dict(i=i,n=n,group=g,order=p.tolist(),rule=rule.tolist(),outer=np.array(envs[:n]).tolist()))
    np.savez_compressed(HERE/(prefix+'.npz'),**saved)
    (HERE/(prefix+'.json')).write_text(json.dumps(info))
def test(prefix="multi",target_seed=83000):
    out=[]
    with np.load(HERE/(prefix+'.npz')) as weights:
        for record in json.loads((HERE/(prefix+'.json')).read_text()):
            i,n,g,p,rule=[record[k] for k in ('i','n','group','order','rule')]
            def target(x):return np.array(rule)[x[...,2:6]@[8,4,2,1]]
            match=score=correct=0
            if g is not None:
                correct=int(sorted(np.array(p)[g])==[2,3,4,5])
                w=weights[f'{i}_{n}_w'];v=weights[f'{i}_{n}_v']
                def enc(x):return infer(x.reshape(-1,7)[:,p],g,w,v).reshape(x.shape[:-1])
                grid=np.array(list(product([0,1],repeat=7)))
                labels=target(grid);rng=np.random.default_rng(target_seed+i)
                a=[rng.choice(np.flatnonzero(labels==b)) for b in (0,1)]
                bit=enc(grid[a])
                read=lambda x:abs(enc(x)[...,None]-bit).argmin(axis=-1)
                match=int(np.array_equal(read(grid),labels))
                batch=rng.integers(2,size=(64,31,7))
                def longest(v):
                    s=np.zeros(len(v),int);best=s.copy()
                    for col in v.T:
                        s=(s+1)*col;best=np.maximum(best,s)
                    return best
                score=int(np.sum(longest(read(batch))==longest(target(batch))))
            out.append([i,n,int(g is not None),correct,match,score])
    with (HERE/(prefix+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow('id environments selected correct_group exact_bit longest64'.split());writer.writerows(out)
    for n in (1,3):print(n,np.sum([r[2:] for r in out if r[1]==n],0))
if __name__=='__main__':
    experiment();test()
    experiment(280000,'replication');test('replication',283000)
