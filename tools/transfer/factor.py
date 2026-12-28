"""Learn a one-dimensional edge representation, with no labels for that representation."""
from run import *
from challenge import ids,truth
def fit(seed,x,y,order):
    rng=np.random.default_rng(seed)
    # Lossless one-hot encoding of the two assigned edge bits.
    raw=rng.normal(0,.35,4)
    w=rng.normal(0,.35,(4,16));v=np.zeros(17)
    def forward(x,e):
        u=design(np.column_stack((x[:,order[:2]],np.tanh(raw[e]))))
        h=np.tanh(u@w)
        return u,h,design(h)
    # Collapse duplicate observations but preserve their exact frequencies.
    counts=np.bincount(ids(x),minlength=16)
    labels=np.bincount(ids(x),weights=y,minlength=16)/np.maximum(counts,1)
    z=states*2-1;e=2*states[:,order[2]]+states[:,order[3]]
    for _ in range(960):
        u,h,r=forward(z,e)
        d=(labels-1/(1+np.exp(-r@v)))*counts/len(y)
        dh=d[:,None]*v[:-1]*(1-h*h)
        raw+=.18*np.bincount(e,weights=dh@w[2],minlength=4)*(1-np.tanh(raw)**2)
        w+=.18*u.T@dh
        v+=.4*r.T@d
    return (forward(z,e)[2]@v>0).astype(int),np.tanh(raw),w,v
def main():
    x,y,_=sample(901);idx=ids(x);target=truth()
    rows=[];weights={}
    for name,order in [('edges',[0,1,2,3]),('mixed',[0,2,1,3])]:
        for seed in SEEDS:
            for i in range(-1,16):
                keep=idx!=i
                pred,code,w,v=fit(seed,x[keep],y[keep],order)
                others=np.arange(16)!=i
                rows.append([name,seed,i,int(pred[i]==target[i]) if i>=0 else '',int((pred[others]==target[others]).sum()),*code])
                if i<0:
                    for key,obj in zip(('code','w','v'),(code,w,v)):weights[f'{name}_{seed}_{key}']=obj
        part=[r for r in rows if r[0]==name and r[2]>=0]
        print(name,sum(r[3] for r in part),sum(r[4] for r in part),[r[4] for r in rows if r[0]==name and r[2]<0])
    np.savez_compressed(HERE/'factor.npz',**weights)
    with (HERE/'factor.csv').open('w',newline='') as f:
        out=csv.writer(f);out.writerow('group seed withheld correct known c00 c01 c10 c11'.split());out.writerows(rows)
if __name__=='__main__':main()
