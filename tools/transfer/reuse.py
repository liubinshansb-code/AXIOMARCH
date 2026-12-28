"""Freeze the edge code. Fit a separate two-anchor nearest-centroid readout per accumulator."""
from run import *
def decode(code,m):
    # Train only on pairs 00 and 11. No labels for 01 or 10.
    anchors=code[[0,3]]
    idx=np.abs(code[:,None]-anchors).argmin(axis=1)
    examples=np.array([[s,(s+1)%m] for s in range(m)])
    return examples[:,idx]
def evaluate(codes):
    rng=np.random.default_rng(413)
    pairs=(rng.random((128,12,12))<.4).astype(int)
    a,b=pairs[::2],pairs[1::2]
    rows=[]
    for name,seed,code in codes:
        for m in (3,5):
            lut=decode(code,m)
            good=sum(int(lut[s,j]==s) for s in range(m) for j in (1,2))
            pred=np.zeros_like(a)
            for k in range(12):
                pred=lut[pred,2*a[:,:,k,None]+b[:,None,k,:]]
            correct=int((pred==(a@b)%m).all((1,2)).sum())
            rows.append([name,seed,m,good,2*m,correct])
    return rows
def main():
    codes=[]
    with np.load(HERE/'factor.npz') as f:
        for seed in SEEDS:
            z=f[f'edges_{seed}_code']
            codes.extend([('learned',seed,z),('initial',seed,np.tanh(np.random.default_rng(seed).normal(0,.35,4))),
                          ('swap01_11',seed,z[[0,3,2,1]]),('collapse',seed,np.zeros(4))])
    rows=evaluate(codes)
    for k in dict.fromkeys(r[0] for r in rows):
        sub=[r for r in rows if r[0]==k]
        print(k,sum(r[3] for r in sub),sum(r[5] for r in sub))
    with (HERE/'reuse.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('code seed modulus unseen_correct unseen_total exact64'.split());w.writerows(rows)
if __name__=='__main__':main()
