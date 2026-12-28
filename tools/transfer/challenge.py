from run import *
def ids(x):return ((x+1)/2).astype(int)@np.array([8,4,2,1])
def truth():
    return np.array([int((s+a*b)%2 if t else (s or a*b)) for t,s,a,b in states])
def probe(w,x,y):
    # Identical linear ridge probe for every representation, including random.
    h=design(np.tanh(design(x)@w))
    return np.linalg.solve(h.T@h+.001*np.eye(h.shape[1]),h.T@(2*y-1))
def main():
    x,y,_=sample(901);idx=ids(x);target=truth()
    results=[];probes=[]
    for seed in SEEDS:
        for kind in ('frozen','oja','feedback','backprop'):
            w,v=train(seed,kind,x,y)
            p=probe(w,x,y)
            probes.append([kind,seed,int((table(w,p).ravel()==target).sum())])
            for i in range(16):
                keep=idx!=i
                w,v=train(seed,kind,x[keep],y[keep])
                pred=table(w,v).ravel()
                known=np.arange(16)!=i
                results.append([kind,seed,''.join(map(str,states[i])),int(target[i]),int(pred[i]),int((pred[known]==target[known]).sum())])
    for name,header,rows in [('heldout','kind seed state truth prediction known15',results),('probe','kind seed correct16',probes)]:
        with (HERE/(name+'.csv')).open('w',newline='') as f:
            out=csv.writer(f);out.writerow(header.split());out.writerows(rows)
    for k in ('frozen','oja','feedback','backprop'):
        rows=[r for r in results if r[0]==k]
        print(k,'unseen',sum(r[3]==r[4] for r in rows),'known',sum(r[5] for r in rows),'probe',[r[2] for r in probes if r[0]==k])
if __name__=='__main__':main()
