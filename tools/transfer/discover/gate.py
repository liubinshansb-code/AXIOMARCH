"""Single learned partition per task and seed. No candidate subsets or symbolic filter."""
from bench import *
from learner import prepare
import torch as T
import json
T.set_num_threads(1)
def train():
    rows=[];xx=[];yy=[]
    for task in ('graph','or','majority','xor','asym','negative'):
        for seed in SEEDS:
            x,y,p=source(task,seed)
            z,t=prepare(x,y)
            rows.append(dict(task=task,seed=seed,model='gate',order=p.tolist()))
            xx.append(z);yy.append(t)
    x=T.tensor(np.array(xx)*2-1,dtype=T.float32)
    y=T.tensor(np.array(yy),dtype=T.float32)
    n=len(rows)
    def param(shape,scale):
        vals=[T.randn(shape,generator=T.Generator().manual_seed(r['seed']+len(params)*1000)) for r in rows]
        q=T.nn.Parameter(T.stack(vals)*scale);params.append(q);return q
    params=[]
    logits=param((6,),.3)
    weights=param((22,),.22)
    hidden=param((8,24),.4)
    output=param((24,1),.3)
    opt=T.optim.Adam(params,lr=.025)
    i,j=T.triu_indices(6,6,1)
    def forward(g,hard=False):
        a=x*g[:,None,:]
        one=T.ones_like(a[:,:,:1])
        features=T.cat([a,a[:,:,i]*a[:,:,j],one],2)
        h=T.tanh((features*weights[:,None,:]).sum(2,keepdim=True))
        code=T.sign(h) if hard else h
        u=T.cat([x-a,code,one],2)
        pred=(T.tanh(u@hidden)@output).squeeze(2)
        return pred,h
    for step in range(1200):
        g=T.sigmoid(logits*(1+4*step/1200))
        pred,h=forward(g)
        loss=T.nn.functional.binary_cross_entropy_with_logits(pred,y,reduction='none').mean(1)
        # Penalize trivial routing, encourage discrete gates and a compact intermediate bit.
        loss=loss+.1*(2-g.sum(1)).relu().square()+.02*g.sum(1)+.04*(g*(1-g)).sum(1)
        loss=loss+.02*(1-h.square()).mean((1,2))+.01*h.mean((1,2)).square()
        opt.zero_grad();loss.sum().backward();opt.step()
    with T.no_grad():
        g=(logits>0).float()
        mask=T.cat([g,g[:,i]*g[:,j],T.ones(n,1)],1)
        pred,_=forward(g,True)
        for k,r in enumerate(rows):
            r.update(subset=T.where(g[k]>0)[0].tolist(),weights=(weights[k]*mask[k]).tolist(),
                     source_correct=int(((pred[k]>0)==y[k]).sum()))
    (HERE/'gate.json').write_text(json.dumps(rows,indent=1))
if __name__=='__main__':train()
