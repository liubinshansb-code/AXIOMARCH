"""Development trace observer for 1.0 checkpoints. Run as a standalone process."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from system import ROOT, checked, unique, digest, dump, np
import evaluation as ev
from ranker import encode

class Observer(ev.Solver):
    def rankbatch(self,pending,g):
        values=super().rankbatch(pending,g)
        if self.kind!='local' or self.model['out'] is not self.target:
            return values
        m=self.model
        x=np.asarray([ev.phi(h,g,c) for h,c,_ in pending])
        z=(x-ev.phi(g,g,1))/m['scale']
        a=encode(z,m['input'],m['gain'],m['lateral'])
        terms=a*m['out']
        base=x[:,0]+8*x[:,1]+3*x[:,2]
        np.testing.assert_allclose(values,base-12*np.tanh(terms.sum(1)),atol=1e-6)
        rows=[]
        for i,(h,c,index) in enumerate(pending):
            top=np.argsort(-abs(terms[i]))[:5]
            rows.append(dict(goal=' '.join(h),queue_id=index,base=float(base[i]),
                priority=float(values[i]),logit=float(terms[i].sum()),
                top=[[int(j),float(a[i,j]),float(terms[i,j])] for j in top]))
        self.batches.append(dict(step=len(self.order),candidates=rows))
        return values

    def dual(self,g,budget,width):
        if self.kind=='local' and Observer.target is None:
            Observer.target=self.model['out']
        self.batches=[]
        r=super().dual(g,budget,width)
        if self.kind=='007M' or (self.kind=='local' and self.model['out'] is self.target):
            self.records.append(dict(statement=r['statement'],kind=self.kind,
                expanded=[' '.join(h) for h in self.order],batches=self.batches,
                solved=bool(r['proof'])))
        return r
