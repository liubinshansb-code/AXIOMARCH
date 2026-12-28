import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import sample,SEEDS,product,np,csv
from learner import fit,circuit,predict
def source(task,seed):
    rng=np.random.default_rng(seed+341)
    if task=='graph':
        x,y,_=sample(901)
        x=((x+1)/2).astype(int)
        x=np.column_stack((x,rng.integers(2,size=(len(x),2))))
    else:
        x=np.array(list(product([0,1],repeat=6)))
        t,s,a,b,c,d=x.T
        event={'asym':a&(1-b),'xor':a^b,'majority':(a+b+c>=2),'or':a|b,'negative':a&b}[task]
        y=np.where(t,s^event,s|event)
        if task=='negative':y=rng.permutation(y)
    order=rng.permutation(x.shape[1])
    return x[:,order],y,order
