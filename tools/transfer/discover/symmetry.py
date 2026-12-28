"""Build components of essential variables invariant under (signed) transposition."""
from learner import np,code,combinations
def discover(x,y,signed=False):
    n=x.shape[1]
    if len(x)!=2**n:raise ValueError('Complete discrete source required')
    lut=np.empty(len(x));lut[code(x)]=y
    active=[j for j in range(n) if np.any(lut[code(x)^(1<<j)]!=y)]
    groups=[{j} for j in active]
    for i,j in combinations(active,2):
        z=x.copy()
        z[:,[i,j]]=z[:,[j,i]]
        if not np.array_equal(lut[code(z)],y):
            if not signed:continue
            z[:,[i,j]]=1-z[:,[i,j]]
            if not np.array_equal(lut[code(z)],y):continue
        a=next(g for g in groups if i in g)
        b=next(g for g in groups if j in g)
        if a is not b:
            a.update(b);groups.remove(b)
    return [tuple(sorted(g)) for g in groups if 1<len(g)<n]
