"""Exhaustive audit of all three-input events that depend on all three bits."""
from bench import *
from symmetry import discover
from learner import essential
def main():
    x=np.array(list(product([0,1],repeat=6)))
    t,s,a,b,c,d=x.T
    rows=[]
    for number in range(256):
        event=(number>>(4*a+2*b+c))&1
        if not essential(x,(2,3,4),event):continue
        y=np.where(t,s^event,s|event)
        p=np.random.default_rng(907+number).permutation(6)
        z=x[:,p]
        groups=discover(z,y,True)
        available=any(sorted(p[list(g)])==[2,3,4] for g in groups)
        found=fit(z,y,714,quadratic=True,groups=groups)
        exact=found is not None and sorted(p[list(found[0])])==[2,3,4]
        transfer=False
        if found is not None:
            bits=predict(z,found[1])
            transfer=bool(np.all(bits==event) or np.all(bits!=event))
        options=circuit(z,y)
        correct=lambda g:sorted(p[list(g)])==[2,3,4]
        possible=any(correct(g) for g in options)
        shortest=min(map(len,options))
        smallest=[g for g in options if len(g)==shortest]
        unique=len(smallest)==1 and correct(smallest[0])
        full=fit(z,y,714,quadratic=True)
        recovered=full is not None and correct(full[0])
        actual=[g for g in options if correct(g)]
        forced=fit(z,y,714,quadratic=True,groups=actual)
        # Exploratory: require at least one active input outside the module.
        active={i for i in range(6) if essential(z,(i,),y)}
        proper=[g for g in options if set(g)<active]
        width=max(map(len,proper))
        largest=[g for g in proper if len(g)==width]
        identifiable=len(largest)==1 and correct(largest[0])
        # Do not backfill from smaller modules after a failed fit.
        chosen=fit(z,y,714,quadratic=True,groups=largest)
        match=False
        if chosen is not None:
            codebit=predict(z,chosen[1])
            match=bool(np.all(codebit==event) or np.all(codebit!=event))
        rows.append([number,int(available),int(exact),int(transfer),int(possible),int(unique),int(recovered),int(forced is not None),int(identifiable),int(match)])
    with (HERE/'stress.csv').open('w',newline='') as f:
        out=csv.writer(f);out.writerow(['truth_id','proposed','selected','matches_up_to_inversion','circuit_possible','unique_shortest','enumerated','given_group','unique_largest_proper','largest_match']);out.writerows(rows)
    print(len(rows),np.sum(np.array(rows)[:,1:],axis=0))
if __name__=='__main__':main()
