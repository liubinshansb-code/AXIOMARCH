from run import *
from challenge import truth
import unittest
def records(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f))

class Checks(unittest.TestCase):
    def test_reuse(self):
        from reuse import decode
        with np.load(HERE/'factor.npz') as f:
            for seed in SEEDS:
                z=f[f'edges_{seed}_code']
                for m in (3,5):
                    lut=decode(z,m)
                    for s in range(m):
                        np.testing.assert_array_equal(lut[s],[s,s,s,(s+1)%m])
        self.assertEqual(len(records('reuse.csv')),40)
    def test_graph(self):
        lut=truth().reshape(2,2,2,2)
        for family,i,mats in suites():
            target=np.linalg.multi_dot(mats)
            for t in (0,1):
                np.testing.assert_array_equal(fold(mats,t,lut),target%2 if t else target>0)
    def test_weights(self):
        with np.load(HERE/'weights.npz') as f:
            for row in records('scores.csv'):
                k=row['model']+'_'+row['seed']
                pred=table(f[k+'_w'],f[k+'_v']).ravel()
                self.assertEqual(int(row['states16']),sum(pred==truth()))
    def test_factor(self):
        with np.load(HERE/'factor.npz') as f:
            for row in records('factor.csv'):
                if row['withheld']!='-1':continue
                k=row['group']+'_'+row['seed']
                t,s,a,b=states.T if row['group']=='edges' else states[:,[0,2,1,3]].T
                x=design(np.column_stack((2*t-1,2*s-1,f[k+'_code'][2*a+b])))
                pred=design(np.tanh(x@f[k+'_w']))@f[k+'_v']>0
                self.assertEqual(sum(pred==truth()),int(row['known']))
    def test_holdout(self):
        for file in ('heldout.csv','factor.csv'):
            rows=records(file)
            for name in set(r.get('kind',r.get('group')) for r in rows):
                for seed in SEEDS:
                    group=[r for r in rows if r.get('kind',r.get('group'))==name and int(r['seed'])==seed]
                    self.assertEqual({int(r['state'],2) if 'state' in r else int(r['withheld']) for r in group},set(range(16)) | ({-1} if file=='factor.csv' else set()))
if __name__=='__main__':unittest.main()
