"""Independent tests for the predeclared contrast signs and denominators."""
import unittest

import numpy as np

import site_assess as s


class Assessment(unittest.TestCase):
    def test_design(self):
        groups=s.comparisons()
        self.assertEqual({k:len(v) for k,v in groups.items()},
                         dict(AP192=56,placebo=14,tail=14,random=14,insert=28))
        self.assertEqual(len(set(p for rows in groups.values() for p in rows)),126)
        for group,pairs in groups.items():
            for a,b in pairs:
                self.assertIn(a,s.NEW)
                _,k,r,v=a.split('_')
                if group=='AP192':
                    self.assertEqual(b,group)
                elif group=='insert':
                    self.assertEqual(v,'signal')
                    self.assertEqual(b,f'SITE_{k}_{r}_ap')
                else:
                    self.assertEqual(r,'critical')
                    self.assertEqual(b,f'SITE_{k}_{group}_{v}')

    def test_interaction(self):
        terms=s.contrasts()
        self.assertEqual(len(terms),21)
        index=list(s.ARMS)
        factors=[]
        for name,pairs in terms:
            contrast=np.zeros(len(index))
            for a,w in pairs:
                contrast[index.index(a)]+=w
            self.assertEqual(contrast.sum(),0.)
            self.assertEqual((contrast!=0).sum(),4)
            k=int(name.split('_')[-1])
            arm=f'SITE_{k}_critical_signal'
            self.assertEqual(contrast[index.index(arm)],1)
            factors.append(contrast)
        self.assertEqual(np.linalg.matrix_rank(factors),21)

    def test_paired_arithmetic(self):
        q=[dict(gold=i%2==0,category='ab'[i//8],micro=i%4==0,
                texture='high' if i%3==0 else 'low') for i in range(16)]
        gen=np.random.default_rng(8)
        x=gen.integers(-3,4,size=(16,len(s.ARMS))).astype(float)
        cuts={cat:{arm:k for arm in s.ARMS} for cat,k in zip('ab',[0,1])}
        data={'switches':list(s.switch_counts('X',q,x,cuts))}
        cal=np.array([0]*8+[1]*8)
        within=x>cal[:,None]
        est={k:gen.random((201,len(s.ARMS))) for k in s.rs.METRICS}
        for k,include in [('micro_tp',np.arange(16)%4==0),
                          ('tp',np.arange(16)%2==0),('fp',np.arange(16)%2==1)]:
            est[k][0]=within[include].sum(0)
        data['quality']=[dict(arm=a,**{k:b[0,j] for k,b in est.items()})
                         for j,a in enumerate(s.ARMS)]
        data['paired']=list(s.rs.comparisons('X',s.ARMS,est,s.comparisons()))
        data['interactions']=list(s.rs.higher_order('X',s.ARMS,est,s.contrasts(),'remove_by_insert'))
        s.check_tables(data)
        for row in data['switches']:
            a,b=map(s.ARMS.index,[row['arm'],row['reference']])
            for cat,keep in [('micro_tp',range(0,16,4)),('tp',range(0,16,2)),
                             ('fp',range(1,16,2)),('high_texture_fp',[3,9,15])]:
                for tag,xy in [('plus',(1,0)),('minus',(0,1)),('both',(1,1)),('neither',(0,0))]:
                    n=sum((within[j,a],within[j,b])==xy for j in keep)
                    self.assertEqual(row[cat+'_'+tag],n)
        data['paired'][2]['delta']+=1
        with self.assertRaisesRegex(ValueError,'point response difference'):
            s.check_tables(data)


if __name__=='__main__':
    unittest.main()
