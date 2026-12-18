import unittest
from collections import defaultdict
from itertools import product
import numpy as np
import assess_static as p
import static_mechanism as s


class Checks(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(p.ARMS),231)
        self.assertEqual(p.ARMS[:64],p.ALL)
        self.assertEqual(p.ARMS[-12:],p.NEW)
        self.assertEqual(len(set(s.ENDPOINTS)),23)
        for ds in p.DS:
            self.assertEqual(len(set(p.parents(ds))),4)

    def test_pairs(self):
        families=p.families()
        self.assertEqual(len(families['AP192']),12)
        pairs=[(a,b) for v in families.values() for a,b in v]
        self.assertTrue(all(a in p.ARMS and b in p.ARMS and a!=b for a,b in pairs))
        self.assertEqual(len(pairs),len(set(pairs)))
        self.assertEqual(len(pairs),156)

    def test_interactions(self):
        for k,data in p.terms():
            self.assertEqual(len({a for a,w in data}),4)
            self.assertEqual([w for a,w in data],[1,-1,-1,1])
            self.assertEqual(sum(x*w for (_,w),x in zip(data,[7.,3.,5.,1.])),0.)
        self.assertEqual(p.terms()[1][1][2][0],p.ON)
        self.assertEqual(p.terms()[1][1][3][0],p.BASE)

    def test_transfers(self):
        a,b=p.NEW[:2]
        cuts=dict(c={x:0. for x in p.ARMS})
        q=[dict(category='c',gold=i<4,micro=i<3,texture='high' if i==4 else 'low') for i in range(7)]
        s0=np.zeros((len(q),len(p.ARMS)))
        s0[[0,1,3,4],p.ARMS.index(a)]=1.
        s0[[1,2,3,5],p.ARMS.index(b)]=1.
        r,=p.transitions('VisA',q,s0,cuts,{'g':[(a,b)]})
        for name,vals in (('micro_tp',[1,1,1,0]),('tp',[1,1,2,0]),('fp',[1,1,0,1]),
                          ('high_texture_fp',[1,0,0,0])):
            self.assertEqual([r[name+'_'+k] for k in ('plus','minus','shared','neither')],vals)

    def test_mechanism(self):
        n=len(s.ENDPOINTS)
        orders=np.tile(np.arange(192),(n,1))
        orders[1]=orders[1,::-1]
        orders[2]+=192
        maps=np.tile(-np.arange(576),(len(s.FIELDS),1))
        v=s.evidence(orders,maps,dict(target=([0,32,200],[1.,2.,1.])))
        self.assertEqual(v['first'][:3].tolist(),[193,1,1])
        self.assertEqual(v['area'][0].tolist(),[.25,.75,.75])
        self.assertEqual(v['area'][1].tolist(),[0.,0.,.75])
        self.assertEqual(v['area'][2].tolist(),[.25,.25,.25])
        self.assertTrue(v['peak'].all())

    def test_summary(self):
        n=len(s.ENDPOINTS)
        orders=np.tile(np.arange(192),(n,1))
        orders[1,0]=211
        maps=np.ones((len(s.FIELDS),576))
        r=s.evidence(orders,maps,dict(target=([0,1],[1.,3.])))
        flags=np.zeros((3,len(p.ARMS)),bool)
        flags[0,p.ARMS.index('AP192')]=True
        flags[2,p.ARMS.index('AN')]=True
        out=s.detail([r]*3,flags,[True,True,False],'KSDD2')
        key={(v['scope'],v['arm'],v['budget']):v for v in out['coverage']}
        self.assertEqual(len(key),n*6)
        self.assertEqual(key['positive','AP192',32]['retained_but_missed_at192'],2)
        self.assertEqual(key['positive','AN',192]['loss_less_at192'],1)
        self.assertEqual(key['positive','AN',192]['gain_less_at192'],1)
        self.assertEqual(key['micro','AN',32]['gain_less_at192'],0)
        self.assertTrue(all(v['cell_auroc']==.5 for v in out['localization']))


if __name__=='__main__':
    unittest.main()
