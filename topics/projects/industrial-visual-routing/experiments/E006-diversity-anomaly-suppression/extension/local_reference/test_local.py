"""Operator and end-to-end CPU checks before exposing the P6 calibration split."""
import unittest
from unittest.mock import patch

import numpy as np

from common6 import ALL
from statistics6 import _prepare, calibrate
import choice as c
from profiles import descriptor, retrieval, regress, risk
import assess_local as assess
from assess_local import rs


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen=np.random.default_rng(123)
        cls.x=gen.random((7,4,576),dtype=np.float32)
        cls.ref=gen.random((16,4,576),dtype=np.float32)
        cls.y=gen.normal(size=(16,20))
        cls.z=c.references(risk.signals(cls.x,cls.ref),16)
        cls.near=dict(retrieval(cls.x,cls.ref))
        cls.picked,cls.shift,cls.context=c.assign(cls.z,cls.y,cls.near)

    def test_global_agrees_with_original(self):
        orders,_,bias=risk.route(self.x,self.ref,self.y)
        for a,b in c.REPLAY.items():
            np.testing.assert_array_equal(self.picked[:,c.PATHS.index(a)],orders[:,risk.PATHS.index(b)])
            np.testing.assert_array_equal(self.shift[:,c.PATHS.index(a)],bias[:,risk.PATHS.index(b)])

    def test_query_independence(self):
        idx=np.array([5,0,2,4])
        chosen,shift,extra,ids=c.route(self.x[idx],self.ref,self.y)
        np.testing.assert_array_equal(chosen,self.picked[idx])
        np.testing.assert_array_equal(shift,self.shift[idx])
        np.testing.assert_allclose(extra[:,0],self.context[idx],rtol=0,atol=1.e-14)
        for j,field in enumerate(c.DESCRIPTION):
            np.testing.assert_array_equal(ids[:,j],self.near[field][idx])

    def test_neighbor_search_and_moments(self):
        for key,x in descriptor(self.x,self.ref).items():
            for i,v in enumerate(x[len(self.ref):]):
                ranking=sorted(range(len(self.ref)),key=lambda j:float((x[j]-v)@(x[j]-v)))
                np.testing.assert_array_equal(self.near[key][i],ranking[:12])
        for key,k,g,mu,sd in regress(self.x,self.ref,self.y):
            if key=='global':
                np.testing.assert_allclose(mu[0],self.y.mean(0))
            else:
                chosen=self.near[key][1,:k]
                w=np.full(len(self.y),g/len(self.y))
                w[chosen]+=(1.-g)/k
                ref=np.average(self.y,axis=0,weights=w)
                np.testing.assert_allclose(mu[1],ref,rtol=1.e-13,atol=1.e-13)
                np.testing.assert_allclose(sd[1]**2,np.average((self.y-ref)**2,axis=0,weights=w),
                                           rtol=1.e-13,atol=1.e-13)

    def test_local_target_brute_force(self):
        mu=self.y.mean(0)
        sd=self.y.std(0)
        for a,config in c.PROBES.items():
            i=2
            keys=self.near[config['feature']][i,:config['k']]
            delta=self.y[keys].mean(0)-mu
            u=delta.mean()
            r=delta-u
            options=[j for j,v in enumerate(c.FORMULA) if v in c.MENUS[config['menu']]]
            profile=mu+config['c']*sd
            z=config['signal']
            weight=.5 if z=='constant' else .5+(self.z[z][i]-config['threshold'])/config['width']
            if config['clip']:
                weight=min(1.,max(0.,weight))
            target=(1.-weight)*min(profile[options])+weight*max(profile[options])
            j=min(options,key=lambda col:abs(profile[col]+config['alpha']*u+config['gamma']*r[col]-target))
            self.assertEqual(c.HOST[j],self.picked[i,c.PATHS.index(a)])
        chosen=self.near['quantiles'][:,:6]
        background,relative=c.normal_terms(self.y,chosen)
        np.testing.assert_allclose(relative.mean(1),0.,atol=1.e-14)
        np.testing.assert_allclose(background+relative+mu,self.y[chosen].mean(1),atol=1.e-14)

    def test_ties_and_invalid_rows(self):
        identical=np.ones_like(self.y)
        x,b,_=c.assign(self.z,identical,self.near)
        for j,v in enumerate(c.PROBES.values()):
            self.assertTrue(np.all(x[:,j]==next(i for i,a in enumerate(ALL)
                                                if a in c.MENUS[v['menu']])))
        np.testing.assert_array_equal(b,0.)
        near={**self.near,'tail':np.zeros_like(self.near['tail'])}
        with self.assertRaises(Exception):
            c.assign(self.z,identical,near)

    def test_entry_and_offset(self):
        old=np.random.default_rng(49).normal(size=(len(self.x),len(ALL)))
        scores=c.gather(old,self.picked,self.shift)
        n=len(ALL)
        w=len(c.PATHS)
        independent=np.asarray([[old[i,j] for j in s] for i,s in enumerate(self.picked)])
        np.testing.assert_array_equal(scores[:,n:n+w],independent)
        np.testing.assert_array_equal(scores[:,n+w:n+2*w],old[:,[ALL.index('AP192')]]+self.shift)
        np.testing.assert_array_equal(scores[:,n+2*w:],independent-self.shift)

    def test_statistics_and_all_directions(self):
        gen=np.random.default_rng(182)
        specs=c.ARM_IDS
        nc,nt=25,20
        q=[dict(category='u',id=f'x{i}',group_id=f'g{i}',gold=int(i>=nc and i%2==0),
               micro=int(i>=nc and i%4==0),target=([1,27],[.1,.3])) for i in range(nc+nt)]
        idx=np.arange(len(q))%len(self.x)
        scores=c.gather(gen.normal(size=(len(q),len(ALL))),self.picked[idx],self.shift[idx])
        cutoff=calibrate('KSDD2',q[:nc],scores[:nc],arm_ids=specs)
        cal=_prepare('KSDD2','cal',q[:nc],scores[:nc],specs,None)
        test=_prepare('KSDD2','test',q[nc:],scores[nc:],specs,None)
        fits=[rs.evaluate(cal,test,cutoff.cuts,a,b,4) for a,b in rs.pieces(len(specs))]
        joint,products=rs.evaluate(cal,test,cutoff.cuts,0,len(specs),4)
        for axis,target in ((0,joint),(1,products)):
            np.testing.assert_array_equal(np.concatenate([r[axis] for r in fits],axis=2),target)
        v=dict(zip(rs.METRICS,joint))
        u=dict(zip(rs.RAW,products.swapaxes(0,1)))
        orders=gen.random((nt,len(assess.ORDERS),576)).argsort(axis=2)[:,:,:192]
        extra=dict(choices=self.picked[idx[nc:]],shift=self.shift[idx[nc:]],features=self.context[idx[nc:],None])
        with patch.object(assess,'open_column',return_value=orders),patch.object(rs,'parent_check'):
            results=assess.report('KSDD2',None,cutoff,q[nc:],scores[nc:],extra,v,u,['u'])
        self.assertEqual(len(results['coverage']),len(c.PATHS))
        self.assertEqual(len(results['quality']),len(c.ARM_IDS))
        self.assertEqual(len(results['intervals']),sum(map(len,assess.families().values()))*6)
        self.assertEqual(len(results['interactions']),120*6)
        self.assertEqual(len(results['average']),8*6)
        self.assertEqual(len(results['partition']),len(c.PATHS))


if __name__=='__main__':
    unittest.main()
