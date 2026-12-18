"""Exercise all transitions and independent checks of attribution and resampling."""
from itertools import product
import sys
import unittest

import numpy as np

from common6 import digest, require
import grid as g
from prepare import inputs
import effects as e
from resample import evaluate, METRICS, RAW
from statistics6 import _prepare, calibrate
from development import metrics


def example(n=34):
    rng=np.random.default_rng(7)
    data=np.round(rng.normal(size=(n,len(g.COMBINED))),2)
    state=np.column_stack((rng.integers(2,size=n),
               rng.choice(g.risk.COLUMNS,size=(n,4)))).astype('<i2')
    return data,state


def test_data():
    x,c=example(64)
    cal=[dict(id=f'cal_{i:03}',group_id=f'cc{i:03}',gold=0,category='u') for i in range(28)]
    query=[dict(id=f'test_{i:03}',group_id=f'zz{i:03}',gold=int(i%2==1),micro=int(i%4==1),category='u')
           for i in range(36)]
    scores=g.gather(x,c)
    return cal,query,scores[:28],scores[28:],c[28:]


class Tests(unittest.TestCase):
    def test_directed_inventory_and_activation(self):
        self.assertEqual(len(set(g.ARMS)),9087)
        self.assertEqual(len(g.PATHS),8864)
        self.assertEqual(len(g.CROSS),90*89)
        for coord,a in g.CELLS.items():
            for other,b in g.CELLS.items():
                if a==b:
                    self.assertEqual(g.neighboring(a,b),[])
                    continue
                v=g.PROBES[g.NAMES[a,b]]
                labels=v['changes'].split('+')
                self.assertEqual(len(labels),len(set(labels)))
                self.assertEqual('activation' in labels,(coord[3]=='off')!=(other[3]=='off'))
                if 'activation' in labels:
                    self.assertFalse({'beta','C'}&set(labels))

    def test_literal_lookup(self):
        x,c=example(5)
        z=g.gather(x,c)
        for i,s in enumerate(c):
            row=dict(zip(g.COMBINED,x[i]))
            row[g.LOW],row[g.HIGH]=x[i,s[1:3]]
            expected=[row[v['high' if s[0] else 'low']] for v in g.PROBES.values()]
            np.testing.assert_array_equal(z[i,len(g.CONTROLS):],expected)
            np.testing.assert_array_equal(z[i,g.TABLE],
                np.broadcast_to([row[a] for a in g.GRID],(90,90)) if s[0] else
                np.broadcast_to([[row[a]] for a in g.GRID],(90,90)))
        c[0,1]=0
        with self.assertRaises(Exception):
            g.gather(x,c)

    def test_reference_only(self):
        gen=np.random.default_rng(720)
        normal=gen.random((12,4,576))
        resp=gen.normal(size=(12,20))
        x=gen.random((7,4,576))
        state,z=g.gate(x,normal,resp)
        both=np.concatenate([normal,x])
        m=both[:,1:].max(2)
        def score(v):
            a=np.median(v[:12],axis=0)
            return (v-a)/np.median(abs(v[:12]-a),axis=0)
        ref=score(score(m).mean(1))[12:]/1.4826
        np.testing.assert_allclose(z,ref,rtol=1.e-13,atol=1.e-13)
        np.testing.assert_array_equal(state[:,0],ref>=2.)
        v=resp.mean(0)+.5*resp.std(0)
        np.testing.assert_array_equal(state[:,1],np.repeat(g.risk.COLUMNS[v.argmin()],7))
        np.testing.assert_array_equal(state[:,2],np.repeat(g.risk.COLUMNS[v.argmax()],7))
        np.testing.assert_array_equal(g.gate(x[4:6],normal,resp)[0],state[4:6])
        np.testing.assert_array_equal(g.gate(x[::-1],normal,resp)[1],z[::-1])

    def test_additive_and_interacting(self):
        vals=np.zeros((2,len(g.ARMS)))
        for i,a in enumerate(g.GRID):
            for b in g.GRID:
                d,x,l,p,c=g.COORD[b]
                col=e.INDEX[g.NAMES[a,b] if a!=b else a]
                vals[:,col]=i+13*(d=='res')+3*(x=='mid')+l+2*(p=='fixed')+7*(c=='rank')
                vals[1,col]+=4*((d=='res') and (x=='mid'))
        out=e.interaction_dense(vals,e.ADDITIVITY)
        np.testing.assert_array_equal(out[0],0.)
        for i,(end,base,_) in enumerate(e.ADDITIVITY):
            a=g.COORD[g.ARMS[base]]
            b=g.COORD[g.PROBES[g.ARMS[end]]['high']]
            self.assertEqual(out[1,i],4*((b[0]=='res')-(a[0]=='res'))*((b[1]=='mid')-(a[1]=='mid')))

    def test_slice_equals_joint(self):
        ca,te,s,t,gate=test_data()
        arms=g.ARMS[:48]
        s,t=s[:,:48],t[:,:48]
        cc=calibrate('KSDD2',ca,s,arm_ids=arms)
        args=_prepare('KSDD2','cal',ca,s,arms,None),_prepare('KSDD2','test',te,t,arms,None),cc.cuts
        whole=evaluate(*args,0,48,17)
        parts=[evaluate(*args,i,j,17) for i,j in ((0,11),(11,32),(32,48))]
        for i in (0,1):
            np.testing.assert_array_equal(whole[i],np.concatenate([v[i] for v in parts],axis=2))

    def test_joint_and_rank_partition(self):
        ca,te,s,t,gate=test_data()
        cc=calibrate('KSDD2',ca,s,arm_ids=g.ARMS)
        args=_prepare('KSDD2','cal',ca,s,g.ARMS,None),_prepare('KSDD2','test',te,t,g.ARMS,None),cc.cuts
        v,parts=evaluate(*args,0,len(g.ARMS),3)
        est=dict(zip(METRICS,v))
        vals=dict(zip(RAW,parts.swapaxes(0,1)))
        rows,_=e.observed('KSDD2',te,t,cc,est,vals,['u'])
        stats=e.partition('KSDD2',te,t,gate,est['auroc'][0])
        self.assertEqual(len(e.contexts('KSDD2',est)),7*465)
        self.assertEqual(len(stats),len(g.ARMS))
        y=np.array([r['gold'] for r in te])
        pos,neg=np.flatnonzero(y),np.flatnonzero(~y.astype(bool))
        for j in [0,57,110,219,222,223,499,3800,8110,8929,9086]:
            roc,ap=metrics(y,t[:,j])
            self.assertAlmostEqual(roc,rows[j]['auroc'])
            self.assertAlmostEqual(ap,rows[j]['ap'])
            raw=dict(low=0.,high=0.,cross=0.)
            for h,k in product(pos,neg):
                z='cross' if gate[h,0]!=gate[k,0] else ('high' if gate[h,0] else 'low')
                raw[z]+=(float(t[h,j]>t[k,j])+.5*float(t[h,j]==t[k,j]))/(len(pos)*len(neg))
            for key,score in raw.items():
                self.assertAlmostEqual(stats[j][key],score,12)

    def test_max_radius(self):
        values=np.random.default_rng(42).normal(size=(301,27))
        row,nums=e.quantity('KSDD2','check','ap',values)
        z=sorted(max(abs(a-b) for a,b in zip(x,values[0])) for x in values[1:])
        expect=.95*z[284]+.05*z[285]
        self.assertAlmostEqual(expect,row['radius'])
        np.testing.assert_allclose(nums[:,0]+expect,nums[:,4])


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    require(result.wasSuccessful() and result.testsRun==7,'conditional design tests')
    print('verified',digest(dict(sources=inputs(),grid=g.inventory())))
