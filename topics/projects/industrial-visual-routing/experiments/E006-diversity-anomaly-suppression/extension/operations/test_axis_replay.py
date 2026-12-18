"""Adversarial gate/ordering cases and paired whole-group comparisons."""
import unittest
import numpy as np
import axis_fold as af
t,ex,columns,actions=af.binding('P31')
import axis_draw as ad
from stats_bootstrap6 import product_estimates,aggregate


def part(seed):
    r=np.random.default_rng(seed)
    values=(r.integers(-50,50,(20,5))/8).astype(np.float64)
    values[:,4]=values[:,2]
    values[8,4]=np.nextafter(values[8,4],np.inf)
    return af.Product('test',r.permutation(20),9,values,af.canonical(values),
        np.array([0,0,0,1,1,1,0,0,2,2,2]),['a','b','c','d','e','e','f','g','h'],
        ['z','y','x','t','w','s','v','q','u','u','r'],{})


class AxisReplay(unittest.TestCase):
    def test_sign(self):
        x=np.array([[0.,-0.,1.,0.],[1.,1.,1.,1.]])
        np.testing.assert_array_equal(af.canonical(x).T,[[0,1,2,0],[0,0,0,0]])
        self.assertEqual(af.canonical(np.tile(x,(1,100))).dtype,np.uint16)

    def test_local(self):
        x=part(44)
        z=np.array([0.,1.,2.,-2.,0.]*4)
        mask=np.arange(20)%2==1
        levels=np.array([-np.inf,-3.,-2.,0.,.01,2.,3.,np.inf])
        cuts=np.tile(levels,4)
        line=np.repeat([0,1,3,5],len(levels))
        actions=np.array([[0,1,2],[2,0,0],[3,2,2],[4,2,2],[3,3,3],[2,4,3]])
        out=np.zeros(len(line),np.uint32)
        x.fold(z,mask,cuts,af.runs(line),actions,out)
        actual=x.recover(x.codes()[out])
        direct=[]
        for cut,i in zip(cuts,line,strict=True):
            a,b,c=actions[i]
            arm=np.where(z>=cut,np.where(mask,b,c),a)
            direct.append(x.values[np.arange(20),arm[x.seq]])
        np.testing.assert_array_equal(actual.view(np.uint64),np.stack(direct,1).view(np.uint64))
        self.assertTrue(len(x.table)<len(line))
        self.assertEqual(af.runs(np.empty(0)),[])

    def test_equivalence(self):
        x=np.array([[1,1,1,1,1,2],[7,7,7,7,7,7],[5,6,5,5,6,5]],np.uint32)
        first,slots=af.reduce_columns(x)
        np.testing.assert_array_equal(first,[0,1,5])
        np.testing.assert_array_equal(slots,[0,1,0,0,1,2])

    def test_random_stream(self):
        n=277
        parts=[part(i)for i in range(7)]
        states=ad.state_order(parts,n)
        rc,rt=ad.reset()
        direct=[]
        paired=[]
        for state,obj in zip(states,parts,strict=True):
            a=obj.values[:9]
            x=product_estimates(a,obj.values[9:],obj.y,obj.calgroups,obj.testgroups,a.max(0),n,rc,rt)
            direct.append(x)
            ans=ad.estimates(obj,obj.reps,state,False,n)
            np.testing.assert_array_equal(x.auroc.T,ans['rank'])
            np.testing.assert_array_equal(x.counts[:,:,:2].transpose(1,0,2),ans['alarms'])
            ap=ad.estimates(obj,obj.reps[[3,1,1,4]],state,True,n)
            np.testing.assert_array_equal(x.ap.T[[3,1,1,4]],ap['rank'])
            paired.append(ans)
        ref=aggregate(direct)
        for val,k in zip(ad.gather(paired,np.tile(np.arange(5),(len(parts),1)),False),
                    ('micro_tp','fp','auroc'),strict=True):
            np.testing.assert_array_equal(val,ref[k].T)

    def test_reference_envelope(self):
        labels=('AP192','DINO192','PC_MAP_1','PC_MAP_5')
        ref=(np.array([[1]*9,[2]*9,[1]*9,[1]*9]),np.array([[4]*9,[3]*9,[5]*9,[4]*9]),
             np.array([[.5]*9,[.6]*9,[.4]*9,[.8]*9]))
        u=(np.array([[3,2,2,3,3,3,3,1,3]]),np.array([[3,4,4,3,4,3,3,3,3]]),
           np.array([[.8,.8,.8,.7,.8,.8,.8,.8,.8]]))
        v,each,packed=ad.compare_all(u,ref,labels)
        np.testing.assert_array_equal(v[0,:7],[3,7,7,5,5,7,1])
        np.testing.assert_array_equal(np.unpackbits(packed[0]),[0,0,0,0,1,1,0,1])
        self.assertEqual(v[0,-1],each.min())
        w,_,_=ad.compare_all((np.array([[1,.6,.6,.7,.7,.8,.8,.9,.9]]),),(ref[-1],),labels)
        self.assertEqual(w[0,0],2)

    def test_omissions(self):
        rng=np.random.default_rng(73)
        a=rng.random((7,15,14))
        b=rng.random((7,24,14))
        x=b[:,:,[0,1,7]]
        keep=x.sum(0)-x
        ref=np.column_stack([keep[:,:,0].max(1),keep[:,:,1].min(1),keep[:,:,2].max(1)/6])
        v=ad.minimum(a,ref)
        brute=[]
        for i in range(7):
            u=np.delete(a,i,axis=0)
            brute.append(np.column_stack((u[:,:,0].sum(0)-ref[i,0],ref[i,1]-u[:,:,1].sum(0),
                                          u[:,:,7].mean(0)-ref[i,2])))
        np.testing.assert_allclose(v,np.min(brute,0),rtol=0,atol=2.e-15)


if __name__=='__main__':
    unittest.main()
