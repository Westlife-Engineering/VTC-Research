import unittest
from PIL import Image
import numpy as np

import appearance
import assess_model as assessor
import model_routes as m
import prediction as fit
import summary_fields as sf


class CheckInterpolation(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(103)

    def test_pixel_geometry(self):
        rgb=np.zeros((672,672,3),np.uint8)
        rgb[28:56,84:112,0]=255
        v=appearance.describe(Image.fromarray(rgb))
        self.assertEqual(np.flatnonzero(v[:,0]).tolist(),[27])
        self.assertEqual(v[27,0],1.)
        self.assertTrue(np.all(v[:,1:3]==0))

    def test_mask(self):
        ids=np.arange(192)[None,None,:]
        mask=sf.mask_of(ids)
        shape,blocks,order=sf.local(mask)
        self.assertEqual(blocks.sum(),192)
        np.testing.assert_array_equal(order,ids)
        self.assertEqual(shape[0,0,1],0.)
        bad=ids.copy()
        bad[0,0,-1]=0
        with self.assertRaises(ValueError):
            sf.mask_of(bad)

    def test_order_invariance(self):
        ids=self.rng.random((3,4,576)).argsort(-1)[:,:,:192]
        field=self.rng.random((3,4,576))
        img=self.rng.random((3,576,len(appearance.DIM)))
        x=sf.compute(field,img,ids)
        y=sf.compute(field,img,ids[:,:,::-1])
        for a,b in zip(x,y):
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])

    def test_center(self):
        x=self.rng.normal(size=(30,9,13))
        z=fit.standardized(x,19,True)
        np.testing.assert_allclose(z[:19].mean(0),0.,atol=1.e-14)
        np.testing.assert_allclose(z.mean(1),0.,atol=1.e-14)
        u=self.rng.normal(size=(30,1,13))
        v=self.rng.normal(size=(1,9,13))
        np.testing.assert_allclose(z,fit.standardized(x+u+v,19,True),atol=1.e-14)
        np.testing.assert_allclose(z[:24],fit.standardized(x[:24],19,True),atol=1.e-14)

    def test_interpolation(self):
        for d in (7,40):
            x=self.rng.normal(size=(33,d))
            y=self.rng.random(21)
            actual=fit.cross_moment(x,y,1.25)
            ext=np.row_stack((x[:len(y)],np.sqrt(1.25)*np.eye(d)))
            rhs=np.r_[y,np.zeros(d)]
            pred=x[len(y):]@np.linalg.lstsq(ext,rhs,rcond=None)[0]
            np.testing.assert_allclose(actual,pred,rtol=1.e-12,atol=1.e-12)

    def test_no_query_fitting(self):
        y=self.rng.normal(size=(19,20))
        fields=self.rng.random((30,20,11))
        labels=(('shape',1.),)
        result=dict(fit.estimate({'shape':fields},y,labels,True))[labels[0]]
        fields[24:]=0.
        new=dict(fit.estimate({'shape':fields},y,labels,True))[labels[0]]
        np.testing.assert_array_equal(result[:5],new[:5])
        np.testing.assert_allclose(result.mean(1),0.,atol=1.e-12)

    def test_selection(self):
        n=7
        f={k:np.linspace(-2.,6.,num=n) for k in m.SIG}
        y=self.rng.normal(size=(32,20))
        e={key:self.rng.normal(size=(n,20)) for key in m.SPEC_E}
        b={key:self.rng.normal(size=(n,1)) for key in m.SPEC_B}
        chosen,offset=m.assign(f,y,e,b)
        for j,a in enumerate(m.PATHS):
            r=m.DESIGN[a]
            ii=np.array([m.FORMULA.index(k) for k in m.FORMULA if k in m.past.MENUS[r['menu']]])
            v=y.mean(0)+r['c']*y.std(0)
            i=j%n
            source=v[ii]+r['gamma']*e[r['input'],r['ridge']][i,ii]
            background=r['alpha']*b[r['scene'],r['strength']][i,0]
            grid=source if r['adaptive_range'] else v[ii]
            t=.5 if r['signal']=='fixed' else .5+(f[r['signal']][i]-r['threshold'])/r['width']
            t=np.clip(t,0,1) if r['clip'] else t
            wanted=min(grid)+(max(grid)-min(grid))*t
            idx=ii[min(range(len(ii)),key=lambda u:abs(source[u]+background-wanted))]
            self.assertEqual(chosen[i,j],m.HOST[idx])
            self.assertEqual(offset[i,j],y.mean(0)[idx]-y.mean(0)[m.ANCHOR])

    def test_actual_score(self):
        values=self.rng.normal(size=(3,len(m.ALL)))
        choices=self.rng.choice(m.HOST,size=(3,len(m.PATHS)))
        off=self.rng.normal(size=choices.shape)
        result=m.gather(values,choices,off)
        actual=values[np.arange(3)[:,None],choices]
        np.testing.assert_array_equal(result[:,len(m.ALL):][:,:len(m.PATHS)],actual)
        np.testing.assert_array_equal(result[:,-len(m.PATHS):],actual-off)
        choices[0,0]=0
        with self.assertRaises(ValueError):
            m.gather(values,choices,off)

    def test_inventory(self):
        self.assertEqual((len(m.PATHS),len(m.ARMS),len(m.REFERENCE)),(1381,4207,78))
        for pairs in assessor.families().values():
            self.assertEqual(len(set(pairs)),len(pairs))
            self.assertTrue({a for pair in pairs for a in pair}<=set(m.ARMS))
        for items in assessor.contrasts().values():
            for k,terms in items:
                self.assertAlmostEqual(sum(v for a,v in terms),0.,places=12)


if __name__=='__main__':
    unittest.main()
