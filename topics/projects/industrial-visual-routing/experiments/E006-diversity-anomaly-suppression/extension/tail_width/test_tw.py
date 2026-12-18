"""Synthetic checks for signed contributions, orientation, equivalence, and raw tasks."""
import unittest,pickle
import numpy as np
import tw_grid as u
import tw_run as scan
import tw_probe as probe


class WidthStudy(unittest.TestCase):
    def test_space(self):
        self.assertEqual(u.TOTAL,1287072000)
        self.assertEqual(scan.tasks(),[(key,0,9)for key in u.RISK])
        self.assertEqual(len(u.PRIOR),55)
        self.assertEqual(len(set(u.PRIOR.values())),45)
        self.assertEqual(sum(probe.prior_count(k)for k in u.RISK),1980)
        self.assertIs(pickle.loads(pickle.dumps(scan.tile_task)),scan.tile_task)
        self.assertEqual(scan.tile_task.__globals__['u'],u)
        self.assertEqual(scan.run.__globals__['tile_task'],scan.tile_task)

    def test_endpoints(self):
        rng=np.random.default_rng(123)
        x=rng.standard_normal((24,4,576))
        vals=u.features(x[17:],x[:17],u.RISK)
        self.assertTrue(np.isfinite(vals).all())
        prior=list(u.PRIOR)
        y=u.mixture.extend(x[17:],x[:17],[u.mixture.RISK.index(u.PRIOR[k])for k in prior])
        np.testing.assert_array_equal(vals[[u.RISKS_BY_ID[k]for k in prior]].view('u8'),y.view('u8'))
        for k in u.WIDTHS:
            for g in u.GAIN:
                i,j=[u.SETTINGS.index((b,k,1.,g))for b in u.START]
                np.testing.assert_array_equal(vals[i],vals[j])

    def test_signed(self):
        rng=np.random.default_rng(653)
        x=rng.standard_normal((20,4,576))
        tmp=u.m.risk.normalized(x,14,(0,2))[:,u.m.LAYERS['four']].mean(1)
        ordered=-np.sort(-tmp,axis=1)
        tail=5*ordered[:,:2].mean(1)-4*ordered[:,:432].mean(1)-tmp.mean(1)
        want=u.m.robust(tail,14)[14:]
        tag=u.RISK[u.SETTINGS.index(('two',432,-4.,1.))]
        got=u.features(x[14:],x[:14],[tag])[0]
        np.testing.assert_allclose(got,want,rtol=1e-12,atol=1e-12)

    def test_cuts(self):
        levels=np.asarray(u.CP31)
        v=np.r_[np.nextafter(levels,-np.inf),levels,np.nextafter(levels,np.inf)]
        np.testing.assert_array_equal(u.masks(v,v),np.column_stack([v>=t for t in levels]))
        self.assertEqual([tuple(u.COLUMNS[i]for i in row)for row in u.ACTIONS],list(u.TRIPLES))


if __name__=='__main__':
    unittest.main()
