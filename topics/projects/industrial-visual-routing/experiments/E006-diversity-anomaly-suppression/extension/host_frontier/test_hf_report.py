"""Crossing runs, consecutive row bounds and sparse masks must survive compaction."""
import unittest
import numpy as np
import hf_report as hr


class Runs(unittest.TestCase):
    def compare(self,m):
        n,k,t=m.shape
        starts,values=hr.p.compressed_runs(m)
        spans=hr.segments(values,starts,k)
        expected=[]
        for j in range(t):
            for i in range(n):
                for a,b in hr.hf.se.segments(m[i,:,j]):
                    expected.append((i,j,a,b-1))
        self.assertEqual([tuple(map(int,r))for r in spans],expected)

    def test_cross(self):
        rng=np.random.default_rng(421)
        for n,k,t in [(1,1,2),(6,32,3),(9,225,10)]:
            v=rng.random((n,k,t))<.67
            for x in (v,v|True,v&False):
                self.compare(x)

    def test_sparse(self):
        rng=np.random.default_rng(952)
        v=rng.random((4,hr.SIZE,12))<.12
        keep=rng.random((4,hr.SIZE))<.08
        v[~keep]=False
        x,y=np.where(keep)
        spans=hr.raw_segments(x,y,v[x,y])
        got=np.zeros_like(v)
        for i,j,a,b in spans:
            got[i,a:b+1,j-2]=True
        self.assertTrue(np.array_equal(got,v))

    def test_pieces(self):
        hr.install()
        for sig,a in [('P4',0),('mean4',4992),('MS0165',37824)]:
            root=hr.run_dir(hr.hc.name(sig))
            with np.load(root/'axes.npz') as ax:
                ix={d:np.searchsorted(ax[d],ax['joint'])for d in hr.DS}
            with np.load(root/'pieces'/f'{a:05d}'/'states.npz')as f:
                out=hr.compact(f,hr.hf.BATCH,ix)
                flags=hr.p.expand_runs(f['joint_first'],f['joint_values'],(hr.hf.BATCH,hr.SIZE))
                for i,m in enumerate(hr.ev.BITS):
                    self.assertTrue(np.array_equal(out['control'][:,i],((flags[:,:,3]&m)!=0).sum(1)))
                self.assertTrue(np.array_equal(out['counts'][:,:3],(flags[:,:,:3]&1).sum(1)))
                self.assertTrue(np.array_equal(out['counts'][:,3],(flags[:,:,2]==4095).sum(1)))


if __name__=='__main__':
    unittest.main()
