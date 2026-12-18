import unittest
import numpy as np
import limit_scan as job


class NativeGrid(unittest.TestCase):
    def setUp(self):
        self.low=np.asarray([0,0,1,1])
        self.high=1-self.low
        self.items={}
        rng=np.random.default_rng(6879)
        for i,n in enumerate((11,23,63)):
            a=rng.integers(-2-i,4,(n,2)).astype(float)
            b=rng.integers(-1,3+i,(n+2,2)).astype(float)
            scores=rng.integers(-1,4,(n,2)).astype(float)
            output=rng.integers(-2,5,(n+2,2)).astype(float)
            label=(np.arange(n+2)%3).astype(np.int8)
            t=np.asarray([job.oracle(a[:,0],b[:,0],label,scores,output,x,y,
                          np.asarray([2.]))[0,0] for x,y in zip(self.low,self.high,strict=True)])
            self.items[str(i)]=(a,b,label,scores,output,t,None,None)

    def test_union(self):
        grid=job.axis(self.items,0)
        self.assertTrue(np.all(np.diff(grid)>0))
        self.assertTrue(np.isposinf(grid[-1]))
        for a,b,*_ in self.items.values():
            for z in (a[:,0],b[:,0]):
                np.testing.assert_array_equal(grid[np.searchsorted(grid,z)],z)

    def test_duplicate_changes_agree(self):
        for sig in (0,1):
            grid=job.axis(self.items,sig)
            counts,ranks=job.assemble(self.items,self.low,self.high,grid,sig,True)
            for i,(lo,hi) in enumerate(zip(self.low,self.high,strict=True)):
                expected=sum(job.oracle(a[:,sig],b[:,sig],y,c,x,lo,hi,grid) for a,b,y,c,x,*_ in self.items.values())
                np.testing.assert_array_equal(counts[i],expected[:,[1,2,3,7,8,9,10]])
                expected[:,4:6]/=len(self.items)
                expected[:,6]/=sum((v[2]==1).sum() for v in self.items.values())
                np.testing.assert_allclose(ranks[i],expected[:,4:7],rtol=0,atol=1.e-13)

    def test_wrong_cuts(self):
        grid=job.axis(self.items,0)
        self.items['1'][5][2]+=1.
        with self.assertRaisesRegex(Exception,'calibration'):
            job.assemble(self.items,self.low,self.high,grid,0)

    def test_complete(self):
        np.testing.assert_array_equal(np.arange(8864),np.concatenate([np.arange(i,j) for i,j in job.chunks()]))
        self.assertEqual(len(job.g.CROSS),8010)
        self.assertEqual(len(job.g.MARGIN),854)


if __name__=='__main__':
    unittest.main()
