import unittest
import torch
from latejoin.core import mask,indices,join,WINDOWS


class Window(unittest.TestCase):
    def test_count_and_mask(self):
        for n in (32,43,44,47):
            t = torch.zeros(1,dtype=torch.float32)
            for a in WINDOWS:
                rows = indices(n,a)
                assert len(rows)==len(set(rows))
                b = mask(t,2,3,8,n,rows)[0,0]==0
                self.assertTrue(b[:,:2].all())
                self.assertTrue(b[:,5:8].all())
                self.assertTrue(torch.equal(b[:,8:],torch.ones((n,n),dtype=torch.bool).tril()))
                self.assertEqual(tuple(b[:,2:5].all(1).nonzero().ravel().tolist()),rows)
                if a in ("Fq","Mq","early","spread"):
                    self.assertTrue(0<=n-len(rows)*4<4)
            self.assertEqual(indices(n,"M1"),(n-1,))
            self.assertEqual(indices(n,"F4"),tuple(range(n-4,n)))

    def test_join(self):
        src = ((torch.randn(1,3,6,4),torch.randn(1,3,6,4)),)
        txt = ((torch.randn(2,3,13,4),torch.randn(2,3,13,4)),)
        for k in (0,3,13):
            out = join(src,txt,k)
            for j in range(2):
                self.assertTrue(torch.equal(out[0][j][:,:,:6],src[0][j].expand(2,-1,-1,-1)))
                self.assertTrue(torch.equal(out[0][j][:,:,6:],txt[0][j][:,:,:k]))


if __name__=="__main__":
    from common import save
    from scorecard import parents
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Window))
    assert result.wasSuccessful() and result.testsRun==2
    save("summary.json",dict(inputs=parents(),passed=result.testsRun))
