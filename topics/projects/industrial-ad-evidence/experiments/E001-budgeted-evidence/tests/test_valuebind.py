import unittest
import torch
from common import save
from scorecard import parents
from valuebind.core import views,positions,redirect


class Bind(unittest.TestCase):
    def setUp(self):
        self.views=views(dict(prompt="Q\nA. a\nB. b\nC. c\nD. d\n",options=list("abcd")))
        self.slots=[dict(ends=x,bare=[True]*4,n=24) for x in ([2,6,13,18],[5,8,12,18])]

    def test_coordinates(self):
        self.assertEqual(self.views[1]["prompt"],"Q\nA. d\nB. a\nC. b\nD. c\n")
        dst,src=positions(self.slots,self.views,"content")
        self.assertEqual(src.tolist(),[[8,12,18,5],[18,2,6,13]])
        self.assertTrue(torch.equal(positions(self.slots,self.views,"letter")[1],dst.flip(0)))

    def test_both_directions(self):
        dst,_=positions(self.slots,self.views,"own")
        for s in (-1,1):
            x=torch.arange(2*3*23*4).view(2,3,23,4)
            saved=x.clone()
            ((k,v),)=redirect(((x,x),),dst,s)
            expected=saved.clone()
            for i in range(2):
                for j in range(4):
                    expected[i,:,dst[i,j]]=saved[i,:,dst[i,(j+s)%4]]
            self.assertTrue(torch.equal(k,saved) and torch.equal(x,saved))
            self.assertTrue(torch.equal(v,expected))
            self.assertTrue(torch.equal(redirect(((k,v),),dst,-s)[0][1],x))


if __name__=="__main__":
    r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Bind))
    assert r.wasSuccessful() and r.testsRun==2
    save("summary.json",dict(inputs=parents(),passed=r.testsRun))
