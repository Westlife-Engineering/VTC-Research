"""Unit checks for the camera sign convention, duplicate counterfactual and reversal."""
import unittest
import numpy as np
import torch

from viewchoice.read import ORDERS,turns,variants
from viewchoice.score import unpack,per_pair,bandwidth
from viewchoice.reverse import ask,QUESTIONS
from viewchoice.revscore import compare,select


class ViewChoice(unittest.TestCase):
    def test_exact_reversal(self):
        for i,j in ORDERS:
            images = ["C1","Cx"][::-1 if i else 1]
            f = turns(images,"",j)
            self.assertEqual(ask(images,"defect",j),f)
            g = ask(images,"clean",j)
            self.assertEqual(f[0]["content"][-1]["text"].replace("shows it?", "does not show it?"),
                             g[0]["content"][-1]["text"])
            self.assertEqual([a["image"] for a in f[0]["content"] if a["type"]=="image"],images)
            choice = (i^j)
            for k in (0,1):
                letter = "AB"[choice^k]
                display = ("First","Second")[i^k]
                self.assertIn(letter+". "+display+" image",f[0]["content"][-1]["text"])
                y = dict(scores=[2.0,1.0,0.,0.,0.],tokens=[32+(choice^k)],stop="eos",raw=letter+".")
                z,a,r = unpack(y,i,j,[32,33])
                self.assertEqual((z,a,r),((1-2*choice),1-2*k,0))
                y.update(raw=letter)
                self.assertEqual(unpack(y,i,j,[32,33])[1:],(a,a))
                for text in ("", "A..", "B because", "AB", "a", " A ."):
                    self.assertEqual(unpack(dict(y,raw=text),i,j,[32,33])[1:],(0,0))

    def test_no_extra_content(self):
        v = torch.arange(196).half().unsqueeze(-1)
        t = variants(v)
        self.assertTrue(torch.equal(t["copy"][1],t["split"][1]))
        for key in ("copy","split"):
            x,a = t[key]
            for k,row in enumerate(t["mean"][0]):
                member = x[(a//28)*7+(a%14)//2==k]
                self.assertEqual(len(member),2)
                self.assertTrue(torch.equal(member.mean(0),row))
                self.assertEqual(torch.equal(*member),key=="copy")

    def test_matched_neutrality_and_budget(self):
        truth = np.array([1,-1])[None,:,None]*np.ones((2,2,4))
        fixed = np.ones_like(truth)
        y = per_pair(3*fixed+truth,fixed)
        np.testing.assert_array_equal(y["D"],[1.,1.])
        np.testing.assert_array_equal(y["c1"],[3.,3.])
        np.testing.assert_array_equal(y["strict"],[True,True])
        np.testing.assert_array_equal(y["eight"],[False,False])
        z = bandwidth(truth+2,fixed,truth-2,-fixed)
        for key,value in (("shift",2),("oracle",8),("opposite",0),("to_more",8),("to_less",0)):
            np.testing.assert_array_equal(z[key],[value,value])
        np.testing.assert_array_equal(per_pair(truth,truth)["two_objects"],[4,4])

    def test_duplicates_and_polarity(self):
        readings = {}
        for side,sign in (("first",1),("other",-1)):
            for q,direction in (("defect",1),("clean",-1)):
                for arm,move in (("mean",0),("copy0",1),("copy1",-1)):
                    data = np.ones((3,2,4,2))
                    data[:,1] *= -1
                    readings[side,q,arm] = sign*data+(2.+direction)*move
        z = [select(readings,k,"defect")["mean"] for k in ("marked","unmarked")]
        self.assertTrue((z[0]==1).all() and (z[1]==-1).all())
        result = compare(*(select(readings,"marked",q) for q in QUESTIONS))
        self.assertTrue((result["shared"]==2).all() and (result["polarity"]==1).all())


if __name__=="__main__":
    unittest.main()
