"""Only the two synthetic endpoints in the same pass may supply a control."""
from copy import deepcopy
import unittest

from mixture_study import link,ms


class TestLink(unittest.TestCase):
    def test_same_exposure(self):
        rows={"x":{}, "y":{}}
        for (i,pairs),branch in zip(rows.items(),("H","L"),strict=True):
            for j in (0,1):
                for n,(a,k) in enumerate(((ms.LONG,192),(ms.SHORT,72))):
                    pairs[j,a]=dict(id=i,pass_id=j,arm=a,branch=branch,k=k,
                                    request=n,selected=list(range(k)),score=.5*j,ms=3+n)
                for n,a in enumerate(ms.DYNAMIC):
                    ref=ms.SHORT if branch==("H","L")[n] else ms.LONG
                    pairs[j,a]=dict(pairs[j,ref],arm=a,request=n+2,ms=9.)
        self.assertEqual(link(rows),{a:4 for a in ms.DYNAMIC})
        for name,value in (("k",192),("request",1),("pass_id",0),("score",0.),("branch","L"),("selected",[])):
            altered=deepcopy(rows)
            altered["x"][1,ms.DYNAMIC[0]][name]=value
            with self.subTest(name=name), self.assertRaises(AssertionError):
                link(altered)


if __name__=="__main__":
    unittest.main()
