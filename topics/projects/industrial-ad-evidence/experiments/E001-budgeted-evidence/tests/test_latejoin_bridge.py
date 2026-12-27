import unittest
import torch
from latejoin.bridge import selectors,blend,KEYS,TRANSFERS


def fixture():
    return [dict(n=28,ends=v,bare=[True]*4,labels=[5]+[j+1 for j in v[:-1]],lex=[j-1 for j in v])
            for v in ([8,13,18,22],[9,14,18,22])]


class Relay(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(len(KEYS),len(set(KEYS)))
        self.assertEqual(len(TRANSFERS),26)
        z=selectors(28,fixture(),"cpu")
        for k in ("lex","newline","label","after"):
            self.assertEqual(z[k].sum().item(),8)
        self.assertFalse((z["lex"]&z["newline"]).any())
        self.assertFalse(torch.equal(z["lex"][0],z["lex"][1]))
        for k in ("lex","newline"):
            self.assertTrue(torch.equal(z[k],~z["except_"+k]))
        self.assertTrue(z["after"][:,:,23:].all())
    def test_replace(self):
        z=selectors(28,fixture(),"cpu")
        a=tuple(tuple(torch.randn(2,3,28,2) for i in range(2)) for j in range(4))
        b=tuple(tuple(torch.randn(2,3,28,2) for i in range(2)) for j in range(4))
        c=blend(a,b,z["newline"])
        for m,group in enumerate(c):
            for k,item in enumerate(group):
                self.assertEqual(item.shape,(2,3,27,2))
                for i,v in enumerate(fixture()):
                    for j in range(27):
                        src=a if j in v["ends"] else b
                        self.assertTrue(torch.equal(item[i,:,j],src[m][k][i,:,j]))
    def test_guard(self):
        for field in ("bare","lex"):
            rows=fixture()
            rows[0][field][2]=0
            with self.assertRaises(AssertionError):
                selectors(28,rows,"cpu")


if __name__=="__main__":
    from common import save
    from scorecard import parents
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Relay))
    assert result.wasSuccessful() and result.testsRun==3
    save("summary.json",dict(inputs=parents(),passed=result.testsRun))
