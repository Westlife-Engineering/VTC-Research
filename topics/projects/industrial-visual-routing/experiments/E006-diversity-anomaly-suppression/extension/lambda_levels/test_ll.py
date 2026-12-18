import unittest
import itertools
import ll_run as x

class TestLayers(unittest.TestCase):
    def test_assign(self):
        pairs=[]
        for a,b,c in x.PERM:
            r=dict(low=a,upper=b,other=c)
            ids=x.ts.roles(r)
            pairs.extend(v for k,v in ids.items()if k!='Bm')
            self.assertEqual(ids['W'],tuple(x.ts.IDS[k]for k in (a,b,c)))
        self.assertEqual(len(set(pairs)),27)

    def test_coding(self):
        self.assertEqual({x.encode(t)for t in x.ORDER},{''.join(c)for c in itertools.product('248',repeat=3)})
        self.assertEqual(x.encode(x.TRIPLE),'248')

    def test_orientations(self):
        self.assertEqual(x.ts.TRIPLES[x.FOCUS],x.TRIPLE)
        self.assertEqual(x.ts.TRIPLES[x.SWAP],(x.TRIPLE[0],x.TRIPLE[2],x.TRIPLE[1]))
