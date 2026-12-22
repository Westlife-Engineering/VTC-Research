import unittest
from engine import layout, modes, ARMS, IMAGE
from data import parse


from verify import ordered

class LayoutTest(unittest.TestCase):
    tokens=[1,151652,IMAGE,151653,2,151652,IMAGE,151653,3]
    def test_positions(self):
        indices=[list(range(256)),list(range(320,576))]
        ids,p,spans,dense,kept=layout(self.tokens,modes('C-D'),indices)
        self.assertEqual(spans,[[2,258],[261,517]])
        self.assertEqual([dense[k] for k in kept],ids)
        self.assertEqual(p[:,0,261].tolist(),[29,42,37])
        self.assertEqual(p[:,0,-1].tolist(),[54]*3)
        self.assertEqual(layout(self.tokens,modes('O-F'),[None]*2)[2],[[2,578],[581,837]])
        self.assertEqual(layout(self.tokens,modes('C-F'),[None]*2)[1][:,0,-1].tolist(),[38]*3)
        self.assertEqual(sum(map(len,ARMS.values())),11)

    def test_mixing(self):
        for wrong in (list(range(576,832)),[0]*256,list(range(256))[::-1],list(range(255))):
            with self.assertRaises(AssertionError):
                layout(self.tokens,modes('C-S'),[list(range(256)),wrong])
        with self.assertRaises(AssertionError):
            layout(self.tokens,modes('Z-V'),[None])

    def test_invalid(self):
        self.assertIsNone(parse('A but E',['x','y']))
        self.assertIsNone(parse('', ['x','y']))

    def test_ids(self):
        for wrong in (['b','a'],['a'],['a','a']):
            with self.assertRaises(ValueError):
                ordered(['a','b'], wrong)
