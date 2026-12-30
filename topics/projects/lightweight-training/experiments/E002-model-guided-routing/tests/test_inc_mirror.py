import unittest
from PIL import Image
from e002.inc_mirror import VIEWS,QUADS,flipped,invert,label
from e002.inc_mirror_check import aggregate,vote4,NONE


class MirrorTest(unittest.TestCase):
    def test_geometry(self):
        for size in (2,8,24):
            for i in range(size*size):
                self.assertEqual(invert(invert(i,"H",size),"V",size),invert(i,"HV",size))
                for v in VIEWS:
                    self.assertEqual(invert(invert(i,v,size),v,size),i)
        self.assertEqual(invert(0,"H"),23)
        self.assertEqual(invert(0,"V"),552)
        for i in range(576):
            cell=lambda n: (n//24//3)*8+n%24//3
            for v in VIEWS:
                self.assertEqual(cell(invert(i,v)),invert(cell(i),v,8))

    def test_pixels(self):
        x=Image.frombytes("L",(3,2),bytes(range(6)))
        self.assertEqual(list(flipped(x,"H").tobytes()),[2,1,0,5,4,3])
        self.assertEqual(list(flipped(x,"V").tobytes()),[3,4,5,0,1,2])
        for v in VIEWS:
            self.assertEqual(flipped(flipped(x,v),v).tobytes(),x.tobytes())

    def test_aggregation(self):
        # Fixed lower-right bias dominates every single view, cancels after inverse mapping.
        scores={v:{q:float(q==label(QUADS[0],v))+5*(q==QUADS[3]) for q in QUADS} for v in VIEWS}
        self.assertEqual(aggregate(scores,QUADS[3])["gated"],QUADS[0])
        for name in (NONE,"invalid"):
            self.assertEqual(aggregate(scores,name)["gated"],name)
        cells=list(range(12))+list(range(24,36))
        ranks={v:[invert(i,v) for i in cells] for v in VIEWS}
        self.assertEqual(vote4(ranks),dict(label=QUADS[0],counts=[96,0,0,0]))


if __name__=="__main__":
    unittest.main()
