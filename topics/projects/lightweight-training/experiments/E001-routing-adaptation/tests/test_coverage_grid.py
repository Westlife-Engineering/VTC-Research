import unittest

from lt.coverage_grid import distribution, tables


class Coverage(unittest.TestCase):
    def test_distinct(self):
        track = []
        for i in range(48):
            for k,vis in enumerate(("visible","normal","visible","invisible")):
                x = f"{i}-{k}"
                row = dict(view_id=x,group_id=x,category=str(i%24),camera=f"C{1+i%5}",
                           visibility=vis,rgb_sha256=x,code="abc")
                track.append((row,"div","s"))
        repeat, detail, classes = tables("repeat",48,track*2)
        shift = tables("shift",48,track+[(r,"pool",s) for r,_,s in track])[0]
        self.assertEqual(repeat[0]["images"],96)
        self.assertEqual(repeat[0]["routed_images"],96)
        self.assertEqual(shift[0]["routed_images"],192)
        self.assertEqual(shift[0]["images"],96)
        self.assertEqual(repeat[1]["empty"]-shift[1]["empty"],48)
        self.assertEqual(len(detail),360)
        self.assertEqual(classes[0]["events"],192)

    def test_empty_cells(self):
        d = distribution([0,3,3,2,2,1,0])
        self.assertEqual((d["empty"],d["one"],d["low"],d["median"]),(2,1,5,2))
        self.assertRaises(ValueError,distribution,[])
