"""R106 continuity on synthetic numeric fields and negative checks of the source role."""
import unittest

import numpy as np
import early_fields as ef
import origin_verify as o


class Origin(unittest.TestCase):
    def test_scores(self):
        rng=np.random.default_rng(42)
        for n in (12,32):
            support=rng.uniform(size=(n,4,576)).astype("f4")
            query=rng.uniform(size=(18,4,576)).astype("f4")
            query[1,2,12:16]=2.
            params=ef.fit(support)
            base=ef.score(query,params)
            self.assertEqual(base["d16"][1],2.)
            for i,x in enumerate(query):
                result=o.early(x,params[0])
                self.assertEqual(set(result),set(o.EARLY))
                for a in o.EARLY:
                    self.assertEqual(result[a],base[a][i])

    def test_census(self):
        def data():
            return [dict(role="normal_dev",split="dev",official="train",dataset="VisA" if i<1313 else "MVTec",
                         label=0,tiny=False,mask=None,id=str(i),group_id=str(i),sha256=str(i),pixel_sha=str(i))
                    for i in range(1541)]
        o.normal_items(data())
        for key,val in (("split","test"),("label",1),("role","A"),("group_id","1"),
                        ("official","test"),("pixel_sha","2"),("dataset","MVTec")):
            a=data()
            a[0][key]=val
            with self.assertRaises(AssertionError):
                o.normal_items(a)
