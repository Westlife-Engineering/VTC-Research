import unittest

import numpy as np

from mmad import SOURCES, TASKS
from ivt.endpoints import assemble, bootstrap, question_metadata
from ivt.explore import bands, classify, contrasts, same_draw_yes


class Secondary(unittest.TestCase):
    def test_punctuation_and_last_letter(self):
        options = ["ABC","Other"]
        for text, expected in [(" B ", "bare"), ("  A. ", "period"), ("B..", "longer_one"),
                               ("B. Other","longer_one"), ("A or B","multiple"),
                               ("A or E","invalid"), ("","invalid"),("ABC","invalid")]:
            self.assertEqual(classify(text, options),expected)

    def test_all_contrasts_and_orientation(self):
        pairs = list(contrasts())
        self.assertEqual(35,len({frozenset(p) for p in pairs}))
        self.assertEqual(sum(a=="full" for a,b in pairs),10)
        self.assertIn(("vs-8","div-8"),pairs)
        self.assertIn(("uniform-3","uniform-8"),pairs)
        self.assertNotIn(("balanced-3","norm-8"),pairs)

    def test_common_resamples_and_yes_order(self):
        images = []
        for source in SOURCES:
            for j in range(8):
                key = str(len(images))
                label = "normal" if j < 4 else "abnormal"
                options = ["Yes.","No."] if j%2==0 else ["No.", "Yes."]
                images.append(dict(source=source,category="one",status=label,
                                   reference_sha256=f"{source}-{j//2}", questions=[
                    dict(id=key+":"+str(t),task=task,answer="A",options=options)
                    for t,task in enumerate(TASKS)]))
        meta = question_metadata(images)
        hits = np.ones((len(images)*7,3),dtype=bool)
        hits[1::14,0] = False
        raw = assemble(images,meta,hits)
        pred = np.tile(np.array([0,1,-1]),(len(hits),1))
        for grouped in (False,True):
            b = bootstrap(images,raw,repeats=99,grouped=grouped)
            point,draws = same_draw_yes(images,raw,meta,pred,grouped,b)
            self.assertTrue(np.array_equal(point[-2:],[[50,50,0],[50,50,0]]))
            np.testing.assert_allclose(draws[:,-2:,0]+draws[:,-2:,1],100)
            self.assertFalse(draws[:,-2:,2].any())

    def test_joint_deviations_and_constant_guard(self):
        sample = np.array([[1,1],[0,2],[2,3],[-1,5],[0,0.]])
        point = np.array([0.,2.])
        (lo,hi),se,multiplier = bands(point,sample)
        expected = max(abs(float(row[k]-point[k]))/float(se[k]) for row in sample for k in range(2))
        self.assertAlmostEqual(multiplier,expected)
        np.testing.assert_allclose(se,sample.std(axis=0,ddof=1))
        np.testing.assert_allclose(lo,np.percentile(sample,2.5,axis=0))
        np.testing.assert_allclose(hi,np.percentile(sample,97.5,axis=0))
        with self.assertRaisesRegex(ValueError,"Constant"):
            bands(np.ones(2),np.ones((10,2)))
