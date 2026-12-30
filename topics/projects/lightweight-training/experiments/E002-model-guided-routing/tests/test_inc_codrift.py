import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from e002 import inc_codrift as study
from e002.runlog import tensor_digest

op = study.op


class CoVariation(unittest.TestCase):
    def test_neighbors(self):
        rng = np.random.default_rng(321)
        for raw in (np.ones((576,4,7)),rng.normal(size=(576,4,7))):
            z = op.unit(raw)
            ids = op.partners(z)
            for i in (0,21,44,192,312,571,575):
                seen = {int(op.WINDOW[i])}
                first = []
                for j in sorted(range(576),key=lambda k:(-np.dot(z[i],z[k]),k)):
                    if op.WINDOW[j] not in seen:
                        seen.add(op.WINDOW[j])
                        first.append(j)
                self.assertEqual(first[:4],ids[i].tolist())
            loc,other = op.controls(ids)
            np.testing.assert_array_equal(op.WINDOW[loc],op.WINDOW[ids])
            self.assertTrue((op.WINDOW[other]!=op.WINDOW[ids]).all())
            self.assertTrue((op.SLOT[loc]==15-op.SLOT[ids]).all())
            self.assertTrue((op.SLOT[other]==op.SLOT[ids]).all())
            with self.assertRaisesRegex(ValueError,"outside"):
                op.controls(ids*0)

    def test_independent(self):
        g = np.random.default_rng(7)
        x,y,z = [op.unit(g.normal(size=(576,4,13))) for _ in range(3)]
        a,b,c = [op.partners(r) for r in (x,y,z)]
        values,physical = op.analyze((x,a),(y,b),(z,c))
        dirs = x-y
        for i in (0,40,201,412,502,575):
            far = [j for j in range(576) if op.WINDOW[j]!=op.WINDOW[i]]
            self.assertAlmostEqual(values["u"][i],np.linalg.norm(dirs[i]-dirs[far].mean(0)))
            self.assertAlmostEqual(values["s"][i],np.linalg.norm(np.mean(
                [(x[i]-x[j])-(y[i]-y[j]) for j in b[i]],axis=0)))
            self.assertAlmostEqual(physical["dot"][i],dirs[i]@dirs[b[i]].mean(0))
        records = list(study.score_rows(values,physical,{},np.ones(576)))
        self.assertEqual(records[-1]["s_overlap"],12)
        self.assertEqual(len(records),len(op.NAMES)+2)
        self.assertEqual(records[0]["arm"],"s.all")
        for i in range(36):
            cells = np.where(op.WINDOW==i)[0]
            self.assertAlmostEqual(records[0][f"w{i}"],np.mean(sorted(values["s"][cells])[-4:]))

    def test_unchanged_and_raster(self):
        x = torch.arange(576*4*1280).reshape(576,4,1280).bfloat16()
        digest = tensor_digest(x)
        with tempfile.TemporaryDirectory() as d:
            study.w.keep_h16(Path(d),{"h16":x},{"taps":{"h16":digest}})
            path = Path(d)/(digest+".bf16")
            buf = study.cells(path,digest,{})
            scores,diagnostics = op.analyze(buf,buf,buf)
            self.assertTrue(all((v==0).all() for v in scores.values()))
            self.assertEqual(diagnostics["zero"].sum(),576)
            with self.assertRaisesRegex(ValueError,"physical"):
                study.cells(path,"0"*64,{})
        np.testing.assert_array_equal(op.GRID[op.WINDOW,op.SLOT],np.arange(576))

    def test_evidence(self):
        hit = np.arange(36)
        cov = np.zeros(576)
        cov[-1] = 1
        row,pos,neg = study.pooled(hit,hit[::-1],cov,dict(truth=[35],placebo=[0,1],eligible=True))
        self.assertEqual((pos["leader"],neg["leader"]),(35,0))
        self.assertEqual(row,[1,1,1.,1.,35,0,.5,34.5])
