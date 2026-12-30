"""B8 CPU contracts with synthetic inputs. No model or dataset is needed."""
from copy import deepcopy
from io import BytesIO
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_subspace_design as b8


def supports():
    r = torch.zeros(16,30,dtype=torch.bfloat16)
    r[:15,:15] = torch.eye(15)
    return r,r.flip(1)


def row():
    return dict(theta=.25,angle=dict.fromkeys("rpsf",.25),norm_error=dict.fromkeys("rpsf",.005),
                valid=dict.fromkeys("rpsf",True),changed=dict.fromkeys("rpsf",True))


class GeometryTest(unittest.TestCase):
    def test_neighbors_and_delta(self):
        touch = np.zeros(576,bool)
        touch[:2] = True
        masks = b8.regions(touch)
        self.assertEqual(np.flatnonzero(masks["ring"]).tolist(),[2,24,25,26])
        # Shared large background in V,N vanishes before projection. The two
        # touched cells have very different energies but each gets one vote.
        normal = torch.full((576,30),100.,dtype=torch.float64)
        visible = normal.clone()
        visible[0,0] += 30
        visible[1,15] += 1
        visible[2,20] -= 3
        x = b8.energy(visible-normal,masks,*supports())
        self.assertAlmostEqual(x["r_touch"],.5)
        self.assertAlmostEqual(x["f_touch"],.5)
        self.assertAlmostEqual(x["r_all"],1/3)
        self.assertAlmostEqual(x["f_ring"],1.)
        self.assertEqual(x["used_ring"],1)
        self.assertEqual(x["cells_ring"],4)
        self.assertEqual(x["cells_all"],576)
        self.assertEqual(x["used_all"],3)
        empty = b8.energy(normal-normal,masks,*supports())
        self.assertIsNone(empty["f_touch"])

    def test_cluster_weighting_and_missing_strata(self):
        cases = [dict(product=p,code="QS" if p=="a" else "ZW",bin="larger",
                      r_touch=x,r_ring=.25,r_all=.4,f_touch=.25,f_ring=.1,f_all=.2)
                 for p,x in (("a",.8),("a",.6),("b",.1))]
        weights = np.array([[1,1],[2,0],[0,2]])
        summary = {(t["subset"],t["metric"]):t for t in b8.summarize_energy(cases,["a","b"],weights)}
        both = summary["all","r_touch-f_touch"]
        self.assertAlmostEqual(both["value"],.25)
        self.assertAlmostEqual(both["lo"],np.quantile([.45,-.15],.025))
        self.assertEqual(summary["QS","r_touch"]["draws"],1)
        self.assertEqual(summary["tiny","r_touch"]["draws"],0)
        self.assertIsNone(summary["tiny","r_touch"]["value"])

    def test_joint_by_cell(self):
        rows = [row() for _ in range(10)]
        rows[1]["angle"]["p"] = math.pi
        rows[2]["valid"]["f"] = False
        rows[3]["norm_error"]["s"] = .00501
        rows[4]["changed"]["r"] = False
        rows[5]["angle"]["p"] += .0051
        result = {t["arm"]:t for t in b8.dose(rows)}
        self.assertEqual(result["joint"]["nondegenerate"],7)
        self.assertEqual(result["joint"]["matched"],6)
        self.assertEqual(result["r"]["matched"],10)
        self.assertEqual(result["p"]["matched"],8)
        self.assertEqual(result["f"]["valid"],9)

    def test_risk_requires_both_contrasts_both_supports(self):
        main = [dict(metric=k,value=.10,lo=.01,n=25,draws=4000) for k in b8.CONTRASTS]
        doses = [dict(arm="joint",n=600,matched=594,nondegenerate=570)]
        risk = b8.decision(main,doses,25)
        self.assertTrue(risk["risk"])
        self.assertFalse(b8.gate(dict(R1=risk,R2=risk)))
        main[1]["lo"] = 0
        clear = b8.decision(main,doses,25)
        self.assertTrue(b8.gate(dict(R1=risk,R2=clear)))
        main[1].update(lo=.01,value=.099)
        self.assertFalse(b8.decision(main,doses,25)["risk"])
        for key in ("matched","nondegenerate"):
            d = deepcopy(doses)
            d[0][key] -= 1
            self.assertFalse(b8.gate(dict(R1=b8.decision(main,d,25),R2=clear)))
        main[0]["n"] -= 1
        with self.assertRaises(ValueError):
            b8.decision(main,doses,25)

    def test_packet_identity_and_corruption(self):
        rng = torch.Generator().manual_seed(42)
        def sample(n):
            return torch.randn(n,b8.WIDTH,generator=rng).bfloat16()
        z,ref,foreign = sample(576),sample(16),sample(16)
        own,anchors = b8.signals.pool_reference(z,(24,24),4,4)
        cells = torch.arange(0,576,48)
        hashes = [b8.tensor_digest(x) for x in (ref,anchors,z[cells],cells)]
        entry = dict(row_hashes=hashes,query_cells=cells.tolist(),ref_anchors=b8.POOL,shard="test",
                     ref_file=str(b8.baseline("test",hashes[0])))
        stream = BytesIO()
        e,d = b8.packet(stream,entry,z,ref,own,foreign,"other")
        self.assertEqual(e["length"],5*12*3584*2)
        self.assertEqual(len(d["rows"]),12)
        self.assertEqual(e["arms"]["a"],hashes[2])
        self.assertEqual(e["arms"]["r"],b8.tensor_digest(b8.op.project(z[cells],ref)[0]["r"]))
        data = ref.view(torch.uint8).numpy().tobytes()
        with patch.object(Path,"read_bytes",return_value=data):
            got,arms = b8.read_rows(Path("/x"),stream,e)
            self.assertTrue(torch.equal(got,ref))
            self.assertTrue(torch.equal(arms["a"],z[cells]))
            for i in range(5):
                raw = bytearray(stream.getvalue())
                raw[i*12*3584*2] ^= 1
                # Even if the outer hash is updated, a single arm's hash must fail.
                with self.assertRaises(ValueError):
                    b8.read_rows(Path("/x"),BytesIO(raw),dict(e,sha=b8.sha(raw)))
            with self.assertRaises(ValueError):
                b8.read_rows(Path("/x"),stream,dict(e,query_cells=list(range(12))))
        with patch.object(Path,"read_bytes",return_value=data[:-1]):
            with self.assertRaises(ValueError):
                b8.read_rows(Path("/x"),stream,e)

    def test_source_checks(self):
        z = torch.zeros(576,b8.WIDTH,dtype=torch.bfloat16)
        entry = dict(view_id="id",model="qwen",support="R1",ref="rid",ref_z_sha="z",
                     query_pixels="px",query_sha=b8.tensor_digest(z))
        cache = BytesIO()
        torch.save(dict(z=z,manifest=b8.X_MANIFEST,view_id="id",support="R1",support_view_id="rid",
                        ref_z="z",pixels_sha256="px",image="sha"),cache)
        with patch.object(Path,"read_bytes",return_value=cache.getvalue()):
            x = b8.query(Path("/x"),entry,dict(image_sha256="sha"),{})
            self.assertTrue(torch.equal(z,x))
            for field in ("query_sha","ref","view_id","query_pixels","ref_z_sha"):
                with self.assertRaises(ValueError):
                    b8.query(Path("/x"),dict(entry,**{field:"bad"}),dict(image_sha256="sha"),{})
        with patch.object(Path,"read_bytes",return_value=z.view(torch.uint8).numpy().tobytes()):
            entry.update(model="ad",shard="test")
            self.assertTrue(torch.equal(z,b8.query(Path("/x"),entry,{},{})))
            with self.assertRaises(ValueError):
                b8.query(Path("/x"),dict(entry,support="R2"),{},{})


if __name__=="__main__":
    unittest.main()
