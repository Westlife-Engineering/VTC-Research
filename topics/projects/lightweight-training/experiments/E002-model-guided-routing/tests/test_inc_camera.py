"""J7 synthetic tests without checkpoints, GPU, assets or writable scratch."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_camera as job, inc_camera_check as check, inc_camera_inputs as inputs
from e002.inc_ablate_check import positions as ad_positions
from e002.inc_cross_check import positions as native_positions
from e002.runlog import tensor_digest


def fixture():
    pairs,supports = [],{}
    for g in map(str,range(18)):
        for i in range(1,6):
            cam = "C"+str(i)
            choices = {s:g+s+cam for s in ("R1","R2")}
            for s,k in choices.items():
                supports[k] = dict(view_id=k,label=s,camera=cam,object_id=g+s,product=g,visibility="normal")
            for b in ("expand_1","expand_2"):
                for _ in range(2):
                    pairs.append(dict(pair_id=str(len(pairs)),batch=b,product=g,camera=cam,support=choices))
    return SimpleNamespace(pairs=pairs,support_rows=supports)


def routes():
    choices = {}
    for i,a in enumerate(inputs.SUP):
        x = torch.zeros(576)
        x[12*i:12*i+24] = 1
        choices[a] = dict(inputs.ranking(x),donor=a,cache="file" if a in "ac" else None,selected_z="row")
    return dict(choices=choices)


class Camera(unittest.TestCase):
    def test_physical_donor(self):
        sample = fixture()
        d = inputs.allocation(sample)
        self.assertEqual(d["0"]["d"],"0R2C2")
        self.assertEqual(d["2"]["b"],"0R1C5")
        sample.support_rows[d["2"]["b"]]["object_id"] = "other"
        with self.assertRaises(ValueError):
            inputs.verify_map(sample,d)

    def test_camera_collision(self):
        sample = fixture()
        d = inputs.allocation(sample)
        d["0"]["b"] = d["2"]["b"]
        with self.assertRaises(ValueError):
            inputs.verify_map(sample,d)

    def test_ties_and_nonfinite(self):
        row = routes()
        donors = {a:a for a in inputs.SUP}
        check.validate_choices(row,donors)
        row["choices"]["d"]["order"].reverse()
        with self.assertRaises(ValueError):
            check.validate_choices(row,donors)
        with self.assertRaises(ValueError):
            inputs.ranking(torch.full((576,),float("nan")))

    def test_physical_cross(self):
        z = torch.arange(576).reshape(576,1).to(torch.bfloat16)
        raw = {a:dict(qry={"z":z},ref={"z":torch.full_like(z,i)}) for i,a in enumerate(inputs.SUP)}
        base,bank = job.model_rows(raw)
        data = routes()
        self.assertEqual(len(set(job.CELLS)),16)
        for a,b in job.CELLS:
            r,ri,q,qi,_ = job.input_rows(base,bank,data,a+b)
            self.assertTrue(torch.all(r==list(inputs.SUP).index(b)))
            self.assertEqual(ri.tolist(),check.ANCHORS)
            self.assertEqual(qi.tolist(),data["choices"][a]["cells"])
            self.assertTrue(torch.equal(q,z[qi]))
        raw["b"]["qry"]["z"] = z.flip(0)
        with self.assertRaises(ValueError):
            job.model_rows(raw)

    def test_overlap(self):
        p = fixture().pairs[0]
        item = dict(role="visible",view_id="v",coverage=[1.]*24+[0.]*552)
        a,b,c,d = check.geometry(p,item,routes())
        self.assertEqual((a["coverage"],b["coverage"],c["coverage"]),(1.,.5,0.))
        self.assertEqual((a["overlap_b"],b["coverage_shared_a"]),(12,.5))
        self.assertEqual(d["overlap_a"],0)

    def test_positions(self):
        cells = tuple(range(0,576,24))
        for m in ("ad","qwen"):
            if m=="ad":
                pos = ad_positions(check.ANCHORS,list(cells),56)
            else:
                _,pos = native_positions(torch.tensor(cells),64,144)
            with patch.object(check,"layout",return_value=(dict(text_tokens=56),"ids","full",int(pos.max()))):
                inp,_,sha,_ = check.physical(None,m,"body",cells)
                self.assertEqual(sha,tensor_digest(pos))
                self.assertEqual(inp["query_index"][0],693 if m=="ad" else 593)


if __name__=="__main__":
    unittest.main()
