"""Synthetic, CPU-only SL1 checks. No data access."""
from copy import deepcopy
from pathlib import Path
import unittest

from lt.supervision_ledger import Exposure, lineage, observed, schedule_rates, training, update, validate


def event():
    fields = ("vis", "type", "loc")
    row = dict(group_id="g", view_id="v1", camera="C1", rgb_sha256="a"*64,
               support_group_ids=["normal","unused"], support_view_ids=["r1","r2"],
               support_sha256s=["b"*64,"c"*64],
               questions={f:dict(question_id=f,prompt=f) for f in fields})
    planned = dict(view_id="v1", supports=["r1"], route="global", k=64, i=0, epoch=0, qids=list(fields))
    ids = list(range(0,256,16))
    ref = dict(meta=dict(name="pool",k=16,hw=[16,16]),idx=ids,
               sources=[list(range(i,i+16)) for i in ids],feature_sha256="a"*64)
    query = dict(meta=dict(name="global",k=64,hw=[16,16]),idx=list(range(64)),
                 sources=[[i] for i in range(64)],feature_sha256="b"*64)
    return row,planned,dict(**planned,step=0,slots=[ref,query],ce=[.2,.5,.8],lengths=[110,120,130])


class Ledger(unittest.TestCase):
    def test_repeat_and_id_relabel(self):
        row, _, item = event()
        book = Exposure()
        book.observe(row,item)
        item["qids"] = ["x","y","z"]
        book.observe(row,item)
        s = book.summary()
        self.assertEqual((s["semantic"],s["qids"],s["events"],s["questions"]),(3,6,2,6))
        self.assertEqual((s["refs"],s["ref_objects"],s["visual_inputs"]),(1,1,1))
        self.assertEqual((s["query_tokens"],s["ref_tokens"],s["packed"],s["padded"]),(384,96,720,780))

    def test_route_alias_vs_feature_change(self):
        row, _, item = event()
        book = Exposure()
        book.observe(row,item)
        item["route"] = item["slots"][1]["meta"]["name"] = "div"
        book.observe(row,item)
        self.assertEqual((book.summary()["route_views"],book.summary()["visual_inputs"]),(2,1))
        item["slots"][1]["feature_sha256"] = "f"*64
        book.observe(row,item)
        self.assertEqual((book.summary()["routed_inputs"],book.summary()["visual_inputs"]),(3,2))

    def test_extra_vs_adaptation(self):
        row, _, item = event()
        item["route"] = item["slots"][1]["meta"]["name"] = "quad"
        slot = item["slots"][1]
        slot.update(extra_sha256="0"*64,adapted_sha256="1"*64)
        book = Exposure()
        book.observe(row,item)
        slot["adapted_sha256"] = "2"*64
        book.observe(row,item)
        self.assertEqual((book.summary()["post_adapter_views"],book.summary()["visual_inputs"]),(2,1))
        slot["extra_sha256"] = "3"*64
        book.observe(row,item)
        self.assertEqual(book.summary()["visual_inputs"],2)

    def test_another_camera_and_support(self):
        row, _, item = event()
        a,b = Exposure(),Exposure()
        a.observe(row,item)
        row["camera"],item["view_id"],item["supports"] = "C2","v2",["r3"]
        b.observe(row,item)
        counts = dict(steps=1,nonzero_lr=1,step_s=1,gpu_s=4)
        with self.assertRaisesRegex(ValueError,"overlap"):
            lineage(a,b,counts,counts)
        a.observe(row,item)
        s = a.summary()
        self.assertEqual((s["objects"],s["images"],s["refs"],s["ref_objects"]),(1,2,2,1))

    def test_manifest_gate(self):
        with self.assertRaisesRegex(ValueError,"unapproved"):
            training("unapproved")
        for option in ("menu","contrast","auxiliary","binding_signal","hidden_delta","conditioning"):
            with self.assertRaisesRegex(ValueError,"unsupported"):
                validate({option:True})

    def test_observed_order(self):
        row, plan, item = event()
        cfg = dict(routes=["global"],k=64)
        self.assertEqual(observed(cfg,[row],0,plan,item),row)
        for k,v in (("step",1),("qids",["vis","loc","type"]),("supports",["r2"]),
                    ("ce",[.1,.2,float("nan")]),("lengths",[110,120]),("objective",.5)):
            with self.assertRaises(ValueError):
                observed(cfg,[row],0,plan,dict(item,**{k:v}))
        invalid = deepcopy(item)
        invalid["slots"][1]["idx"][0] = 1
        with self.assertRaisesRegex(ValueError,"anchors"):
            Exposure().observe(row,invalid)

    def test_schedule_against_registered_design(self):
        import json
        from lt.schedule_train import rates
        configs = Path(__file__).resolve().parents[1]/"configs"
        for family in ("fork","warm"):
            spec = json.loads((configs/f"a8-{family}.json").read_bytes())
            for job in spec["jobs"]:
                c = dict(**spec["common"],**job)
                plan = schedule_rates(c,384)
                self.assertEqual(plan,rates(c,384))
                self.assertEqual(plan.count(0.),int(c["schedule"].endswith("cosine")))
                if family == "fork":
                    self.assertEqual(plan[:288],[1e-4]*288)
                else:
                    self.assertEqual((plan[0],plan[15]),(1e-4/16,1e-4))

    def test_initial_rate(self):
        import json
        from unittest.mock import patch
        from lt.supervision_ledger import saved
        log = [json.dumps(dict(saved=f"step-{step:05d}.pt", sha256=str(step), model="model"))
               for step in (0,1)]
        files = {f"step-{i:05d}.pt":dict(sha256=str(i)) for i in (0,1)}
        with patch("lt.supervision_ledger.snapshot", return_value="model") as probe:
            saved(None,files,dict(step=1,initial_step=0,model_hash="model"),log,[{}],[1.e-4/16],
                  None,initial_lr=1.e-4)
        self.assertEqual([v.args[-2] for v in probe.call_args_list],[1.e-4,1.e-4/16])

    def test_peak_state_and_rates(self):
        import json
        from lt.schedule_train import rates
        from lt.supervision_ledger import verify_state_checks
        keys = ("arch","weights","opt","scheduler","step","stream","random","numpy","torch","gpu")
        equal = dict.fromkeys(keys,True)
        initial = dict(equal,opt=False,scheduler=False)
        root = Path(__file__).resolve().parents[1]
        spec = json.loads((root/"configs/a12-train.json").read_bytes())
        for j in spec["jobs"]:
            c = dict(spec["common"],**j)
            self.assertEqual(schedule_rates(c,384), rates(c,384))
            self.assertAlmostEqual(sum(schedule_rates(c,384)),192*c["lr"])
            self.assertRaises(ValueError,schedule_rates,dict(c,lr=1.e-4),384)
            verify_state_checks(initial,c,0)
            verify_state_checks(equal,c,192)
            self.assertRaises(ValueError,verify_state_checks,initial,c,192)
            self.assertRaises(ValueError,verify_state_checks,dict(initial,weights=False),c,0)
            self.assertRaises(ValueError,verify_state_checks,initial,dict(c,label="A8-warm_cosine-m512"),0)

    def test_zero_endpoint(self):
        stats = dict(step=384,grad=1.,up=.8,down=.5,lr=0.,ce=.5,seconds=3.,peak=1,elapsed=30.,
                     update_norm=0.,relative_update=0.,param_norm=3.)
        update(stats,384,0.,[.5]*8,True)
        for k,v in (("step",383),("lr",1e-4),("grad",.5),("ce",.3),("update_norm",1.)):
            with self.assertRaises(ValueError):
                update(dict(stats,**{k:v}),384,0.,[.5]*8,True)


if __name__ == "__main__":
    unittest.main()
