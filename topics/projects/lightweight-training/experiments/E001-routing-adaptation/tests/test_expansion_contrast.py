"""Synthetic-only DScale11 checks. No run discovery or model access."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt import expansion_contrast as ec


def decisions(arms):
    return [dict(arch=a, mode=m, step=ec.sc.STEPS[(i-j)%4], selected=1)
            for j,a in enumerate(ec.NETS) for i,m in enumerate(arms)]


def synthetic():
    rows = []
    for p in range(24):
        for j in range(24):
            v = "visible" if j < 12 else ("normal" if j < 17+2*(p%2) else "invisible")
            rows.append(dict(category=p, visibility=v, group_id=len(rows),
                             object_id=len(rows), view_id=len(rows)))
    state,_ = ec.scale_ranking.panel(rows)
    rng = np.random.default_rng(101)
    cells = {}
    controls = decisions(ec.sc.MODES)
    for module,_,arms in ec.STUDIES.values():
        args = (controls,) if module is ec.sc else (decisions(arms), controls)
        cells.update(module.endpoints(*args))
    data = {}
    for key in sorted(set(cells.values())):
        x = {name:rng.integers(2,size=len(rows)).astype(float)
             for name in ("singles","joint_strict","vis_alarm","type_hit","loc_hit","hit")}
        for name in ("ce","vis_ce","type_ce","loc_ce","brier"):
            x[name] = rng.random(len(rows)) + key[-1]/1000
        data[key] = x
    return rows,state,cells,data


class TestExpansion(unittest.TestCase):
    def setUp(self):
        self.rows, self.state, self.cells, self.data = synthetic()
        self.w = ec.fc.product_matrix([r["category"] for r in self.rows], draws=16)

    def test_all_upstream_point_estimates_intervals_and_transitions(self):
        originals = []
        controls = decisions(ec.sc.MODES)
        for module,_,arms in ec.STUDIES.values():
            args = (controls,) if module is ec.sc else (decisions(arms), controls)
            keys = set(module.endpoints(*args).values())
            src = module.paired({k:self.data[k] for k in keys}, self.rows, *args, self.w)
            originals.extend({k:"" if v is None else str(v) for k,v in r.items()} for r in src)
        main, other,_ = ec.compare(self.data,self.cells,self.state,self.w)
        ec.crosscheck(main+other, originals)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ec.crosscheck(main+[main[0]], originals)
        for row in originals:
            if row["contrast"] == "camera_minus_replay" and row["metric"] == "ce":
                row["hi"] = "1000"
        with self.assertRaisesRegex(ValueError, "hi drift"):
            ec.crosscheck(main+other, originals)

    def test_simultaneous_half_width_on_all_2000_draws(self):
        w = ec.fc.product_matrix([r["category"] for r in self.rows])
        primary,other,width = ec.compare(self.data,self.cells,self.state,w)
        self.assertEqual((20,520), (len(primary),len(other)))
        self.assertTrue(all("sim_hi" not in r for r in other))
        # Independent construction using per-product means, with the same draw order.
        vectors = []
        for m in ec.ARMS:
            for a in ec.NETS:
                d = self.data[a,m,576]["ce"]-self.data[a,"replay",576]["ce"]
                vectors.append(d.reshape(24,24).mean(1))
        means = np.stack(vectors, axis=1)
        counts = np.random.default_rng(20261228).multinomial(24,[1/24]*24,size=2000)
        centered = counts@means/24-means.mean(0)
        expected = np.quantile(np.max(abs(centered),axis=1), .95)
        self.assertAlmostEqual(expected,width)
        np.testing.assert_allclose([r["sim_lo"] for r in primary], means.mean(0)-expected)
        np.testing.assert_allclose([r["sim_hi"] for r in primary], means.mean(0)+expected)

    def test_chosen_ancestor_and_interaction_order(self):
        _,other,_ = ec.compare(self.data,self.cells,self.state,self.w)
        rows = ec.index(other,ec.KEY)
        k = ("camera_minus_replay","chosen","ce","all")
        r = rows[("interaction",)+k]
        self.assertEqual((r["m512_control_step"],r["t320_control_step"]), (384,672))
        self.assertEqual((r["m512_arm_step"],r["t320_arm_step"]), (480,384))
        self.assertAlmostEqual(r["delta"], rows[("t320",)+k]["delta"]-rows[("m512",)+k]["delta"])
        self.assertIsNone(r["up"])
        for state in ("visible","normal","invisible"):
            k = ("m512","camera_minus_replay","chosen","vis_alarm",state)
            r = rows[k]
            self.assertEqual(r["after_count"]-r["before_count"], r["up"]-r["down"])

    def test_missing_endpoint_or_duplicate_identity(self):
        self.data.pop(("m512","reword",576))
        with self.assertRaisesRegex(ValueError, "physical endpoint"):
            ec.compare(self.data,self.cells,self.state,self.w)
        self.rows[1]["group_id"] = self.rows[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "duplicate group_id"):
            ec.scale_ranking.panel(self.rows)

    def test_recheck_digest_guard(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"scores"/"recheck"
            folder.mkdir(parents=True)
            report = dict(stage="recheck", seed=ec.fc.SEED, draws=ec.fc.DRAWS, version=ec.sc.sp.VERSION,
                          modules=ec.sc.modules(), outputs={})
            for name in ("branches.json","metrics.csv","comparisons.csv","sources.csv"):
                (folder/name).write_text("demo")
                report["outputs"][name] = ec.digest(folder/name)
            ec.new(folder/"summary.json", report)
            sha = ec.digest(folder/"summary.json")
            with patch.object(ec, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "SHA"):
                    ec.bundle(3, folder, "0"*64, None)
                (folder/"metrics.csv").write_text("edited")
                with self.assertRaisesRegex(ValueError, "recheck evidence"):
                    ec.bundle(3, folder, sha, None)

    def test_endpoint_count_drift(self):
        key = ("m512","camera",576)
        values = self.data[key]
        metric = dict(arch="m512",mode="camera",step=576,route="all",cohort=ec.PANEL,n=576,
                      visible=288,normal=144,invisible=144,ce=values["ce"].mean())
        for field,subset in ec.METRICS[1:]:
            metric[subset+"_"+field] = int(values[field][self.state == subset].sum())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ec.fc.save(folder,"ok",[metric])
            ec.check_metrics(folder/"ok.csv", [key], self.data, self.state)
            metric["visible_singles"] += 1
            ec.fc.save(folder,"bad",[metric])
            with self.assertRaisesRegex(ValueError, "count drift"):
                ec.check_metrics(folder/"bad.csv", [key], self.data, self.state)

    def test_shared_controls_are_not_billed_twice(self):
        branches, sources, ledger = {"DScale3-replay-m512":None}, {}, []
        receipt = dict(decisions=decisions(ec.vc.ARMS))
        for r in receipt["decisions"]:
            a,m = r["arch"],r["mode"]
            name = f"DScale4-{m}-{a}"
            sources[a,ec.sc.BASE,384] = dict(parent="p",weights=a,checkpoint_sha256=a)
            sources[a,m,576] = dict(parent=name,weights=m,checkpoint_sha256=m)
            parent = dict(checkpoint=a,step=384,weights=a,opt=a,scheduler=a,stream=a,parent="p")
            pt = dict(candidate=True,run=name,file=m,model=m)
            summary = dict(arch=a,lr=.0001,schedule="constant",steps=288,nonzero_lr=288,full_steps=672)
            branches[name] = dict(summary=summary,evidence=dict(prefix=parent,checkpoints={"576":pt}))
            ledger.append(dict(label=name, arch=a, step=672, selected=0, nonzero_lr=672, events=5376,
                               questions=16128, objects=3072, images=3072, refs=120, qids=9216, semantic=9216,
                               prompts=3177, visual_inputs=5376, query_tokens=1032192, ref_tokens=258048,
                               packed=2500000, padded=2800000, suffix_step_s=600, suffix_gpu_s=720))
        ledger.sort(key=lambda x:x["label"])
        with TemporaryDirectory() as tmp, patch.object(ec.scale_account,"group") as group:
            group.side_effect = lambda label,*args:[r for r in ledger if r["label"]==label]
            ec.fc.save(Path(tmp),"ledger",ledger)
            args = (4,branches,receipt,sources,Path(tmp)/"ledger.csv",{})
            costs = ec.cost_rows(*args)
            self.assertEqual(group.call_count,8)
            self.assertEqual(sum(r["suffix_gpu_s"] for r in costs),8*720)
            sources["m512","options",576]["weights"] = "changed"
            with self.assertRaisesRegex(ValueError, "snapshot"):
                ec.cost_rows(*args)

    def test_identity_and_layout_mismatch(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            row = dict(view_id="v", group_id="g", object_id="o", support_view_ids=["s"],
                       visibility="visible", questions={})
            preds = []
            for f in ec.fp.SINGLES:
                ids = ["Yes","No"] if f == "vis" else ["u","v",ec.fr.NONE]
                letters = "ABC"[:len(ids)]
                row["questions"][f] = dict(option_ids=dict(zip(letters,ids)), letters=letters,
                                          prompt=f, question_id=f, target=0, answer="A")
                preds.append(dict(run_id=d.name, field=f, question_id=f, view_id="v", object_id="o",
                    group_id="g", support_view_ids=["s"], adapter="test", route="global", length=90,
                    kq=64, kr=[16], kextra=0, panel=ec.PANEL, index=0, layout_id=0, pred="A", first_id=1,
                    prompt_sha256=hashlib.sha256(f.encode()).hexdigest(), logits=[1.]+[0.]*(len(ids)-1),
                    option_order=ids, target=0, ce=float(np.log(1+(len(ids)-1)/np.e))))
            slots = [dict(idx=list(range(k)),meta=dict(name=n,k=k),feature_sha256="00"*32)
                     for k,n in ((16,"pool"),(64,"global"))]
            layout = dict(slots=slots, positions=[0]*3, panel=ec.PANEL, view_id="v", index=0, id=0, route="global")
            locks = {}
            def evaluate():
                with gzip.open(d/"layouts.jsonl.gz","wt") as stream:
                    stream.write(json.dumps(layout)+"\n")
                (d/"pred.jsonl").write_text("".join(json.dumps(r)+"\n" for r in preds))
                return ec.observations(d,dict(adapter="test"),[row],locks)

            with patch.object(ec.fr,"tokenizer") as tokenizer, patch.object(ec.fr,"positions",return_value=(0,90)):
                tokenizer.return_value.decode.return_value = "A"
                self.assertEqual(evaluate()["singles"].item(), 1)
                preds[0]["group_id"] = "unexpected"
                with self.assertRaisesRegex(ValueError,"alignment"):
                    evaluate()
                preds[0]["group_id"] = "g"
                slots[1]["feature_sha256"] = "11"*32
                with self.assertRaisesRegex(ValueError,"drift"):
                    evaluate()


if __name__ == "__main__":
    unittest.main()
