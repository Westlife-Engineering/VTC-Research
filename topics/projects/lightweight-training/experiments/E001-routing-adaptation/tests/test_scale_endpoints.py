"""Synthetic summary pairs only. No training logs, models or prediction data."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lt import scale_endpoints as ep


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def fixture(root, study):
    name, arms, fixed = ep.STUDIES[study]
    s, r = (root/"scores"/f"{stage}-{study}" for stage in ("select","recheck"))
    for d in (s,r):
        d.mkdir(parents=True)
    nets = ("m512","t320","m128","m1536") if study == 8 else ("m512","t320")
    steps = (672,768,864,960,1056,1152) if study == 5 else (384,480,576,672)
    base = "new" if study == 5 else "original"
    controls = ("new","replay","camera") if study in (4,7) else ()
    refs, grid, ledger, branches = {}, [], [], {}
    for a in nets:
        for m in arms+controls:
            label = f"DScale{study}-{m}-{a}"
            saves = {}
            for i, t in enumerate(steps):
                mode = base if not i else m
                owner = (3 if study == 5 else "A7" if study == 8 else "A6") if not i else study
                h = sha([owner,a,mode,t])
                refs[a,mode,t] = h
                if m in controls:
                    continue
                if not i:
                    prefix = dict(parent=h,checkpoint=h,weights=h)
                else:
                    saves[t] = dict(candidate=True,run=h,file=h,model=h)
                choose = int(i == int(m == arms[0]))
                lr = .0002 if study == 8 and a != "m1536" else .0001
                grid.append(dict(arch=a,mode=m,step=t,selected=choose,ce=.5,lr=lr))
                ledger.append(dict(label=label,arch=a,trainable=12,fork=steps[0],lr=lr,schedule="constant",
                                   step=t,selected=choose,nonzero_lr=t,full_step_s=t,suffix_step_s=t-steps[0],
                                   suffix_gpu_s=100 if t == steps[-1] else None,
                                   **dict.fromkeys(ep.scale_account.FIELDS,t)))
            if m in arms:
                branches[label] = dict(evidence=dict(prefix=prefix,checkpoints=saves))
    required = sorted(k for k in refs if k[2] in (steps[0],*fixed) or (k[1] == arms[0] and k[2] == steps[1]))
    path = root/f"scale{study}_ledger.csv"
    write(path,ledger)
    for d,stage,keys in ((s,"select",sorted(refs)), (r,"recheck",required)):
        (d/"branches.json").write_text(json.dumps(branches))
        (d/"comparisons.csv").write_text("unused\n")
        if study != 3:
            (d/"cost.csv").write_text("unused\n")
        sources = [dict(arch=a,mode=m,step=t,stage=stage,run=stage+h,reused=int(m not in arms),
                        label=f"DScale{study}-{stage}-{m}-{a}-{t}",
                        checkpoint_sha256=h,parent=h,weights=h) for a,m,t in keys for h in [refs[a,m,t]]]
        write(d/"sources.csv",sources)
        if d == s:
            provenance = sha(sources)
        for f, cohort, n, ce in [("metrics","a6_"+stage,576,.5 if d == s else .4)] + (
                [("training","fixed192",192,.3)] if d == s else []):
            write(d/(f+".csv"), [dict(arch=a,mode=m,step=t,route="all",cohort=cohort,n=n,
                visible=n//2,normal=n//4,invisible=n//4,ce=ce,vis_ce=ce,loc_ce=ce,type_ce=ce,
                hit=.5,visible_singles=7,visible_vis_alarm=9,normal_vis_alarm=1,invisible_vis_alarm=0,
                lr=.0002 if study == 8 and a != "m1536" else .0001) for a,m,t in reversed(keys)])
    choice = s/(name+"_choices.json")
    version = name.replace("_","-")+"-probe-v1"
    c = dict(version=version,panels=ep.PANELS,anchor=ep.ANCHOR,branches=ep.digest(s/"branches.json"),
             a6_choices="a6",a7_choices="a7",scale_choices="scale",provenance=provenance,
             grid=grid,decisions=[g for g in grid if g["selected"]],
             controls=[dict(arch=a,mode=m,step=384,selected=1) for a in nets for m in controls],
             candidate_weights=[[*k,v] for k,v in refs.items()],required=required,
             selected_weights=[[*k,refs[k]] for k in required],
             evaluations={f"DScale{study}-recheck-{m}-{a}-{t}":refs[a,m,t]
                          for a,m,t in required if m in arms})
    choice.write_text(json.dumps(c))
    (s/"exposure.csv").write_text("unused\n")
    for key in ("decisions","grid"):
        write(s/(key+".csv"),c[key])
    for d,stage in ((s,"select"),(r,"recheck")):
        meta = dict(version=version,stage=stage,outputs={f.name:ep.digest(f) for f in d.iterdir()},
                    choice=ep.digest(choice) if d==r else None,command=["--recheck",str(choice)] if d==r else [],
                    seed=20261228,draws=2000,modules={},scale="scale",a6="a6",a7="a7")
        (d/"summary.json").write_text(json.dumps(meta))
    return (study,s,ep.digest(s/"summary.json"),r,ep.digest(r/"summary.json"),path), ledger


class EndpointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        roots = patch.object(ep,"ROOT",self.root)
        roots.start()
        self.addCleanup(roots.stop)

    def run_study(self, study):
        args, ledger = fixture(self.root,study)
        with patch.object(ep.scale_account,"audit",return_value=ledger):
            return ep.audit(*args)

    def test_all_protocols(self):
        studies = {i:self.run_study(i) for i in (9,8,7,5,4,3)}
        rows = ep.merge(studies)
        self.assertEqual([len(studies[i]) for i in sorted(studies)], [24,32,36,32,32,16])
        self.assertEqual(len(rows),172)
        self.assertEqual(rows[0]["study"],3)
        self.assertEqual(sum(r["selected"] for r in rows),40)
        self.assertEqual(sum(r["suffix_gpu_s"] is not None for r in rows),40)
        for r in rows:
            self.assertEqual((r["train_ce"], r["select_ce"]), ("0.3","0.5"))
            if r["recheck_status"] == "not_scheduled":
                self.assertTrue(all(r["recheck_"+f] is None for f in ep.METRICS))
            else:
                self.assertEqual(r["recheck_invisible_vis_alarm"],"0")
                self.assertEqual(r["recheck_ce"],"0.4")
            if r["step"] == r["fork"]:
                self.assertEqual(r["metric_mode"],"new" if r["study"] == 5 else "original")
        self.assertEqual({r["step"] for r in studies[8] if r["recheck_status"] == "fixed"},{576})
        self.assertEqual({r["step"] for r in studies[9] if r["recheck_status"] == "fixed"},{672})
        self.assertEqual({r["step"] for r in studies[5] if r["recheck_status"] == "chosen"},{768})
        self.assertFalse(any(r["mode"] in ("new","replay","camera") for r in studies[7]+studies[4]))

    def test_shared_endpoint_conflicts(self):
        studies = {i:self.run_study(i) for i in (3,5)}
        row = studies[5][0]
        row["train_hit"] = "0.0"
        with self.assertRaisesRegex(ValueError,"inconsistent shared"):
            ep.merge(studies)
        row["checkpoint_sha256"] = sha("wrong")
        with self.assertRaisesRegex(ValueError,"conflicting shared"):
            ep.merge(studies)

    def test_hashes_and_choice(self):
        (i,s,h,r,j,path), _ = fixture(self.root,3)
        for a,b in ((j,j),(h,h)):
            with self.assertRaisesRegex(ValueError,"summary SHA"):
                ep.audit(i,s,a,r,b,path)
        rev = ep.read(r/"summary.json")
        rev["choice"] = sha("wrong")
        with self.assertRaisesRegex(ValueError,"choice link"):
            ep.receipt(i,s,ep.read(s/"summary.json"),rev)
        (s/"training.csv").write_text("broken")
        with self.assertRaisesRegex(ValueError,"digest training"):
            ep.audit(i,s,h,r,j,path)

    def test_no_supplemental_or_duplicate(self):
        (_,s,_,r,_,_), _ = fixture(self.root,9)
        c = ep.read(s/"balance_choices.json")
        expected = set(map(tuple,c["required"]))
        rows = ep.table(r/"metrics.csv")
        for altered in (rows[:-1],rows+[rows[0]],rows+[dict(rows[0],step=576)]):
            write(r/"metrics.csv",altered)
            with self.assertRaisesRegex(ValueError,"endpoints"):
                ep.metrics(r/"metrics.csv","a6_recheck",expected)
        c["required"].append(["t320","matched",576])
        with self.assertRaisesRegex(ValueError,"unexpected recheck"):
            ep.release(9,c)

    def test_invalid_panel_units(self):
        (_,s,_,r,_,_), _ = fixture(self.root,3)
        expected = set(map(tuple,ep.read(s/"scale_choices.json")["required"]))
        rows = ep.table(r/"metrics.csv")
        for changes in (dict(n=192),dict(route="pool"),dict(cohort="a6_select"),dict(ce="nan"),
                        dict(loc_ce=-1),dict(hit=.34567),dict(visible_singles=50),dict(normal_vis_alarm=145)):
            write(r/"metrics.csv",[dict(rows[0],**changes),*rows[1:]])
            with self.assertRaises(ValueError):
                ep.metrics(r/"metrics.csv","a6_recheck",expected)

    def test_ledger_tampering(self):
        args, ledger = fixture(self.root,8)
        with patch.object(ep.scale_account,"audit",return_value=ledger):
            for change in (dict(selected=2),dict(nonzero_lr=10),dict(suffix_gpu_s=5),dict(images=42)):
                write(args[-1],[dict(ledger[0],**change),*ledger[1:]])
                with self.assertRaisesRegex(ValueError,"ledger differs"):
                    ep.audit(*args)

    def test_recheck_source_binding(self):
        (_,s,_,r,_,_), _ = fixture(self.root,4)
        c = ep.read(s/"view_choices.json")
        _,refs,required = ep.release(4,c)
        rows = ep.table(r/"sources.csv")
        idx = next(i for i,v in enumerate(rows) if v["reused"] == "0")
        for change in (dict(reused=1),dict(label="wrong"),dict(checkpoint_sha256=sha("wrong"))):
            altered = list(rows)
            altered[idx] = dict(rows[idx],**change)
            write(r/"sources.csv",altered)
            with self.assertRaisesRegex(ValueError,"recheck"):
                ep.sources(r,"recheck",c,refs,required,4)
