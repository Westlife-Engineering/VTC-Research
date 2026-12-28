"""Synthetic DScale8c. No real manifests, prediction files or training runs."""
from pathlib import Path
import io
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt import rate_scale_interaction as ri


def release(study):
    module, _ = ri.STUDIES[study]
    decisions = []
    for a in module.NETS:
        for m in module.MODES:
            # Both arms share the fork for m512, once for each study.
            t = 384 if a == "m512" or m == "new" else (672 if study == 3 else 480)
            decisions.append(dict(arch=a, mode=m, step=t, selected=1))
    hashes = {k:ri.fr.sha([study,*k]) for k in module.candidates()}
    grid = [dict(row,step=t,selected=int(row["step"]==t)) for row in decisions for t in module.STEPS]
    receipt = dict(grid=grid, decisions=decisions, candidate_weights=[[*k,v] for k,v in hashes.items()],
                   **module.release(decisions, hashes))
    sources = []
    for a,m,t,h in receipt["selected_weights"]:
        phase = m
        extra = {}
        if study == 8:
            extra["rate_mode"] = ri.rc.RATE_MODE[a]
            if t == 384 and a != "m1536":
                phase = "fast"
        sources.append(dict(arch=a, mode=m, step=str(t), phase=phase, stage="recheck", checkpoint_sha256=h,
                            reused=str(int(t==384)), **extra))
    return receipt,sources


def synthetic():
    rows = []
    for p in range(24):
        for i in range(24):
            state = "visible" if i < 12 else ("normal" if i < 17+2*(p%2) else "invisible")
            rows.append(dict(category=p, visibility=state, group_id=len(rows), view_id=len(rows),
                             object_id=len(rows)))
    rng = np.random.default_rng(20261228)
    data, cells, decisions = {}, {}, {}
    for s,(module,_) in ri.STUDIES.items():
        receipt,sources = release(s)
        cells[s],_ = ri.mapping(s,receipt,sources)
        decisions[s] = receipt["decisions"]
        data[s] = {}
        for key in sorted(set(module.endpoints(decisions[s]).values())):
            values = {f:rng.integers(0,2,576).astype(float) for f in
                      ("vis_hit","type_hit","loc_hit","type_strict","loc_strict","vis_alarm")}
            for f in ("vis_ce","type_ce","loc_ce","brier","confidence","invalid","menu_hit","vis_score"):
                values[f] = rng.random(576)
            for f in ("ce","hit"):
                values[f] = sum(values[p+"_"+f] for p in ri.fp.SINGLES)/3
            values["singles"] = (values["hit"]==1).astype(float)
            values["joint_strict"] = values["type_strict"]*values["loc_strict"]
            data[s][key] = values
    needed = {s:{k:data[s][k] for k in set(cells[s].values())} for s in ri.STUDIES}
    return rows,data,needed,cells,decisions


def as_strings(rows):
    return [{k:str(v) if v is not None else "" for k,v in row.items()} for row in rows]


def fake_bundle(root, study, rows, full, weights):
    """Create synthetic registration, release, report, and metrics up to the triplet reader."""
    module,probe = ri.STUDIES[study]
    runs, scores = root/"runs", root/"scores"
    folder = scores/f"recheck{study}"
    folder.mkdir(parents=True)
    receipt,sources = release(study)
    path = scores/f"lock{study}"/module.RECEIPT
    path.parent.mkdir()
    origin = scores/("a6/choices.json" if study == 3 else "a7/rate_choices.json")
    origin.parent.mkdir()
    originals, branches = {}, {}
    meta = ri.sc.sf.st if study == 3 else ri.rc.sf
    for a in ri.NETS:
        parent,h = meta.ORIGINAL[a]
        for m in ri.ARMS:
            name = f"DScale{study}-{m}-{a}"
            summary = dict(label=name,arch=a,lr=ri.LR[study],schedule="constant",steps=288,
                           measured_changes=288,full_steps=672,full_nonzero_lr=672)
            prefix = dict(parent=parent,step=384,evidence_sha256=h,opt="o",scheduler="s",stream="id")
            prefixes = {str(t):dict(events=8*t, questions=24*t, objects=8*(t if m=="new" else 384),
                                    input_trace="common" if t==384 else m) for t in ri.sc.STEPS}
            evidence = dict(prefix=prefix,prefixes=prefixes,checkpoints={},
                            manifest=ri.rc.sf.SUFFIX[f"scale_{m}_2304"])
            branches[name] = dict(summary=summary,evidence=evidence)
    for r in sources:
        a,m,t = r["arch"],r["mode"],int(r["step"])
        if a not in ri.NETS or m=="camera":
            r.update(label="",parent="",run="",config="",weights="")
            continue
        raw = (ri.fp if study == 3 else ri.rp) if t==384 else probe
        cfg = raw.plan("recheck",a,r["phase"],t)
        run = cfg["label"]
        parent = meta.ORIGINAL[a][0] if t==384 else cfg["fit_owner"]
        init = runs/parent/f"step-{t:05d}.pt"
        init.parent.mkdir(exist_ok=True)
        # fr.sha serializes this list with compact separators.
        import json
        init.write_text(json.dumps([study,a,m,t],separators=(",",":")))
        model = ri.fr.sha([run])
        if t==384:
            originals[run] = r["checkpoint_sha256"]
            for mode in ri.ARMS:
                branches[f"DScale{study}-{mode}-{a}"]["evidence"]["prefix"].update(
                    checkpoint=r["checkpoint_sha256"],weights=model)
        else:
            branches[parent]["evidence"]["checkpoints"][str(t)] = dict(
                file=r["checkpoint_sha256"],model=model,candidate=True,run=parent)
        cfg.update(init=str(init),parents=[parent],side=448,slots=[0],k=64,ref_k=[16],taps=[16],
                   micro_eval=3,seed=42,deterministic=True,require_cache=True,
                   fields=list(ri.fp.SINGLES),routes=list(ri.fp.ROUTES))
        (runs/run).mkdir()
        ri.new(runs/run/"config.json",cfg)
        ri.new(root/(run+".json"),dict(label=run,run_id=run,split=[ri.PANEL],acceptance=dict(weights=model)))
        r.update(label=run,parent=parent,run=run,config=ri.digest(runs/run/"config.json"),weights=model)
    ri.new(origin,dict(evaluations=originals))
    ri.new(folder/"branches.json", branches)
    ri.fc.save(folder,"sources",sources)
    a6 = scores/"a6"
    receipt.update(a6=str(a6),a6_choices=ri.digest(a6/"choices.json"),version=probe.VERSION,
                   preregistration=probe.PLAN_SHA,panels=ri.fp.LOCK,branches=ri.digest(folder/"branches.json"))
    extra, high = {}, {}
    if study==8:
        receipt.update(a7=str(origin),a7_choices=ri.digest(origin))
        high.update(a7=ri.digest(origin))
        extra.update(rate_mode="fast",lr=ri.LR[study])
        (folder/"cost.csv").write_text("test")
    ri.new(path,receipt)
    ri.fc.save(folder,"metrics",[dict(arch=a, mode=m, step=t, **extra, **ri.fc.line(rows,v,ri.PANEL,"all"))
                                 for (a,m,t),v in full.items()])
    ri.fc.save(folder,"comparisons",module.paired(full,rows,receipt["decisions"],weights))
    ri.new(folder/"summary.json", dict(stage="recheck",version=probe.VERSION,modules=module.modules(),
           seed=20261228,draws=2000,command=["--recheck",str(path)],choice=ri.digest(path),
           outputs={p.name:ri.digest(p) for p in folder.iterdir()},a6=receipt["a6_choices"],**high))
    return folder,ri.digest(folder/"summary.json")


class Interaction(unittest.TestCase):
    def setUp(self):
        self.rows,self.full,self.data,self.cells,self.choices = synthetic()
        self.state,_ = ri.scale_ranking.panel(self.rows)
        self.weights = ri.fc.product_matrix([r["category"] for r in self.rows],draws=32)

    def compare(self):
        return ri.compare(self.data,self.cells,self.state,self.weights)

    def test_original_schemas(self):
        out, refs = self.compare()
        self.assertEqual(len(ri.ec.index(out,ri.ec.KEY)),294)
        for s,(module,_) in ri.STUDIES.items():
            table = as_strings(module.paired(self.full[s],self.rows,self.choices[s],self.weights))
            ri.ec.crosscheck(refs[s],table)
            row = next(r for r in table if r["arch"] == "t320" and r["metric"] == "vis_alarm"
                       and r["policy"] == "chosen" and r["contrast"] == "new_minus_replay")
            row["hi"] = "100"
            with self.assertRaisesRegex(ValueError,"hi drift"):
                ri.ec.crosscheck(refs[s],table)

    def test_shared_origin_zero_and_distinct_rates(self):
        for s in ri.STUDIES:
            self.assertEqual(self.cells[s]["m512","new","chosen"], ("m512","original",384))
            self.assertEqual(self.cells[s]["m512","replay","chosen"], ("m512","original",384))
            self.assertEqual(len(self.data[s]), 7)
        rows = ri.ec.index(self.compare()[0],ri.ec.KEY)
        k = ("chosen","ce","all")
        zero = rows[("m512","rate_interaction",*k)]
        self.assertEqual([zero[f] for f in ("before","after","delta","lo","hi")],[0]*5)
        baseline = rows["m512","rate_original","384","ce","all"]
        self.assertNotEqual(baseline["delta"],0)
        for m in ("new","replay"):
            self.assertEqual(rows[("m512","rate_"+m,*k)]["delta"],baseline["delta"])
        self.assertEqual(zero["d8_t320_replay_step"],480)
        self.assertEqual(zero["d3_t320_replay_step"],672)
        # Also support a zero high-rate contrast with a nonzero original-rate effect.
        self.cells[8]["t320","replay","chosen"] = ("t320","original",384)
        del self.data[8]["t320","replay",480]
        rows = ri.ec.index(self.compare()[0],ri.ec.KEY)
        r = rows[("t320","rate_interaction",*k)]
        self.assertEqual(r["after"],0)
        self.assertNotEqual(r["before"],0)
        self.assertEqual(r["delta"],-r["before"])

    def test_2000_common_draws_and_weighted_subset(self):
        self.weights = ri.fc.product_matrix([r["category"] for r in self.rows])
        out = ri.ec.index(self.compare()[0],ri.ec.KEY)
        draws = np.random.default_rng(20261228).multinomial(24,np.full(24,1/24),size=2000)
        for metric,subset in (("ce","all"),("vis_alarm","normal"),("singles","visible")):
            mask = np.ones(len(self.rows),bool) if subset=="all" else self.state==subset
            changes = {}
            for a in ri.NETS:
                def difference(m):
                    return self.data[8][a,m,576][metric]-self.data[3][a,m,576][metric]
                changes[a] = difference("new")-difference("replay")
            changes[ri.CROSS] = changes["t320"]-changes["m512"]
            for arch,v in changes.items():
                record = out[arch,"rate_interaction","576",metric,subset]
                sums = (v*mask).reshape(24,24).sum(1)
                counts = mask.reshape(24,24).sum(1)
                bounds = np.quantile((draws@sums)/(draws@counts),[.025,.975])
                np.testing.assert_allclose([record["lo"],record["hi"]],bounds,atol=1e-13)
                self.assertAlmostEqual(record["delta"],v[mask].mean())
                self.assertIsNone(record["up"])
            if subset != "all":
                row = out["m512","rate_new","576",metric,subset]
                self.assertAlmostEqual(row["up"]-row["down"],row["delta"]*row["n"])

    def test_reject_changed_release_or_phase(self):
        receipt,sources = release(8)
        fast = next(r for r in sources if r["arch"]=="m512" and r["mode"]=="original")
        fast["phase"] = "original"
        with self.assertRaisesRegex(ValueError,"source mapping"):
            ri.mapping(8,receipt,sources)
        fast["phase"] = "fast"
        with self.assertRaisesRegex(ValueError,"source mapping"):
            ri.mapping(8,receipt,sources+[fast])
        receipt["decisions"][2]["step"] = 576
        with self.assertRaisesRegex(ValueError,"choice release"):
            ri.mapping(8,receipt,sources)

    def test_reject_wrong_coverage_or_metric(self):
        table = as_strings([dict(arch=a,mode=m,step=t,rate_mode="fast",lr=.0002,
                                 **ri.fc.line(self.rows,v,ri.PANEL,"all"))
                            for (a,m,t),v in self.data[8].items()])
        ri.check_metrics(8,self.data[8],self.rows,table)
        table[0]["normal_singles"] = "-1"
        with self.assertRaisesRegex(ValueError,"metrics drift"):
            ri.check_metrics(8,self.data[8],self.rows,table)
        del self.data[8]["m512","new",576]
        with self.assertRaisesRegex(ValueError,"endpoint coverage"):
            self.compare()

    def test_digest_guard_precedes_run_reads(self):
        with TemporaryDirectory() as tmp, patch.object(ri,"ROOT",Path(tmp)):
            d = ri.ROOT/"scores"/"recheck"
            d.mkdir(parents=True)
            files = {}
            for f in ("metrics.csv","comparisons.csv","branches.json","sources.csv","cost.csv"):
                (d/f).write_text("test")
                files[f] = ri.digest(d/f)
            ri.new(d/"summary.json", dict(version=ri.rc.PROBE.VERSION, stage="recheck", seed=20261228,
                                         draws=2000, modules=ri.rc.modules(), outputs=files))
            with self.assertRaisesRegex(ValueError,"SHA"):
                ri.bundle(8,d,"0"*64,{})
            (d/"comparisons.csv").write_text("drift")
            with self.assertRaisesRegex(ValueError,"recheck evidence"):
                ri.bundle(8,d,ri.digest(d/"summary.json"),{})

    def test_two_bundles_and_deduplicated_origins(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"runs").mkdir()
            data = {s:fake_bundle(root,s,self.rows,self.full[s],self.weights) for s in ri.STUDIES}
            a7 = root/"scores/a7/rate_choices.json"
            out = root/"scores/replay"
            def endpoint(key, source, choice, probe, rows, locks):
                self.assertEqual(probe.plan("recheck",*key)["label"],source["label"])
                s = 3 if probe in (ri.fp,ri.sc.sp) else 8
                if key[2]==384:
                    self.assertEqual(choice, a7 if s==8 else root/"scores/a6/choices.json")
                return self.full[s][key[0],source["mode"],key[2]], dict(source)
            with patch.multiple(ri,ROOT=root,REGISTER=root,disk=lambda:None), \
                 patch.multiple(ri.rc.sf,CHOICE=a7,CHOICE_SHA=ri.digest(a7)), \
                 patch.object(ri.scale_ranking,"SHA",data[3][1]), \
                 patch.object(ri.sc,"cohort",return_value=(self.rows,self.weights)), \
                 patch.object(ri.ec,"endpoint",side_effect=endpoint) as reader, \
                 redirect_stdout(io.StringIO()) as log:
                ri.run(data,out)
            self.assertEqual(reader.call_count,14)
            self.assertEqual(ri.read(out/"summary.json")["crosschecked"],{"3":286,"8":308})
            self.assertEqual(len(ri.ec.table(out/"comparisons.csv")),294)
            self.assertEqual(log.getvalue().strip(), f"{out} {ri.digest(out/'summary.json')}")


if __name__ == "__main__":
    unittest.main()
