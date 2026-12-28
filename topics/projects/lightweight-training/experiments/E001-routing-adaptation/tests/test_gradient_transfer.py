"""Synthetic A10d tests. No access to panel manifests, predictions or selection receipts."""
from contextlib import redirect_stderr
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from lt import gradient_transfer as gt


def trial(answer, scores, winner=None, reverse=False):
    ids = list(gt.CODES)+[gt.NONE]
    if reverse:
        ids.reverse()
    letters = list("ABCDEFGHI")
    q = dict(letters=letters,option_ids=dict(zip(letters,ids)),semantic_answer=answer,
             target=ids.index(answer))
    pred = "?" if winner is None else letters[ids.index(winner)]
    p = dict(pred=pred,option_order=ids,logits=[scores.get(code,0.) for code in ids])
    observation = dict(type_alarm=winner is not None and winner!=gt.NONE,
                       type_invalid=winner is None,type_hit=winner==answer,
                       vis_alarm=False,singles=False,type_strict=False)
    return gt.item(q,p,observation)


def inventory(stage):
    rows = []
    for a in gt.gc.NETS:
        for m in (gt.gc.BASE,*gt.MODES):
            plan = gt.gc.fp if m==gt.gc.BASE else gt.gc.gp
            label = plan.plan(stage,a,m,gt.STEP)["label"]
            rows.append(dict(arch=a,mode=m,step="384",label=label,stage=stage,
                             reused=str(int(m==gt.gc.BASE)),run="r-"+label,checkpoint_sha256="h-"+label))
    weights = [[r["arch"],r["mode"],384,r["checkpoint_sha256"]] for r in rows]
    frozen = dict(required=[v[:3] for v in weights],selected_weights=weights)
    return rows,frozen


class Transfer(unittest.TestCase):
    def test_ranks_and_rejection(self):
        values = {"AK":4.,"YW":2.,"BX":0.,"HS":3.,gt.NONE:8.}
        item = trial("AK",values,gt.NONE)
        # Four other common candidates tied at zero, one larger than both rare candidates.
        gt.expect(item,YW_win=.8,BX_win=.4,true_win=1.,type_null=True,type_hit=False)
        self.assertAlmostEqual(item["rare_win"],.6)
        self.assertEqual(item,trial("AK",values,gt.NONE,True))
        self.assertEqual(item["rare_win"],trial("AK",dict(values,AK=-100),gt.NONE)["rare_win"])
        bad = trial("AK",values)
        gt.expect(bad,type_invalid=True,type_alarm=False,type_null=False)
        tied = trial("YW",{}, "YW")
        self.assertNotIn("rare_win",tied)
        gt.expect(tied,true_win=.5,type_hit=True)
        self.assertAlmostEqual(tied["type_conditional_ce"],math.log(8))
        neg = trial(gt.NONE,values,"YW")
        gt.expect(neg,type_rare=True,type_alarm=True,type_null=False)
        self.assertNotIn("true_win",neg)
        self.assertAlmostEqual(neg["YW_win"],4/6)

    def test_paired_counts(self):
        x = np.tile([1.,0.,0.,0.],6)
        y = np.tile([0.,1.,1.,0.],6)
        w = gt.gc.recall.product_counts(np.repeat(np.arange(6),4),draws=100)
        item = gt.estimate(x,y,w,6,True)
        gt.expect(item,up=12,down=6,before_count=6,after_count=12,delta=.25,lo=.25,hi=.25,draws=100)
        gt.expect(gt.estimate(x,y,w,5,True),lo=None,hi=None,draws=0)
        gt.expect(gt.estimate(x[:23],y[:23],w[:,:23],6,True),lo=None,hi=None,draws=0)
        gt.expect(gt.estimate(x[:0],y[:0],w[:,:0],0,True),before=None,delta=None,up=None)
        with self.assertRaisesRegex(ValueError,"binary"):
            gt.estimate(x+.5,y,w,6,True)

    def test_complete_panel_and_empty_group(self):
        rows = []
        for i in range(48):
            state = ("normal","visible","invisible","visible")[i%4]
            answer = "AK" if state=="visible" else gt.NONE
            rows.append(dict(group_id=i,category=i//4,visibility=state,
                             questions=dict(type=dict(semantic_answer=answer))))
        w = gt.gc.recall.product_counts([r["category"] for r in rows],draws=40)
        values = {}
        for a in gt.gc.NETS:
            for m in (gt.gc.BASE,*gt.MODES):
                scores = {} if m==gt.gc.BASE else {"YW":-2.,"BX":-1.}
                values[a,m] = [trial(r["questions"]["type"]["semantic_answer"],scores,gt.NONE) for r in rows]
        data = list(gt.compare(rows,w,values))
        self.assertEqual(len(data),172)
        for r in data:
            self.assertEqual(r["stage"],"recheck")
            if r["subset"]=="visible_rare":
                gt.expect(r,n=0,products=0,before=None,after=None,draws=0)
            if r["subset"]=="visible_other" and r["metric"]=="rare_win":
                gt.expect(r,before=.5,after=0.,delta=-.5,global_n=8,div_n=8,pool_n=8,draws=40)
        with self.assertRaisesRegex(ValueError,"identity"):
            gt.groups(rows+[rows[0]])

    def test_sources(self):
        with self.assertRaisesRegex(ValueError,"accepted sources"):
            gt.source_index(*inventory("select"))
        rows,frozen = inventory("recheck")
        self.assertEqual(len(gt.source_index(rows[::-1],frozen)),6)
        for key,val in (("step","96"),("stage","select"),("checkpoint_sha256","different"),
                        ("label","wrong"),("reused","0"),("run",rows[1]["run"])):
            with self.assertRaises(ValueError):
                gt.source_index([dict(rows[0],**{key:val}),*rows[1:]],frozen)
        frozen["required"].pop()
        with self.assertRaisesRegex(ValueError,"384"):
            gt.source_index(rows,frozen)

    def test_cli_rejects_select_only(self):
        old = ["gradient_transfer","--selection","select","--sha256","sha","--out","out"]
        with patch.object(gt.sys,"argv",old),redirect_stderr(io.StringIO()) as err, \
             patch.object(gt,"accepted") as accepted,patch.object(gt.gc,"cohort") as cohort:
            with self.assertRaises(SystemExit) as output:
                gt.main()
            self.assertEqual(output.exception.code,2)
            self.assertIn("--recheck",err.getvalue())
            accepted.assert_not_called()
            cohort.assert_not_called()

    def test_stage_guard(self):
        with patch.object(gt,"ROOT",Path("/tmp")),patch.object(gt,"digest",return_value="accepted") as digest, \
             patch.object(gt,"read",return_value={"stage":"select"}) as read,patch.object(gt,"records") as tables:
            path = Path("/tmp/scores/synthetic")
            other = path.with_name("recheck")
            for invalid in (None,path):
                with self.assertRaisesRegex(ValueError,"recheck only"):
                    gt.accepted(path,invalid,"accepted")
            digest.assert_not_called()
            with self.assertRaisesRegex(ValueError,"receipt hash"):
                gt.accepted(path,other,"not accepted")
            read.assert_not_called()
            with self.assertRaisesRegex(ValueError,"stage"):
                gt.accepted(path,other,"accepted")
            read.assert_called_once_with(other/"summary.json")
            tables.assert_not_called()

    def test_recheck_uses_only_frozen_receipt(self):
        gc = gt.gc
        sel,d = Path("/tmp/scores/select"),Path("/tmp/scores/recheck")
        rows,frozen = inventory("recheck")
        frozen.update(version=gc.gp.VERSION,panels=gc.fp.LOCK,anchor=gc.rp.ANCHOR_SHA,
                      preregistration=gc.gp.PLAN_SHA,training=gc.gp.TRAIN_SHA,branches="sha",
                      a6_choices=gc.fn.CHOICE,a6_summary=gc.A6_SUMMARY)
        files = ("branches.json","sources.csv","metrics.csv","points.csv","comparisons.csv")
        report = dict(stage="recheck",panel=gc.fp.LOCK["a6_recheck"],version=gc.gp.VERSION,
                      modules={},a6=gc.fn.CHOICE,a6_recheck=gc.fn.RECHECK,training=gc.gp.TRAIN_SHA,
                      preregistration=gc.gp.PLAN_SHA,seed=gc.fc.SEED,draws=gc.fc.DRAWS,tolerance=gc.fn.TOL,
                      choice="choice",max_error=0.,outputs=dict.fromkeys(files,"sha"))
        readable = {sel/gc.RECEIPT:frozen,d/"summary.json":report}
        hashes = {d/f:"sha" for f in files}
        hashes.update({sel/gc.RECEIPT:"choice",d/"summary.json":"summary"})
        with patch.object(gt,"ROOT",Path("/tmp")),patch.object(gt,"digest",side_effect=hashes.__getitem__), \
             patch.object(gt,"read",side_effect=readable.__getitem__),patch.object(gc,"modules",return_value={}), \
             patch.object(gt,"records",return_value=rows) as tables,patch.object(gc,"audit_receipt") as audit:
            picked,h = gt.accepted(sel,d,"summary")
            self.assertEqual((len(picked),h),(6,"choice"))
            report["choice"] = "different"
            with self.assertRaisesRegex(ValueError,"choice receipt"):
                gt.accepted(sel,d,"summary")
            report["panel"] = gc.fp.LOCK["a6_select"]
            with self.assertRaisesRegex(ValueError,"panel"):
                gt.accepted(sel,d,"summary")
            tables.assert_called_once_with(d/"sources.csv")
            audit.assert_not_called()

    def test_native_crosscheck(self):
        r = dict(arch="t320",mode="negative",subset="normal",metric="type_alarm",n=4,before=.25,after=0.)
        points = [dict(r,step="384",mean=0.),dict(r,mode="original",step="384",mean=.25)]
        gt.crosscheck([r],points)
        with self.assertRaisesRegex(ValueError,"mismatch"):
            gt.crosscheck([dict(r,after=.5)],points)

    def test_layout_pairing(self):
        labels = [*gt.CODES,gt.NONE]
        q = dict(letters=list("ABCDEFGHI"),option_ids=dict(zip("ABCDEFGHI",labels)),
                 target=0,semantic_answer=labels[0])
        rows = [dict(questions=dict(type=q),group_id="synthetic")]
        layouts = [dict(panel=gt.PANEL,route="global",slots=[1,2],positions=[1,2,3])]
        predictions = [dict(panel=gt.PANEL,pred="I",option_order=labels,logits=[0.]*9) for _ in range(3)]
        cfg = dict(gt.gc.gp.plan("recheck","m512","negative",384),
                   init_sha256="checkpoint",fit_choice_sha256="choice",manifests=gt.gc.rp.expected("recheck"))
        src = dict(run="synthetic",label=cfg["label"],arch="m512",mode="negative",step="384",
                   stage="recheck",checkpoint_sha256="checkpoint",
                   evidence="sha",config="sha",weights="model",prediction_sha256="prediction")
        receipt = cfg,{"pred.jsonl":{"sha256":"prediction"}}
        obs = dict(type_alarm=False,type_invalid=False,type_hit=False,
                   vis_alarm=False,singles=False,type_strict=False)
        def lines(items):
            return io.StringIO("".join(json.dumps(r)+"\n" for r in items))
        locks = {}
        files = {"config.json":cfg,"result.json":{"weights":"model"}}
        with patch.object(gt,"digest",return_value="sha"),patch.object(gt,"read",side_effect=lambda p:files[p.name]), \
             patch.object(gt.gc.fr,"receipt",return_value=receipt) as admit, \
             patch.object(gt.gc.fr,"triplet",return_value=obs) as triplet, \
             patch.object(gt.gzip,"open",side_effect=lambda *args:lines(layouts)), \
             patch.object(Path,"open",side_effect=lambda *args:lines(predictions)) as opened:
            with self.assertRaisesRegex(ValueError,"stage"):
                gt.replay(dict(src,stage="select"),rows,locks,"choice")
            with self.assertRaisesRegex(ValueError,"fit_choice_sha256"):
                gt.replay(src,rows,locks,"different")
            for k,v in (("manifests",gt.gc.rp.expected("select")),("panels",["a6_select"]),("fit_stage","select")):
                with patch.dict(cfg,{k:v}),self.assertRaisesRegex(ValueError,k):
                    gt.replay(src,rows,locks,"choice")
            admit.assert_not_called()
            opened.assert_not_called()
            result, = gt.replay(src,rows,locks,"choice")
            self.assertEqual(triplet.call_args.args[4:6],(0,0))
            gt.expect(result,type_null=True,rare_win=.5,true_win=.5)
            layouts[0]["slots"]=[1,3]
            with self.assertRaisesRegex(ValueError,"drift"):
                gt.replay(src,rows,locks,"choice")
            layouts[0]["panel"]="a6_select"
            with self.assertRaisesRegex(ValueError,"panel"):
                gt.replay(src,rows,locks,"choice")


if __name__=="__main__":
    unittest.main()
