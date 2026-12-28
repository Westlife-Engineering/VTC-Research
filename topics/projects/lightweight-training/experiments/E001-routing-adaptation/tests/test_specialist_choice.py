"""A13 scoring tests. Synthetic rows only, with no worker or registration access."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import specialist_choice as sc
from lt.score_io import NONE


def fixture():
    y = np.array(["visible","visible","normal","invisible"]*4)
    rows = [dict(visibility=s,group_id=str(i),category=i//4) for i,s in enumerate(y)]
    w = sc.gc.recall.product_counts([r["category"] for r in rows],draws=32)
    data,parts,parents = {},{},{}
    wins = {("m512","wide"):("slow",48), ("m512","div"):("base",96),
            ("t320","wide"):("base",192), ("t320","div"):("slow",192)}
    for k in sc.candidates():
        a,r,m,t = k
        parent = tuple(k) if t else (a,"start")
        parents[k] = dict(run="train-"+a+m,weights=sc.fr.sha(["weights",*parent]),sha256=sc.fr.sha(parent))
        hit = (y == "visible").astype(float)
        d = {f:hit.copy() for f in ("vis_alarm","type_alarm","loc_alarm","singles","type_hit","loc_hit",
                                   "type_strict","loc_strict","joint_strict","hit","brier","confidence",
                                   "menu_hit","vis_score")}
        d.update({f:np.zeros(len(y)) for f in ("vis_invalid","type_invalid","loc_invalid","invalid")})
        if t:
            d["singles"][::4] = 0
        else:
            d["singles"][1::4] = 0
        x = np.zeros((len(y),8))
        x[:,0] = 0. if not t else 2.+(a == "t320")+(r == "wide")+(a == "t320" and r == "wide")
        if t and (m,t) != wins[a,r]:
            x[:,0] += 1.
        x[:,1] = x[:,2] = .2
        x[:,3] = x[:,4] = hit
        x[:,5] = x[:,:3].sum(1)
        x[:,6] = x[:,3:5].sum(1)
        x[:,7] = x[:,5]+x[:,6]
        d.update(ce=x[:,7].copy(),vis_ce=x[:,0]*3,type_ce=(x[:,1]+x[:,3])*3,loc_ce=(x[:,2]+x[:,4])*3)
        data[k],parts[k] = d,x
    return rows,w,data,parts,parents


def example():
    ref = dict(meta=dict(name="pool",hw=[16,16],k=16,grid=[4,4]),idx=[g[0] for g in sc.POOL],
               sources=deepcopy(sc.POOL),feature_sha256="1"*64)
    idx = list(range(16))
    query = dict(meta=dict(name="wide",hw=[16,16],k=16),idx=idx,sources=[[x] for x in idx],feature_sha256="2"*64)
    layout = dict(panel=sc.sp.ANCHOR,id=1,index=0,view_id="v",route="wide",positions=["pos"]*3,slots=[ref,query])
    row = dict(group_id="g",view_id="v",support_view_ids=["s"],object_id="o",questions={},visibility="visible")
    pred = []
    for field in sc.fr.SINGLES:
        ids = ["Yes","No"] if field=="vis" else ["a","b",NONE]
        letters = list("ABC"[:len(ids)])
        row["questions"][field] = dict(question_id=field,letters=letters,option_ids=dict(zip(letters,ids)),
                                       target=0,answer="A",prompt=field)
        pred.append(dict(run_id="run",adapter="adapter",panel=sc.sp.ANCHOR,index=0,layout_id=1,route="wide",
                         view_id="v",group_id="g",object_id="o",support_view_ids=["s"],field=field,
                         question_id=field,prompt_sha256=sc.sha256(field.encode()).hexdigest(),kq=16,kr=[16],
                         kextra=0,length=122,target=0,first_id=32,pred="A",option_order=ids,
                         logits=[1.]+[0.]*(len(ids)-1),ce=math.log(1.+(len(ids)-1)*math.exp(-1))))
    h = sc.fr.sha(["v","wide",["s"],list(sc.fr.SINGLES),[122]*3,layout["slots"]])
    return row,layout,pred,{"wide":[h]}


class SpecialistChoice(unittest.TestCase):
    def test_tie_order_no_start_or_extra_rechecks(self):
        rows,w,data,_,parents = fixture()
        weights = w[1:]/len(rows)
        grid,decisions = sc.choose(data,weights)
        self.assertEqual((len(data),len(grid),len(decisions)),(28,24,4))
        self.assertEqual(sum(v["rate_selected"] for v in grid),8)
        self.assertEqual([sc.key(v)[2:] for v in decisions],
                         [("slow",48),("base",96),("base",192),("slow",192)])
        lock = sc.release(decisions,{k:v["sha256"] for k,v in parents.items()})
        self.assertEqual(len(lock["required"]),14)
        self.assertEqual(len(lock["evaluations"]),14)
        self.assertNotIn(["m512","wide","base",48],lock["required"])
        self.assertEqual(sum(v["search_steps"] for v in sc.costs(dict(lock,decisions=decisions))),1536)
        for k,d in data.items():
            d["ce"][:] = float(k[3]>0)
        grid,decisions = sc.choose(data,weights)
        self.assertTrue(all(sc.key(v)[2:] == ("base",48) and v["frequency"] == 1. for v in decisions))
        data["m512","wide","base",48]["ce"] += 1.
        self.assertEqual(sc.key(sc.choose(data,weights)[1][0])[2:],("slow",48))
        with self.assertRaises(ValueError):
            sc.endpoints([*decisions[:3],decisions[0]])
        del data["m512","wide","slow",48]
        with self.assertRaisesRegex(ValueError,"incomplete"):
            sc.choose(data,weights)

    def test_comparisons(self):
        rows,w,data,parts,_ = fixture()
        _,decisions = sc.choose(data,w[1:]/len(rows))
        y = np.asarray([r["visibility"] for r in rows])
        stats = {k:sc.pc.estimates(y,data[k],parts[k],w) for k in set(sc.endpoints(decisions).values())}
        effects = list(sc.comparisons(stats,y,decisions))
        def find(arch,name,metric="ce",subset="all"):
            row, = [x for x in effects if x["arch"]==arch and x["contrast"]==name and x["policy"]=="chosen"
                    and x["metric"]==metric and x["subset"]==subset]
            return row
        for a,expected in (("m512",1.),("t320",2.),("t320-m512",1.)):
            row = find(a,"change_in_wide_minus_div")
            for f in ("delta","lo","hi"):
                self.assertAlmostEqual(row[f],expected)
            self.assertIsNone(row["up"])
        row = find("m512","div_minus_start","singles","visible")
        self.assertEqual((row["n"],row["up"],row["down"]),(8,4,4))
        self.assertAlmostEqual(find("t320","wide_minus_div","vis_ce")["delta"],6.)

    @patch.object(sc.fr,"positions",return_value=("pos",122))
    @patch.object(sc.fr,"tokenizer")
    def test_layout_and_predictions(self,tok,_):
        tok.return_value.decode.return_value = "A"
        c = dict(routes=["wide"],adapter="adapter")
        locks = {}
        def test(row,layout,pred,anchors):
            return sc.triplet(Path("run"),c,row,sc.sp.ANCHOR,0,1,layout,pred,locks,anchors)
        self.assertTrue(test(*example())["joint_strict"])
        for mutation in [lambda l,p:l.update(route="div"),lambda l,p:l["slots"][1]["idx"].pop(),
                         lambda l,p:l["slots"][0]["sources"][0].pop(),lambda l,p:l["positions"].pop(),
                         lambda l,p:l["slots"][1].update(feature_sha256="3"*64),
                         lambda l,p:p[0].update(kq=64),lambda l,p:p[1].update(ce=1.),lambda l,p:p.reverse(),
                         lambda l,p:p[0].update(pred="B"),lambda l,p:p[2]["option_order"].reverse(),
                         lambda l,p:p[0]["logits"].append(float("nan"))]:
            row,layout,pred,anchors = example()
            mutation(layout,pred)
            with self.assertRaises(ValueError):
                test(row,layout,pred,anchors)
        with self.assertRaisesRegex(ValueError,"anchor"):
            test(*example()[:3],{"wide":["wrong"]})

    @patch.object(sc.fr,"positions",return_value=("pos",122))
    @patch.object(sc.fr,"tokenizer")
    def test_prediction_stream(self,tok,_):
        tok.return_value.decode.return_value = "A"
        row,layout,pred,anchors = example()
        k = ("m512","wide","base",48)
        recipe = sc.sp.plan("select",*k)
        parent = dict(init="train.pt",owner=recipe["fit_owner"],sha256="a"*64,weights="b"*64,run="parent")
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as ctx:
            src = Path(tmp)
            d = src/"run"
            d.mkdir()
            (src/"lt").symlink_to(Path(sc.__file__).parent)
            names = ["lt/"+m+".py" for m in (*sc.RUN_MODULES,"worker")]
            sc.new(src/"sha256.json",{f:sc.digest(src/f) for f in names})
            tag = sc.sp.HOLD["select"]
            hashes = {tag:sc.sp.LOCK[tag],sc.sp.ANCHOR:sc.sp.ANCHOR_SHA}
            c = dict(recipe,**sc.st.COMMON,init=parent["init"],init_sha256=parent["sha256"],
                     parents=[str(i) for i in range(6)]+["parent"],source_dir=str(src),source_hash="c"*64,
                     manifests={str(sc.st.manifest(p)):h for p,h in hashes.items()})
            sc.new(d/"config.json",c)
            tags = [(p,0) for p in sorted(hashes)]
            with gzip.open(d/"layouts.jsonl.gz","wt") as layouts,(d/"pred.jsonl").open("w") as stream:
                for j,(panel,_) in enumerate(tags):
                    layouts.write(json.dumps(dict(layout,id=j,panel=panel))+"\n")
                    for p in pred:
                        stream.write(json.dumps(dict(p,layout_id=j,panel=panel,adapter=c["adapter"]))+"\n")
            proof = {"layouts.jsonl.gz":dict(sha256=sc.digest(d/"layouts.jsonl.gz"))}
            sc.new(d/"evidence.json",proof)
            ce = sum(p["ce"] for p in pred)/3
            sc.new(d/"result.json",dict(weights=parent["weights"],fit_probe=sc.sp.VERSION,checkpoint=48,
                items=2,processed=2,cache_hits=4,cache_writes=0,predictions=6,
                counts=dict.fromkeys(hashes,1),panel_ce=dict.fromkeys(hashes,ce)))
            ctx.enter_context(patch.object(sc.fr,"receipt",return_value=(c,proof)))
            ctx.enter_context(patch.object(sc.fr,"manifest",lambda panel:([row],hashes[panel])))
            ctx.enter_context(patch.object(sc.sp,"check_lock",return_value=tags))
            data,_ = sc.run(d,k,{},anchors,parent,None)
            self.assertAlmostEqual(data[tag]["ce"][0],ce)
            with (d/"pred.jsonl").open("a") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError,"trailing"):
                sc.run(d,k,{},anchors,parent,None)
            with self.assertRaisesRegex(ValueError,"training weight"):
                sc.run(d,k,{},anchors,dict(parent,sha256="0"*64),None)

    def test_cli_and_replay(self):
        rows,w,data,parts,parents = fixture()
        calls = []
        def collect(rows,accepted,locks,choice=None,frozen=None):
            calls.append("recheck" if choice else "select")
            keys = [tuple(k) for k in frozen["required"]] if choice else list(data)
            src = [dict(arch=a,route=r,mode=m,step=t,stage=calls[-1],predictions=48,max_error=0.,
                        parent=parents[a,r,m,t]["run"],label=sc.sp.plan(calls[-1],a,r,m,t)["label"],
                        checkpoint_sha256=parents[a,r,m,t]["sha256"],weights=parents[a,r,m,t]["weights"])
                   for a,r,m,t in keys]
            return ({k:data[k] for k in keys},{k:parts[k] for k in keys},src,[{"n":192}])
        def main(d,*args):
            with patch.object(sys,"argv",["lt.specialist_choice","--out",str(d),*args]),redirect_stdout(StringIO()):
                sc.main()
        def cohort(stage):
            return [dict(r,group_id=stage+r["group_id"]) for r in rows],w
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as ctx:
            root = Path(tmp)
            train = root/"scores"/"train"
            train.mkdir(parents=True)
            sc.new(train/"summary.json",{})
            ctx.enter_context(patch.multiple(sc,ROOT=root,collect=collect))
            ctx.enter_context(patch.multiple(sc.st,TRAIN_DIR=train,verify=lambda _:parents,accepted=lambda _:parents))
            ctx.enter_context(patch.object(sc.gc,"cohort",cohort))
            sel = root/"scores"/"selection"
            path = sel/sc.RECEIPT
            main(sel)
            self.assertEqual(calls,["select"])
            c = sc.audit_receipt(path)
            self.assertEqual(len(c["required"]),14)
            target = root/"scores"/"recheck"
            main(target,"--recheck",str(path))
            self.assertEqual(calls,["select","select","recheck"])
            self.assertTrue((target/"comparisons.csv").is_file())
            data["m512","wide","base",48]["ce"] += 1.
            with self.assertRaisesRegex(ValueError,"replay mismatch"):
                main(root/"scores"/"bad","--recheck",str(path))
            self.assertEqual(calls[-1],"select")
            c["required"].pop()
            path.write_text(json.dumps(c))
            summary = sc.read(sel/"summary.json")
            summary["outputs"][sc.RECEIPT] = sc.digest(path)
            (sel/"summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError,"release"):
                sc.audit_receipt(path)


if __name__ == "__main__":
    unittest.main()
