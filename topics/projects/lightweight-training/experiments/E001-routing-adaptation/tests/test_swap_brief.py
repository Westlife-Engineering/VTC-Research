import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lt import swap_brief as brief
from lt import swap_score as sw


def sample(x,y,margin=1,empty=1,actual=False):
    views={("type",g):dict(first_forward=g,first_reverse=g if actual else "invalid",truth=g,
                             specific_margin=margin,gap_vs_empty=empty) for g in ["a","b"]}
    edge=dict(left="a",right="b",left_forward=x,left_reverse=x,right_forward=y,right_reverse=y,
              gap=x+y,direction=int(x+y>0)+.5*(x+y==0))
    return brief.decompose("type",[edge],views)


class Brief(TestCase):
    def test_decomposition(self):
        partial=sample(3,-1,margin=-1)
        self.assertEqual(partial["direction_minus_actual"][0],1)
        self.assertEqual(partial["win_without_both"][0],1)
        self.assertEqual(sample(3,1,margin=0)["other_class"][0],1)
        self.assertEqual(sample(3,1,empty=0)["empty"][0],1)
        self.assertEqual(sample(2,2)["full_without_actual"][0],1)
        tied=sample(0,0,margin=0,actual=True)
        self.assertEqual(tied["actual_without_win"][0],1)
        self.assertEqual(tied["direction_minus_actual"][0],-.5)
        with self.assertRaisesRegex(ValueError,"contradicts"):
            sample(1,-1)

    def test_duplicate_configuration(self):
        x=dict(route="wide",kq=16,kr=16,weights="w")
        old={"a":x}
        brief.admit(old,{"b":dict(x,kq=64),"zero":dict(x,route="wide__zero")})
        with self.assertRaisesRegex(ValueError,"repeated arm"):
            brief.admit(old,{"a":dict(x,weights="new")})
        with self.assertRaisesRegex(ValueError,"same deployed"):
            brief.admit(old,{"renamed":x})

    def test_frozen_panel(self):
        files=[dict(path=k+".jsonl",sha256=v) for k,v in sw.LOCK.items()]
        files.extend(dict(path=p+".jsonl",sha256=sw.cs.LOCK[p]) for p in sw.DEVS)
        s=dict(panel=dict(groups=581,names=list(sw.PANELS),orders=2,shot=1),files=files)
        brief.panel_lock(s,False)
        files[0]["sha256"]="changed"
        with self.assertRaisesRegex(ValueError,"source"):
            brief.panel_lock(s,False)
        with self.assertRaisesRegex(ValueError,"panel"):
            brief.panel_lock(s,True)

    def test_score_chain(self):
        manifest={k+".jsonl":v for k,v in sw.LOCK.items()}
        files=[dict(path=k,sha256=v) for k,v in manifest.items()]
        files.extend(dict(path=p+".jsonl",sha256=sw.cs.LOCK[p]) for p in sw.DEVS)
        configs=dict(manifests=manifest,parents=["eval"],args=["py","-B","-m","lt.swap_score"],source_hash="src")
        parent=dict(manifests=manifest,source_hash="gpu",adapter="map",routes=["wide"],init_sha256="w",k=16,ref_k=[16])
        outputs={n+".csv":"sha" for n in ("edges","arm","coverage","views")}
        ledger={"score/"+k:dict(sha256="sha") for k in (*outputs,"summary.json")}
        raw={k:dict(sha256="h") for k in ("config.json","pred.jsonl","layouts.jsonl.gz")}
        proto=dict(model_revision="m",dataset_revision="d",env_hash="e",precision="bf16",attention="sdpa",
                   seed=42,template_sha256="p",weights="w",**parent)
        run=dict(run_id="eval",protocol=proto,batches=[1],source_sha256="gpu",hashes={k:"h" for k in raw})
        arm=dict(arm="map/wide",run="eval",route="wide",kq=16,kr=16,weights="w",greedy_conflicts=0)
        s=dict(panel=dict(groups=581,names=list(sw.PANELS),orders=2,shot=1),files=files,tokenizer="t",
               arms=[arm],runs=[run],outputs=outputs)
        def receipt(d,action):
            return (configs,ledger,{}) if action=="score" else (parent,raw,{})
        with patch.object(brief,"receipt",receipt),patch.object(sw.cs,"digest",return_value="sha"), \
             patch.object(sw.cs,"read",return_value=s):
            path=Path("/home/synthetic/runs/example")
            self.assertIn("map/wide",brief.load_score(path,{})[1])
            raw["pred.jsonl"]["sha256"]="drift"
            with self.assertRaisesRegex(ValueError,"parent evidence"):
                brief.load_score(path,{})

    def test_visibility_replay(self):
        rows=[dict(group_id="g",source_panel="dev1",category="x",camera="C1",
                   support_view_ids=["s"],visibility="visible")]
        a={("g",):dict(panel="dev1",product="x",camera="C1",support="s",visibility="visible",
                       yes_A=2.,yes_B=-1.,alarm_A=1,alarm_B=0,invalid=0)}
        b={("vis","g"):dict(first_forward="Yes",first_reverse="No",gap_vs_empty=.5)}
        self.assertEqual(brief.compare_vis(rows,a,b)["margin_changes"],0)
        b["vis","g"].update(first_reverse="Yes",gap_vs_empty=1)
        self.assertEqual(brief.compare_vis(rows,a,b)["alarm_changes"],1)
        self.assertEqual(brief.compare_vis(rows,a,b)["max_abs"],.5)

    def test_synthetic_score_integration(self):
        root=Path(os.environ["LT_ROOT"])
        _,rows=sw.panels(root/"manifests",[])
        rng=np.random.default_rng(151)
        answers={}
        for r in rows:
            for f,menu in sw.MENUS.items():
                for t in ("forward","reverse"):
                    z=rng.integers(-3,4,size=len(menu))
                    answers[r["view_id"],f,t]=menu[z.argmax()],z.tolist()
        report=sw.tables(rows,{"a":answers},[],16,3)
        def idx(file,*keys):
            data=report[file.stem]
            return {"a":{tuple(r[k] for k in keys):{k:str(v) for k,v in r.items()} for r in data}}
        def score(d,shared):
            return False,{"a":dict(weights="w",kq=16,kr=16,route="wide")},{}
        with patch.object(brief,"load_score",score),patch.object(brief,"index",idx):
            tables,_=brief.build(rows,[Path("only-synthetic")],[],64,5)
        self.assertEqual([v["n"] for v in tables["pairs"] if v["subset"]=="all"],[775,278,255])
        for v in tables["pairs"]:
            if v["field"]=="vis":
                continue
            self.assertAlmostEqual(v["direction_minus_actual"],
                v["tie"]/2+v["win_without_both"]+v["other_class"]+v["empty"]+
                v["full_without_actual"]-v["actual_without_full"])
