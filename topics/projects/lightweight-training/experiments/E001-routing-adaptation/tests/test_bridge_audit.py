"""CPU synthetic R4 and historical R3 endpoint checks. No R4 predictions."""
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from lt import bridge
from lt import bridge_audit as audit


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=audit.Tokenizer.from_file(str(audit.TOKENIZER))
        cls.root=Path(os.environ["LT_ROOT"])

    def test_eight_templates(self):
        prompt="Which quadrant? A. None B. Top left"
        tok=self.tok
        ids,spans=audit.skeleton(tok,prompt,2)
        # Start with the two-slot chart and verify retained IDs, raw content and positions.
        slots=[dict(idx=list(range(i,i+32,4))) for i in (0,128)]+[dict(idx=list(range(3,256,4)))]
        x=torch.tensor(ids)[:,None]
        p=torch.arange(len(ids)).repeat(3,1)
        for (a,b),s in zip(spans,slots,strict=True):
            idx=torch.tensor(s["idx"])
            p[:,a:b]=p[:,a:a+1]+torch.stack((0*idx,idx//16,idx%16))
            p[:,b:]+=16-(b-a)
            x[a:b,0]=idx
        (a,b),(c,d),(u,v)=spans
        joined=audit.rs.signature(torch.cat((x[a:b],x[c:d])))
        query=audit.rs.signature(x[u:v])
        lock={}
        for policy in audit.POLICIES:
            (z,pos,_,mapped),meta=bridge.intervene((x,p,None,spans),policy,a)
            sig,length,want=audit.reconstruct(tok,prompt,policy,slots)
            self.assertEqual((sig,length),(audit.rs.signature(pos),len(z)))
            meta=json.loads(json.dumps(meta))
            audit.verify_meta(meta,want,joined,dict(adapted_sha256=query),lock,"v")
            expected=audit.insertion(tok,prompt,policy)[1]
            for i,j in mapped:
                z[i:j,0]=151655
            self.assertEqual(z[:,0].tolist(),expected)
            for patch in (dict(reference_sha256="ab"*32),dict(query_sha256="bc"*32),
                          dict(query_span=[1,2]),dict(deleted=[42])):
                with self.assertRaises(ValueError):
                    audit.verify_meta({**meta,**patch},want,joined,{},lock,"v")

    def test_interactions(self):
        x={k:np.array([v]) for v,k in enumerate(audit.POLICIES)}
        x["two"][0]=10
        effects=audit.effects(x)
        self.assertEqual(effects["number_x_space"][0],0)
        self.assertEqual(effects["tags_x_words"][0],3)
        self.assertEqual(sum(effects[t][0] for t in audit.TERMS),10)

    def test_moves_and_products(self):
        row=dict(visibility="visible",questions={
            "vis":dict(question_id="v",answer="B",option_ids=dict(A="No",B="Yes"),letters=list("AB")),
            "loc":dict(question_id="l",answer="B",option_ids=dict(A=audit.NONE,B="ul",C="ur",D="ll",E="lr"),
                       letters=list("ABCDE"),semantic_answer="ul",target=1)})
        rows=[dict(row,category=key) for key in ("a","a","b")]
        answers={("m",s):{"v":dict(pred="B",logits=[0.,1.]),"l":dict(pred="B",logits=[0.,2.,1.,0.,0.])}
                 for s in audit.POLICIES}
        answers["m","two"]["l"]=dict(pred="A",logits=[3.,2.,1.,0.,0.])
        report=defaultdict(list)
        audit.contrast(rows,answers,"m",{},report,80,10)
        metrics={p["metric"]:p for p in report["paired"] if p["effect"]=="total"}
        self.assertEqual(metrics["loc_correct"]["hi"],-1)
        self.assertEqual(metrics["loc_correct"]["products"],2)
        self.assertEqual(metrics["loc_forced"]["delta"],0)
        self.assertEqual(metrics["loc_suppressed"]["delta"],1)
        transitions=[m for m in report["moves"] if m["effect"]=="total" and m["field"]=="loc"]
        self.assertEqual([(m["src"],m["dst"],m["count"]) for m in transitions],
                         [("correct",audit.NONE,3)])

    def test_historical_endpoints(self):
        root=self.root
        panels=audit.load_panels(root/"manifests",audit.fmt.DEVS,1,[])
        sample=[r for r in panels["dev1"] if r["visibility"]=="visible"][0]
        locks,answers=defaultdict(dict),defaultdict(dict)
        tok=self.tok
        for label,run_id in audit.OLD.items():
            d=root/"runs"/run_id
            cfg,_=audit.fmt.registered(root,d)
            self.assertEqual(cfg["label"],label)
            ad=cfg["adapter"]
            with gzip.open(d/"layouts.jsonl.gz") as f,(d/"pred.jsonl").open("rb") as stream:
                for _ in range(panels["dev1"].index(sample)*len(cfg["routes"])):
                    next(f)
                    for field in audit.FIELDS:
                        next(stream)
                for n,pol in enumerate(("one","two"),1):
                    t=audit.rs.parse(next(f))
                    slots=t["slots"]
                    audit.fmt.layout(root,sample,t,ad,("wide","fine",n),False,locks)
                    for field,sig in zip(audit.FIELDS,t["positions"],strict=True):
                        q=sample["questions"][field]
                        p=audit.rs.parse(next(stream))
                        expected,length,_=audit.reconstruct(tok,q["prompt"],pol,slots)
                        self.assertEqual(sig,expected)
                        audit.fmt.check_prediction(p,sample,field,ad,t["route"],run_id,t,length,n,
                                                   False,tok,tok.get_vocab_size())
                        answers[ad,"r3_"+pol][q["question_id"]]=dict(
                            first=p["first_id"],pred=p["pred"],logits=p["logits"])
            for pol in audit.POLICIES:
                answers[ad,pol]=answers[ad,"r3_two" if pol=="two" else "r3_one"]
        report=audit.tables({"dev1":[sample]},answers,10,1)
        self.assertNotIn("mismatch",report)
        self.assertEqual(len(report["replay"]),16)
        self.assertTrue(all(m["lo"] is None for m in report["paired"]))
        qid=sample["questions"]["loc"]["question_id"]
        answers["m512","two"]={qid1:dict(p) for qid1,p in answers["m512","two"].items()}
        answers["m512","two"][qid]["first"]+=1
        answers["m512","two"][qid]["logits"]=[0.0]*5
        audit.replay([sample],answers,report)
        self.assertEqual(len(report["mismatch"]),1)


if __name__=="__main__":
    unittest.main()
