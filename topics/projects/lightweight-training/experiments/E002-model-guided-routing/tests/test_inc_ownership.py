"""CPU L9 tests. Synthetic features, fixed local tokenizers and no model weights."""
from collections import Counter
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from e002 import inc_ownership as w, inc_ownership_check as check
from e002.config import AD_DIR, EOS, NO, QWEN_DIR, YES
from e002.runlog import tensor_digest


def pair(name, camera="C1"):
    return dict(pair_id=name,product="toy",camera=camera,support=dict(R1="a",R2="b"),
                visible=dict(view_id="v"+name),normal=dict(view_id="n"+name),batch="one",code="QS",bin="tiny")


class Ownership(unittest.TestCase):
    def test_donors_are_global_and_slot_aware(self):
        cohort = [pair(i) for i in "dfae"]+[pair(i,"C2") for i in "jcki"]
        self.assertEqual(w.successors(cohort),dict(a="d",d="e",e="f",f="a",c="i",i="j",j="k",k="c"))
        for bad in (cohort[:-1],cohort[:-1]+[cohort[-2]]):
            with self.assertRaises(ValueError):
                w.successors(bad)
        with self.assertRaises(ValueError):
            w.sources(cohort[0],cohort[-1])
        views = w.sources(pair("a"),pair("d"))
        self.assertEqual(views,dict(A="a",B="b",V="va",N="na",D="vd",E="nd"))
        self.assertEqual(w.CELLS,check.CELLS)
        self.assertEqual([w.question_id(views,c) for c in w.CELLS],
                         [side+"a::binary" for side in "vnvnvnvnvnnvvnvn"])

    def test_ad_shared_pair_and_self(self):
        r = torch.ones((576,3584),dtype=torch.bfloat16)
        v = r*2
        host = SimpleNamespace(pair=Mock(side_effect=lambda x,y,taps:
            dict(ref=dict(z=x),qry=dict(z=y),cmp_ref=x[:100],cmp_qry=y[:100])))
        ledger = Mock()
        for tensor in (v,r):
            ref = "x",r,None
            query = ("x" if tensor is r else "y"),tensor,None
            off,paired = w.layouts(host,"ad",ref,query,ledger)
            self.assertEqual((off[0],paired[0]),("ad","paired"))
            self.assertEqual(off[2]["tower_comparison"],paired[2]["comparison_hashes"])
            self.assertEqual(off[2]["comparison_hashes"],[None,None])
            self.assertEqual(off[2]["raw_hashes"],paired[2]["raw_hashes"])
            for k in (0,2):
                self.assertTrue(torch.equal(off[1][k],paired[1][k][:576]))
                self.assertTrue(torch.equal(paired[1][k][576:],off[1][k][:100]))
                self.assertEqual(paired[1][k+1].tolist(),list(range(676)))
        self.assertEqual(host.pair.call_count,2)
        self.assertEqual(ledger.add.call_count,2)
        with self.assertRaisesRegex(ValueError,"slot identity"):
            list(w.layouts(host,"ad",ref,("wrong",r,None),ledger))

    def test_self_near_zero_and_stable_rank(self):
        h = torch.ones((576,4,2),dtype=torch.bfloat16)
        f = dict(h16=h,h24=h,z=torch.ones((576,4),dtype=torch.bfloat16))
        x = "px",f,{k:tensor_digest(v) for k,v in f.items()}
        routes = list(w.layouts(None,"qwen",x,x,Mock()))
        choice,g = check.gain.geometry(routes[0][2]["geometry"])
        self.assertAlmostEqual(g,0.,places=5)
        for route,inp,sel in routes:
            self.assertEqual(sel["g16"],g)
            self.assertEqual(inp[3].tolist(),choice[route])
            self.assertEqual(choice[route],list(range({"all28":12,"global":72,"full":576}[route])))

    def test_shard_metadata_and_resume(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base).resolve()
            folder = root/"work/ownership01/example-00"
            log = folder/"logs/run.log"
            log.parent.mkdir(parents=True)
            log.touch()
            sample = SimpleNamespace(run=root/"dataset",manifest_sha256=w.X_MANIFEST)
            split = folder/"pairs.json"
            w.write_json(split,["one","two"])
            meta = w.metadata(sample,split,"qwen")
            provenance = folder/"provenance/ownership.json"
            w.write_json(provenance,meta)
            cmd = ["e002.inc_ownership","--source",str(sample.run),"--pairs",str(split),"--model","qwen"]
            job = dict(cmd=cmd,run=str(folder),name=folder.name,n=2,data_sha256=w.X_MANIFEST,pairs_sha256=w.digest(split))
            latest = dict(name=folder.name,stage="ownership01",log=str(log),passed=True,code=0,pid=1,argv=cmd)
            for file in (log.with_suffix(".json"),log.parent/"latest.json"):
                w.write_json(file,latest)
            answers = folder/"answers/ownership.jsonl"
            answers.parent.mkdir()
            answers.touch()
            counts = dict(pairs=2,images=12,vision=12,previous=8,records=88)
            end = dict(pid=1,name="inc-ownership",event="end",status="passed",fingerprint=w.digest(provenance),
                       counts=counts,notes=dict(expected=96,answers_sha=w.digest(answers)))
            timing = log.parent/"timing.jsonl"
            timing.write_text(json.dumps(end)+"\n")
            def verify():
                return check.shard(root,"ownership01",job,meta["files"],{})
            self.assertEqual(verify(),(answers,["one","two"],"qwen",w.digest(provenance),counts))
            counts["previous"] = 7
            timing.write_text(json.dumps(end)+"\n")
            with self.assertRaisesRegex(ValueError,"ledger"):
                verify()

    def test_reuse_and_parent_replay(self):
        sel = dict(support="R1",support_view_id="r",ref_anchors=[0],query_cells=[1],
                   row_hashes=["a","b","c","d"],template_sha256="t",pos_sha256="p",comparison="absent")
        ans = dict(ids=[YES],decode_ok=True,steps=1,text="Yes",first_token=YES,library_token=YES,bf16_tie=False)
        row = dict(key=["core12.pool","base","q"],selection=sel,answer=ans,input={},truth_letter="Yes",
                   question_id="q",body_sha256="t",scores={"Yes":0.,"No":-1.},support="R1",margin=1.)
        source = dict(line=12)
        old = {("R1","all28","q"):(row,source)}
        def ask(first,selection=sel):
            return w.response(Mock(),None,None,None,selection,("all28","AV","q"),first,old,None,Mock())
        with patch.object(w,"answer_record",return_value=dict(row,seconds=.1)) as generate:
            reuse = ask(False)
            self.assertEqual(check.origin(dict(reuse,model="qwen"),row,source,False),"reused")
            generate.assert_not_called()
            replay = ask(True)
            self.assertEqual(check.origin(dict(replay,model="qwen"),row,source,True),"replays")
            generate.assert_called_once()
            with self.assertRaises(ValueError):
                ask(False,dict(sel,ref_anchors=[1]))
            for bad in (dict(margin=0),dict(parent=None),dict(reused_from=["other"])):
                with self.assertRaises(ValueError):
                    check.origin(dict(reuse,model="qwen",**bad),row,source,False)


@unittest.skipUnless(AD_DIR.is_dir() and QWEN_DIR.is_dir(),"local tokenizer fixtures unavailable")
class Trace(unittest.TestCase):
    def trace(self,model):
        lm = check.tokenizer(model)
        ad = model=="ad"
        width,n = (3584,676) if ad else (4,576)
        lm.device = torch.device("cpu")
        lm.vl = SimpleNamespace(get_input_embeddings=lambda:lambda ids:torch.zeros((*ids.shape,width),dtype=torch.bfloat16))
        body = "Does this image show a defective product or surface? Answer yes or no only."
        ids = lm.ids_for(lm.template(body),[n,n])
        if ad:
            pos = check.positions(check.AD_ROWS,check.AD_ROWS,ids.numel()-2*n)
        else:
            ix = torch.arange(576)
            visual = torch.stack((ix*0,ix//24,ix%24))
            words = lambda i,count:torch.arange(i,i+count).repeat(3,1)
            pos = torch.cat((words(0,15),visual+15,words(39,2),visual+41,words(65,ids.numel()-1169)),1)[:,None]
        lm.answer = Mock(return_value=SimpleNamespace(
            ids=[YES,13,EOS[0]],stop="eos",steps=3,first_token=YES,library_token=NO,bf16_tie=True,
            top=([YES,NO,1,2,3],[10.,10.,4.,2.,1.]),scores=torch.log(torch.tensor([.6,.4])),
            decode_positions=[[int(pos.max())+i]*3 for i in (1,2)]))
        host = SimpleNamespace(lm=lm,pack=lambda prompt,r,q:lm.assemble(ids,pos,[torch.cat(r),torch.cat(q)],prompt=prompt),
            pair=lambda x,y,taps:dict(ref=dict(z=x),qry=dict(z=y),cmp_ref=x[:100],cmp_qry=y[:100]))
        views = w.sources(pair("p"),pair("d"))
        pixels,states,qs,old,scores = {},{},{},{},{}
        rng = torch.Generator().manual_seed(17)
        for k,view in views.items():
            pixels[view] = {"sha0":view}
            z = torch.randn((576,width),generator=rng,dtype=torch.bfloat16)
            if ad:
                states[k] = view,z,None
            else:
                f = {name:torch.randn((576,4,width),generator=rng,dtype=torch.bfloat16) for name in ("h16","h24")}
                f["z"] = z
                states[k] = view,f,{name:tensor_digest(t) for name,t in f.items()}
            if k in ("V","N"):
                qid = view+"::binary"
                truth = "Yes" if k=="V" else "No"
                qs[qid] = dict(question_id=qid,pair_id="p",view_id=view,role="visible" if k=="V" else "normal",
                    product="toy",camera="C1",kind="binary",truth_letter=truth,truth_semantic=truth,
                    area_bin="tiny",body=body,prefix=lm.prefix,prompt=lm.prefix+"\n"+body,small_batch=False,
                    defect_code="QS",max_new_tokens=32)
        lines,counts = [],Counter(previous=0)
        ledger = SimpleNamespace(add=counts.update)
        for cell in w.CELLS:
            a,b = cell
            qid = w.question_id(views,cell)
            q = qs[qid]
            s = w.SUPPORT.get(a,a)
            for route,inp,info in w.layouts(host,model,states[a],states[b],ledger):
                key = route,cell,qid
                info.update(support=s,support_view_id=views[a],query_view_id=views[b],donor_id="d")
                pack,sel = w.packed_input(host,q,ids,pos,inp,info)
                if a in w.SUPPORT and not (route=="paired" and a=="B"):
                    row = w.answer_record(lm,pack,q,sel,"base",s)
                    parent = json.loads(json.dumps(dict(row,key=["base",s,qid])))
                    old[s,route,qid] = parent,{"line":42}
                    scores[s,"g16",qid] = sel["g16"]
                rec = w.response(host,pack,inp,q,sel,key,True,old,None,ledger)
                rec.update(test="inc-ownership",model=model,fingerprint="fp",diagnostic=a not in w.SUPPORT,
                           status="passed",key=key)
                lines.append(json.dumps(rec).encode()+b"\n")
        def read():
            return list(check.records(lines,["p"],model,"fp",counts,lm,{"p":pair("p")},{"p":("d",views)},
                                      qs,scores,old,pixels,{}))
        rows = read()
        self.assertEqual(len(rows),len(w.CELLS)*len(w.ROUTES[model]))
        self.assertEqual(counts["repeats"],2 if ad else 0)
        saved = counts.copy()
        counts.clear()
        counts["previous"] = len(rows)
        self.assertEqual(read(),rows)
        counts.clear()
        counts.update(saved)
        for z in rows:
            self.assertNotIn("correct",z)
            self.assertEqual((z["strict_invalid"],z["period"],z["changed_tie"],z["library"]),(1,1,1,0))
        # Mutate a non-parent reversed row, with no ground truth target.
        i = 4*len(w.ROUTES[model])
        original = lines[i]
        for k,v in (("pos_sha256","bad"),("endpoint",-1),("query_view_id",views["V"]),("ref_pixels","bad")):
            changed = json.loads(original)
            changed["selection"][k] = v
            lines[i] = json.dumps(changed).encode()
            with self.assertRaises(ValueError):
                read()
        lines[i] = original
        lines.append(original)
        with self.assertRaises(ValueError):
            read()

    @patch("torch.cuda.synchronize",lambda:None)
    def test_ad(self):
        self.trace("ad")

    @patch("torch.cuda.synchronize",lambda:None)
    def test_native(self):
        self.trace("qwen")


if __name__=="__main__":
    unittest.main()
