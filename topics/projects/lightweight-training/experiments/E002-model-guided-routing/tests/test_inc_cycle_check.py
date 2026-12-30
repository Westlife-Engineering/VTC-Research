"""O4 synthetic CPU acceptance checks with no model or dataset."""
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_cycle_check as c
from e002.config import EOS, NO, YES
from e002.runlog import tensor_digest


LENGTH, END = 84, 103
POS, REV = "e"*64, "f"*64


def witness(arm, physical=False):
    order = c.ORDERS[arm]
    indices = list(range(LENGTH))
    steps = []
    for i in range(3):
        pos = (REV if physical else POS) if not i else tensor_digest(torch.tensor([END+i]*3))
        steps.append(dict(cache_position=indices if not i else [LENGTH+i-1],
                          position_sha256=pos,cache_lengths=[LENGTH+i]*28,
                          kv_sha256=c.sha((arm+str(i)).encode())))
    return dict(query_rows=list(range(33,45)),order=order,mask_sha256=c.mask_hash(LENGTH,arm),
                changed=[12 if d=="R" and not physical else 0 for d in order],steps=steps)


def block():
    """One shard, two pairs. First pair has four replays, second has two reused F."""
    rows,pairs,questions,parents,scores = [],{},{},{},{}
    base = dict(query_cells=list(range(12)),g16=.25,pos_sha256=POS,endpoint=END)
    selection = dict(base,embeds_sha256="d"*64)
    info = dict(length=LENGTH,query_index=list(range(593,605)))
    reverse = dict(info,query_index=info["query_index"][::-1]),None,REV,END
    for pid in ("a","b"):
        p = pairs[pid] = dict(batch="expand_1",product="x",camera="C1",support={"R2":"ref"})
        for role in ("normal","visible"):
            view = pid+role
            p[role] = dict(view_id=view)
            key = view+"::binary"
            truth = "Yes" if role=="visible" else "No"
            q = questions[key] = dict(pair_id=pid,view_id=view,question_id=key,role=role,product="x",
                camera="C1",kind="binary",truth_letter=truth,truth_semantic=truth,area_bin="tiny",
                defect_code="x",small_batch=False,menu={},body="?",max_new_tokens=4)
            answer = dict(ids=[YES,13,EOS[0]],text="Yes.",steps=3,first_token=YES,library_token=NO,
                decode_ok=True,decode_first=END+1,stop="eos",bf16_tie=True,first_in_candidates=True,
                top=[[YES,NO,2,3,4],[10.,10.,4.,2.,1.]])
            logp = {"Yes":math.log(.6),"No":math.log(.4)}
            old = dict(q,key=["core12.pool","r2",key],asked_id=key,status="passed",variant="r2",
                       support="R2",body_sha256=c.sha(b"?"),answer=answer,input=info,scores=logp,
                       margin=logp["Yes"]-logp["No"])
            loc = dict(line=len(rows)+1,key=old["key"])
            parents["R2",key] = old,loc
            scores["R2","g16",key] = .25
            for arm in c.ORDERS:
                reuse = arm=="F" and pid=="b"
                row = dict(old,arm=arm,key=[arm,"r2",key],selection=selection,fingerprint="fp",
                           replay=arm=="F" and not reuse,parent=loc,seconds=0. if reuse else .1,
                           model="qwen",test="inc-cycle",reused_from=old["key"] if reuse else None,
                           trace=None if reuse else witness(arm),physical=None)
                if arm=="R" and pid=="a":
                    row["physical"] = dict(input=reverse[0],answer=answer,margin=row["margin"],scores=logp,
                        trace=witness("R",True),pos_sha256=REV,embeds_sha256="c"*64,seconds=.1)
                rows.append(deepcopy(row))

    def verify(records, previous=0, **counts):
        raw = b"\n".join(json.dumps(r).encode() for r in records)
        # Resuming after the first two rows omits F, R and an extra physical R.
        n = 32-(3 if previous else 0)
        ledger = dict(previous=previous,generations=n,replays=4-(2 if previous else 0),
                      generated_tokens=3*n,reused=2)
        ledger.update(counts)
        lm = SimpleNamespace(tok=SimpleNamespace(decode=lambda ids,skip_special_tokens:"Yes."))
        with patch.object(c,"endpoint",return_value=base), patch.object(c.gain,"coordinates",return_value=reverse):
            return list(c.records(None,{},raw,["a","b"],"R2","fp",ledger,lm,pairs,questions,scores,parents))

    return rows,verify


class CycleChecks(unittest.TestCase):
    def test_masks_and_complementary_orders(self):
        full = torch.zeros(LENGTH,LENGTH,dtype=torch.bfloat16)
        full[torch.triu_indices(LENGTH,LENGTH,1).unbind()] = -torch.inf
        cut = full.clone()
        for i in range(34,45):
            cut[i,33:i] = -torch.inf
        self.assertEqual(int((full!=cut).sum()),66)
        for arm,expected in (("mask",full),("cut",cut)):
            self.assertEqual(c.mask_hash(LENGTH,arm),tensor_digest(expected))
        for a,b in (("F","R"),("FR","RF"),("F14R14","R14F14")):
            self.assertEqual(len(c.ORDERS[a]),28)
            self.assertEqual(c.ORDERS[b],c.ORDERS[a].translate(str.maketrans("FR","RF")))

    def test_trace_integrity(self):
        t = witness("FR")
        self.assertEqual(len(c.trace(t,"FR",LENGTH,POS,END,3)),3)
        for change in (dict(order="RF"*14),dict(changed=[0]*28),dict(changed=[0,11]*14),
                       dict(query_rows=list(range(34,46))),dict(steps=t["steps"][:-1]),
                       dict(mask_sha256=c.mask_hash(LENGTH,"mask"))):
            with self.assertRaises(ValueError):
                c.trace(dict(t,**change),"FR",LENGTH,POS,END,3)
        for i,change in ((0,dict(cache_position=list(range(1,LENGTH+1)))),(1,dict(cache_position=[END+1])),
                         (2,dict(position_sha256=POS)),(1,dict(cache_lengths=[LENGTH+1]*27)),
                         (0,dict(cache_lengths=[LENGTH]*27+[LENGTH-1])),(2,dict(kv_sha256="bad"))):
            bad = deepcopy(t)
            bad["steps"][i].update(change)
            with self.assertRaises(ValueError):
                c.trace(bad,"FR",LENGTH,POS,END,3)

    def test_shard_provenance_and_completion(self):
        from e002.inc_cycle import FILES
        root = Path("/unit")
        folder = root/"work/cycle01/shard"
        logs = folder/"logs"
        files = dict.fromkeys(FILES,"f"*64)
        cmd = ["e002.inc_cycle","--source","/unit/dataset","--pairs",str(folder/"pairs.json"),"--support","R2"]
        meta = dict(schema="e002/cycle-v1",source="/unit/dataset",manifest=c.X_MANIFEST,
                    pairs_sha="pairs",model="qwen",support="R2",arms=list(c.ORDERS),parent_sha=c.LOCK,files=files)
        worker = dict(attempt="x",code=0,seen=True,reason=None,peak_mib=16000,
                      log=str(logs/"x.log"),pid=1,start=1,end=9,uuid="uid")
        start = dict(name="inc-cycle",fingerprint="fp",event="start",pid=1,epoch=2,
                     gpus=["uid"],counts=dict(pairs=2,previous=2))
        counts = dict(pairs=2,previous=2,records=30,ref_vision=2,query_vision=4)
        end = dict(start,event="end",status="passed",epoch=8,counts=counts,
                   notes=dict(expected=32,answers_sha="answers"))
        hashes = {str(folder/k):v for k,v in (("pairs.json","pairs"),("provenance/cycle.json","fp"),
                                              ("answers/cycle.jsonl","answers"))}

        def verify(proof=meta, finish=end, command=cmd):
            timing = (json.dumps(start)+"\n"+json.dumps(finish)).encode()
            with patch.object(c,"load",side_effect=[proof,worker,worker]), patch.object(
                    c,"read",side_effect=[timing,b"payload"]):
                return c.shard(root,folder,["a","b"],"R2",files,command,hashes)
        self.assertEqual(verify(),("fp",counts,b"payload"))
        with self.assertRaises(ValueError):
            verify(command=cmd[:-1]+["R1"])
        for bad in (dict(parent_sha="other"),dict(files={}),dict(support="R1")):
            with self.assertRaises(ValueError):
                verify(proof=dict(meta,**bad))
        for bad in (dict(status="failed"),dict(pid=2),dict(notes=dict(expected=32,answers_sha="other")),
                    dict(counts=dict(counts,records=32)),dict(counts=dict(counts,query_vision=2))):
            with self.assertRaises(ValueError):
                verify(finish=dict(end,**bad))

    def test_resume_and_readings(self):
        rows,verify = block()
        cases = verify(rows)
        self.assertEqual(verify(rows,previous=2),cases)
        self.assertEqual(len(cases),32)
        self.assertEqual(sum(z["physical"] for z in cases),2)
        self.assertEqual([z["origin"] for z in cases if z["arm"]=="F"],["replays"]*2+["reused"]*2)
        self.assertEqual(sum(z["correct"] for z in cases),16)
        self.assertTrue(all(z["strict"] is None and z["period"]==z["pred"]=="Yes" and z["library"]=="No"
                            and z["tie"]==z["changed_tie"]==1 and z["invalid"]==0 for z in cases))
        with self.assertRaises(ValueError):
            verify(rows,previous=2,replays=4)

    def test_reject_corruption(self):
        rows,verify = block()
        for i,field,value in (
            (0,"parent.line",0),(0,"replay",False),(0,"answer.bf16_tie",False),(0,"answer.decode_first",LENGTH),
            (1,"physical.pos_sha256",POS),(1,"physical.input.query_index",list(range(593,605))),
            (1,"physical.margin",0.),(1,"physical.trace.steps.2.kv_sha256","a"*64),
            (1,"physical.trace.changed",[12]*28),(1,"physical",None),(2,"support","R1"),
            (3,"selection.embeds_sha256","c"*64),(4,"selection.g16",0.),(5,"variant","base"),
            (6,"trace.steps.0.kv_sha256",rows[7]["trace"]["steps"][0]["kv_sha256"]),
            (7,"trace.mask_sha256",c.mask_hash(LENGTH,"mask")),(16,"reused_from",["fake"]),
            (16,"seconds",.1),(16,"trace",witness("F")),(17,"reused_from",["fake"]),
            (19,"trace.steps.0.kv_sha256",rows[18]["trace"]["steps"][0]["kv_sha256"])):
            bad = deepcopy(rows)
            node = bad[i]
            *path,tag = field.split(".")
            for k in path:
                node = node[int(k) if k.isdigit() else k]
            node[tag] = value
            with self.subTest(i=i,field=field), self.assertRaises(ValueError):
                verify(bad)
        for invalid in (rows[:-1],rows+[rows[0]],rows[:1]+rows[:1]+rows[2:]):
            with self.assertRaises(ValueError):
                verify(invalid)


if __name__=="__main__":
    unittest.main()
