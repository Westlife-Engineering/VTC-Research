"""B9 CPU tests using a synthetic two-support B8 index and disposable rows."""
import csv
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from e002 import inc_gram_input as gram


def sample(seed=51):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(n,3584,generator=gen).bfloat16() for n in (16,12)]


def identity(ref, q, support="R1"):
    cells = list(range(12))
    hashes = [gram.tensor_digest(x) for x in (ref,torch.tensor(gram.design.POOL),q,torch.tensor(cells))]
    return dict(model="qwen",support=support,view_id="view",ref="ref-"+support,shard="s",line=1,
                row_sha="a"*64,row_hashes=hashes,ref_anchors=gram.design.POOL,query_cells=cells)


def fixture(root, rank_loss=False):
    """Real B8.read_rows. Only the external inventory size and b8.index are stubbed."""
    base = root/"summary/subspace-design"
    proof = root/"summary/subspace-proof/audit.json"
    base.mkdir(parents=True)
    entries = {("ad","R1","view"):{}}
    with (base/"rows.bin").open("wb") as f:
        for i,s in enumerate(gram.SUPPORTS):
            ref,q = sample(i+51)
            if rank_loss and i:
                ref *= 0
            e = identity(ref,q,s)
            rel = gram.design.baseline(e["shard"],e["row_hashes"][0])
            (root/rel).parent.mkdir(parents=True,exist_ok=True)
            (root/rel).write_bytes(ref.view(torch.uint8).numpy().tobytes())
            rows = [q] + [q+j for j in range(1,5)]
            block = torch.stack(rows).view(torch.uint8).numpy().tobytes()
            e.update(ref_file=str(rel),offset=f.tell(),length=len(block),sha=gram.sha(block),
                     arms=dict(zip(gram.design.ARMS,map(gram.tensor_digest,rows))),
                     foreign_ref="other",mask="excluded",age=3,truth="excluded")
            entries["qwen",s,"view"] = e
            f.write(block)
    (base/"inputs.jsonl").write_text("stubbed index")
    meta = dict(gate={"qwen":False,"ad":False}, packets=2880,
                sha={k:gram.digest(base/k) for k in ("inputs.jsonl","rows.bin")})
    gram.write_json(base/"audit.json",meta)
    gram.write_json(proof,dict(manifest=gram.X_MANIFEST, packets=2880,
                               inputs={str(f):gram.digest(f) for f in base.iterdir()},gate=meta["gate"]))
    return entries,meta


class InputTests(unittest.TestCase):
    def test_wire_and_mutation(self):
        ref,q = sample()
        f = BytesIO()
        info,dose = gram.packet(f,identity(ref,q),ref,q)
        self.assertTrue(info["valid"],dose)
        self.assertEqual(list(info["arms"]),list("agdhe"))
        self.assertEqual([(z["arm"],z["seed"]) for z in dose],[("g",42),("d",42),("h",43),("e",43)])
        self.assertEqual(f.getvalue(),gram.op.encode(q,ref)+gram.op.encode(q,ref,False))
        out = gram.read_rows(f,info,ref,q)
        self.assertIs(out["a"],q)
        self.assertTrue(all(t.dtype==torch.bfloat16 and t.device.type=="cpu" for t in out.values()))
        for bad,z,r,x in ((BytesIO(f.getvalue()[:-1]),info,ref,q),(f,dict(info,offset=1),ref,q),
                          (f,info,ref.flip(0),q),(f,info,ref,q.flip(0)),
                          (f,dict(info,arms=dict(info["arms"],e=info["arms"]["g"])),ref,q)):
            with self.assertRaises(ValueError):
                gram.read_rows(bad,z,r,x)

    def test_infeasible_diagonal_retains_full(self):
        ref = torch.eye(16,3584,dtype=torch.bfloat16)
        q = torch.zeros(12,3584,dtype=torch.bfloat16)
        q[:,16] = 1
        q[0,22],q[1,22] = 1,-1
        f = BytesIO()
        info,rows = gram.packet(f,identity(ref,q),ref,q)
        self.assertEqual(len(f.getvalue()),30664)
        self.assertFalse(info["valid"])
        self.assertEqual([z["decoded"] for z in rows],[True,False,True,False])
        self.assertIn("non-PSD",rows[1]["error"])
        self.assertIsNone(info["arms"]["e"])
        self.assertFalse(any(r["fidelity"] for r in rows))
        with self.assertRaises(ValueError):
            gram.read_rows(f,info,ref,q)

    def test_completed_diagonal_same_wire_exact_full(self):
        ref = torch.eye(16,3584,dtype=torch.bfloat16)
        q = torch.zeros(12,3584,dtype=torch.bfloat16)
        q[:,16] = 1
        for j,scale in enumerate((.125,1,1,1,1,1)):
            q[2*j,17+j],q[2*j+1,17+j] = scale,-scale
        left,right = BytesIO(),BytesIO()
        old,_ = gram.packet(left,identity(ref,q),ref,q)
        new,dose = gram.packet(right,identity(ref,q),ref,q,complete=True)
        self.assertFalse(old["valid"])
        self.assertTrue(new["valid"],dose)
        self.assertEqual(left.getvalue(),right.getvalue())
        self.assertEqual([old["arms"][a] for a in "agh"],[new["arms"][a] for a in "agh"])
        rows = gram.read_rows(right,new,ref,q,complete=True)
        self.assertEqual(gram.tensor_digest(rows["d"]),new["arms"]["d"])
        self.assertTrue(all(z["fidelity"] for z in dose))
        self.assertGreater(dose[1]["iterations"],0)
        with self.assertRaises(ValueError):
            gram.read_rows(right,new,ref,q)

    def test_thresholds_by_seed_and_support(self):
        rows = [dict(arm=a,view_id=v,support=s,seed=t,decoded=True,valid=True,fidelity=True,
                     pair_angle_gap_mean=.02,actual_offdiag_rel=.01 if v else 0.,target_offdiag_rel=.01)
                for s in gram.SUPPORTS for t,pair in gram.SEEDS.items() for a in pair for v in range(10)]
        def gates():
            return [z["gate"] for z in gram.summarize(rows,10)[1]]
        self.assertEqual(gates(),[True]*4)
        rows[1]["actual_offdiag_rel"] = .009999
        rows[20]["pair_angle_gap_mean"] = .02001
        rows[-1]["fidelity"] = False
        self.assertEqual(gates(),[False,False,True,False])
        rows[-1] = rows[-2]
        with self.assertRaises(ValueError):
            gates()

    def test_ticket_and_proof_join_with_b8_risk_gate_closed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gram,"N",1):
            root = Path(tmp).resolve()
            folder = root/"summary/gram-input"
            with patch.object(gram.b8,"index",return_value=fixture(root)):
                gram.run(root,folder)
                entries = gram.index(root)
                self.assertEqual(set(entries),{("R1","view"),("R2","view")})
                with (folder/"packets.bin").open("rb") as stream:
                    for i,s in enumerate(gram.SUPPORTS):
                        e = entries[s,"view"]
                        self.assertFalse(set(e)&{"mask","age","truth","foreign_ref"})
                        self.assertEqual(e["offset"],i*30664)
                        gram.read_rows(stream,e,*sample(i+51))
                ticket = folder/"audit.json"
                saved = ticket.read_bytes()
                gram.write_json(ticket,dict(json.loads(saved),gate=False))
                with self.assertRaisesRegex(ValueError,"gate"):
                    gram.index(root)
                ticket.write_bytes(saved)
                with (folder/"main.csv").open("a") as f:
                    f.write("modified")
                with self.assertRaisesRegex(ValueError,"artifact"):
                    gram.index(root)
                (root/"summary/subspace-design/audit.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"B8 proof"):
                    gram.source(root)

    def test_rank_loss_does_not_drop_views(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gram,"N",1):
            root = Path(tmp).resolve()
            folder = root/"summary/gram-input"
            with patch.object(gram.b8,"index",return_value=fixture(root,True)):
                gram.run(root,folder)
                with (folder/"main.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows),8)
                self.assertTrue(all("rank" in r["error"] for r in rows[4:]))
                ticket = json.loads((folder/"audit.json").read_bytes())
                self.assertEqual([z["invalid"] for z in ticket["decision"]],[0,0,1,1])
                self.assertFalse(ticket["gate"])
                with self.assertRaisesRegex(ValueError,"gate"):
                    gram.index(root)
