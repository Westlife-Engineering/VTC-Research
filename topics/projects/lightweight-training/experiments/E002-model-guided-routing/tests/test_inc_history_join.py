"""O5 input provenance, and an optional read-only full historical join."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from e002 import inc_history_check as ck, inc_history_stats as stats
from e002.runlog import tensor_digest


class Binding(unittest.TestCase):
    def test_enforce_bank(self):
        cert = dict(prefix_sha="p", columns=[1,2,3,4], arm="b", initial_sha="z", bank_sha="l", direct=True)
        stock = dict(cert, bank_sha="a", arm="a")
        data = dict(cert, live_sha="a", steps=4)
        ck.binding(cert, data, stock, 4)
        for k in data:
            with self.subTest(k=k), self.assertRaises(ValueError):
                ck.binding(cert, {**data, k:None}, stock, 4)

    def test_dose_grouping(self):
        for kind,keys in (("capture",ck.op.CAPTURE_MEASURES),("delivery",ck.op.DELIVERY_MEASURES)):
            data = [[[n]*len(keys) for _ in range(28)] for n in (1,4)]
            group = (kind,"ad","R2","same","r","both",True)
            table = ck.dose_rows({group:data})[kind]
            self.assertEqual([row["layer"] for row in table], list(range(1,29)))
            self.assertTrue(all((row["min_changed"],row["changed"],row["max_changed"])==(1,2.5,4)
                                for row in table))
            with self.assertRaises(ValueError):
                ck.dose_rows({group:[d[1:] for d in data]})


@unittest.skipUnless(os.environ.get("E002_CHECK_HISTORY")=="1", "set E002_CHECK_HISTORY=1 with an X child")
class FullPreflight(unittest.TestCase):
    def test_inputs(self):
        w = ck.w
        root = Path(os.environ["E002_RUN"])
        x = w.history(root)
        sample = w.Sample(root/"dataset")
        pairs,groups,manifest = ck.c.cohort(root/"dataset/data",{})
        self.assertEqual((len(pairs),len(groups),manifest),(360,720,w.X_MANIFEST))
        donors = w.camera.allocation(sample)
        entries,_ = w.b8.index(x)
        refs = w.references(entries)
        seen = 0
        for m in ("qwen","ad"):
            lm = ck.score.tokenizer(m)
            lm.device = torch.device("cpu")
            lm.vl = SimpleNamespace(get_input_embeddings=lambda:lambda ids:torch.zeros(
                *ids.shape, 3584, dtype=torch.bfloat16))
            records = w.j5(x,m)
            self.assertEqual(len(records),2160)
            for (k,qid),(saved,loc) in records.items():
                q = sample.by_question[qid]
                i,v,s = q["pair_id"],q["view_id"],w.camera.SUP[k]
                p = pairs[i]
                rid = donors[i][k]
                for t in stats.META:
                    self.assertIn(t,p)
                sel = saved["selection"]
                check = lambda row: ck.physical(row,lm,q,m,s,rid,entries[m,s,v],refs[m,rid])
                self.assertEqual(check(sel), saved["input"])
                self.assertEqual(loc["key"], saved["key"])
                y = ck.score.decode(saved,q,lm)
                row = {j:"" if u is None else str(u) for j,u in y.items()}
                row["role"] = q["role"]
                stats.readings(row,y["yes"],y["invalid"],y["changed_tie"])
                if seen%2160==0:
                    for field in ("ref_pixels","pos_sha256","template_sha256","endpoint","row_hashes",
                                  "support","support_view_id","query_cells","comparison"):
                        with self.subTest(field=field),self.assertRaises(ValueError):
                            check({**sel,field:None})
                    ad = m=="ad"
                    n = 676 if ad else 576
                    width = 100 if ad else 24
                    ids = lm.ids_for(lm.template(q["body"]),[n,n])
                    ij = torch.arange(576)
                    xy = torch.stack((ij*0,ij//24,ij%24))
                    if ad:
                        xy = torch.cat((xy,torch.arange(100).repeat(3,1)),1)
                    def words(t,count):
                        return torch.arange(t,t+count).repeat(3,1)
                    pos = torch.cat((words(0,15),15+xy,words(15+width,2),17+width+xy,
                                     words(17+2*width,ids.numel()-2*n-17)),1)[:,None]
                    pack = lm.assemble(ids,pos,[torch.zeros(576,3584,dtype=torch.bfloat16)]*2,
                                       [ij,ij],q["body"])
                    self.assertEqual(ck.op._layout(pack), saved["input"]["length"])
                    self.assertEqual(tensor_digest(pack.pos),sel["pos_sha256"])
                    self.assertEqual(int(pack.pos.max()),sel["endpoint"])
                seen += 1
        self.assertEqual(seen,4320)


if __name__=="__main__":
    unittest.main()
