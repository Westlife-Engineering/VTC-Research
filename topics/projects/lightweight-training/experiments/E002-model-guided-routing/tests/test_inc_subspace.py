"""Audit the margin/threshold chain with both models and the one-model stop path."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest

from test_inc_binary_contrasts import fixture
from e002.inc_fuse import sha
from e002 import inc_subspace as worker, inc_subspace_stats as stats


class SubspaceRecords(unittest.TestCase):
    def test_parent_and_line(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"work/mlp01/unit/answers/mlp.jsonl"
            path.parent.mkdir(parents=True)
            old=dict.fromkeys(worker.KEEP,None)
            row=dict(old,key=["a","v::binary"],test="inc-mlp",model="ad",support="R1",
                     selection=dict(row_hashes=list("abcd"),support_view_id="ref"))
            row.update(view_id="v")
            raw=json.dumps(row).encode()
            path.write_bytes(b"{}\n"+raw+b"\n")
            entry=dict(model="ad",support="R1",view_id="v",row_sha=sha(raw),shard="unit",line=2,
                       row_hashes=list("abcd"),ref="ref")
            key=("ad","R1","v")
            self.assertEqual(worker.parents(root,[entry])[key]["view_id"],"v")
            for change in (dict(line=1),dict(ref="bad"),dict(view_id="t"),dict(row_hashes=list("abce"))):
                with self.assertRaises(ValueError):
                    worker.parents(root,[{**entry,**change}])

    def test_contrasts(self):
        design,x=fixture()
        models=["qwen","ad"]
        source={}
        for m in models:
            for s in ("R1","R2"):
                for i,k in enumerate(design.ids):
                    for j,role in enumerate(("visible","normal")):
                        for a in stats.ARMS:
                            v=x[i,j,0]+(100 if a=="r" and j==0 and m=="qwen" else 0.)
                            choice="Yes" if v>0 else "No"
                            source[(m,s,k,role),a]=dict(m=v,yes=int(v>0),tie=0,changed_tie=0,
                                invalid=0,pred=choice,period=choice,strict=choice,library=choice)
        table,ok=stats.analyze(models,design,source)
        self.assertTrue(ok)
        wins={z["model"] for z in table["decision"] if z["passed"]}
        self.assertEqual(wins,{"qwen"})
        item=next(t for t in table["cross"] if t["arm"]=="r" and t["metric"]=="within_auc")
        self.assertLess(item["hi"],0)
        one,ok=stats.analyze(["ad"],design,source)
        self.assertFalse(ok)
        self.assertNotIn("cross",one)
