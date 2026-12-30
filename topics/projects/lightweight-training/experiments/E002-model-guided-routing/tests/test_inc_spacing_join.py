"""Exercise the O6 factorial comparisons, receipt binding and physical pairing."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from e002 import inc_spacing as worker, inc_spacing_check as check, inc_spacing_stats as stats

if __package__:
    from .test_inc_history_stats import fixture
else:
    from test_inc_history_stats import fixture


class SpacingJoin(unittest.TestCase):
    def test_binding(self):
        d = dict(prefix_sha="p",normal_sha="n")
        r = dict(d,model="qwen",arm="t",direct=False,steps=6)
        worker.bind(r,"qwen","t",False,d,6)
        for field in r:
            with self.assertRaises(ValueError):
                worker.bind({**r,field:None},"qwen","t",False,d,6)
        natural = dict.fromkeys(worker.h.b8.KEEP,"a")
        natural.update(answer={"top":[[1],[2.5]]})
        worker.compare(dict(natural,answer={"top":([1],[2.5])}),natural)
        with self.assertRaises(ValueError):
            worker.compare(dict(natural,answer={"top":([1],[2.50000001])}),natural)

    def test_saturation_and_first_layer(self):
        data = {}
        for arm in stats.ARMS:
            v = dict.fromkeys(check.op.MEASURES,0)
            for j in ("mass","cell","window","region"):
                change = arm in ("mt" if j=="mass" else "it")
                v[j+"_after"] = .02 if change else 0
            data[arm] = {"doses":[list(v.values())]}
        self.assertEqual(len(check.layer1(data)),4)
        data.pop("a")
        self.assertEqual(len(check.layer1(data)),3)
        data["i"]["doses"][0][1]=.01
        with self.assertRaises(ValueError):
            check.layer1(data)

    def test_comparisons(self):
        # A component is needed when the other component is present and when absent.
        z = {("a","same"):4,("a","shift"):0,("i","same"):3,("i","shift"):1,
             ("m","same"):2,("m","shift"):1,("t","same"):2,("t","shift"):1}
        x = stats.st.effects({k:dict(D=v) for k,v in z.items()},stats.ARMS,stats.EXTRA)
        self.assertEqual(x["m-t","A"]["D"],0)
        self.assertEqual(x["i-t","A"]["D"],1)
        self.assertEqual(x["a-t","A"]["D"],3)
        self.assertEqual(x["a-i","A"]["D"],2)

    def test_reader_signs(self):
        rows = []
        for m,sgn in (("ad",1),("qwen",-1)):
            for s in ("R1","R2"):
                for c in ("a","a-i","a-m","a-t","m-t","i-t"):
                    for term in ("A","same"):
                        for k in ("D","mN","within_auc","batch_hit10","batch_fp10","V_yes","N_yes"):
                            v = (1 if c=="a" else sgn) * (-.1 if k in ("mN","batch_fp10","N_yes") else .1)
                            rows.append(dict(model=m,support=s,contrast=c,term=term,metric=k,
                                             value=v,lo=v-.02,hi=v+.02))
        def testrows():
            return list(stats.decisions(rows))
        self.assertTrue(all(r["conditional"] and r["mass"] for r in testrows()))
        self.assertEqual([r["shortlist"] for r in testrows()],[0,0,1,1])
        for row in rows:
            if row["contrast"]=="m-t" and row["term"]=="A" and row["metric"]=="D":
                row["lo"] = row["hi"] = row["value"] = 0
        self.assertTrue(all(not r["conditional"] and r["mass"] for r in testrows()))
        for row in rows:
            if row["contrast"]=="a-t" and row["term"]=="same" and row["metric"]=="D":
                row["value"]=0
        self.assertTrue(all(not r["long_read"] for r in testrows()))

    def test_crossed_cameras(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            meta,_,_ = fixture(root)
            src = root/"summary/spacing"
            (root/"summary/history").rename(src)
            with (src/"cases.csv").open() as f:
                rows = list(csv.DictReader(f))
            first = []
            for z in rows:
                z["arm"]=dict(zip(stats.st.ARMS,stats.ARMS,strict=True))[z["arm"]]
                if z["arm"]=="i":
                    first.append(dict(z,**{k+"_"+t:.1 for k in ("region","window","cell") for t in ("before","after")}))
            stats.table(src/"cases.csv",rows)
            stats.table(src/"first.csv",first)
            meta.update(stage="spacing01",sha={k:stats.digest(src/k) for k in ("cases.csv","first.csv")})
            (src/"audit.json").write_text(json.dumps(meta))
            out = root/"summary/spacing-stats"
            with patch.object(stats.st,"X_MANIFEST",meta["manifest"]), patch.object(stats.st,"DRAWS",60):
                stats.run(root,out)
            audit = json.loads((out/"audit.json").read_bytes())
            self.assertEqual(audit["manifest"],meta["manifest"])
            self.assertEqual(audit["answers"],23040)
            with (out/"main.csv").open() as f:
                effects = list(csv.DictReader(f))
            self.assertTrue(any(z["contrast"]=="i-m" and z["term"]=="A" for z in effects))
            with (out/"first.csv").open() as f:
                first = list(csv.DictReader(f))
            self.assertEqual(len(first),216)
            self.assertTrue(all(abs(float(z["value"]))<1e-9 for z in first if z["term"]=="A"))


if __name__=="__main__":
    unittest.main()
