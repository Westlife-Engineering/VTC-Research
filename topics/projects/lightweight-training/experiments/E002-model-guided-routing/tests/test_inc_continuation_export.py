"""Exercise the evidence reader on synthetic outcomes. No live worker files."""
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from e002 import inc_continuation_page as page, inc_continue_release as release
from e002 import inc_history_stats as history, inc_spacing_stats as spacing, inc_sender_stats as sender
from e002.inc_account import table

if __package__:
    from .test_inc_history_stats import fixture
    from .test_inc_sender_stats import cases
else:
    from test_inc_history_stats import fixture
    from test_inc_sender_stats import cases


class Parse(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids,self.targets,self.links,self.tags = [],[],[],[]
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append(tag)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        for k in ("for","aria-controls"):
            if k in attrs:
                self.targets.append(attrs[k])
        if "href" in attrs:
            self.links.append(attrs["href"])


class Export(unittest.TestCase):
    def test_manual_v7_changes(self):
        rows = []
        for i in range(360):
            for s in ("R1","R2"):
                for arm in ("a","y"):
                    row = dict(pair_id=str(i),support=s,arm=arm,product="p",batch="x",camera="c",bin="b",code="d",
                               V_location_truth="A",V_binary=0,N_binary=1,V_type=0,V_location=0,V_joint=0,
                               v=0,n=0,V_location_tie="0",V_location_pred="B",V_location_library_changed=0,
                               V_binary_pred="No",N_binary_pred="No",V_type_pred="B")
                    if not i and arm=="y":
                        row.update(V_location=1,V_location_tie="1",V_location_pred="A",N_binary=0,N_binary_pred="Yes")
                    rows.append({k:str(v) for k,v in row.items()})
        events,tally = release.cross_tasks(rows)
        self.assertEqual(len(events),2)
        for z in tally:
            self.assertEqual((z["N_binary_lost"],z["location_with_tie"],z["location_with_binary"]),(1,1,1))
        with self.assertRaises(ValueError):
            release.cross_tasks(rows+rows[:1])

    def test_weighted_layer_summary(self):
        sample = [dict(n=1,k="x",mean=.5,min_changed=2,max_changed=7),
                  dict(n=3,k="x",mean=0.,min_changed=1,max_changed=3)]
        z, = release.doses(sample,"k","mean")
        self.assertEqual(z,dict(k="x",n=4,mean=.125,min_changed=1,max_changed=7))

    def test_panel_and_csv_joins(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            meta,_,_ = fixture(root)
            src = root/"summary"
            bundle = release.Release(dict(Z=root),root/"preview")
            with patch.object(history,"X_MANIFEST",meta["manifest"]):
                pairs,data,_ = history.load(root,{})
            for k in ("history","spacing"):
                target = src/k
                target.mkdir(exist_ok=True)
                if k=="history":
                    t = history.summarize(pairs,data,30)
                else:
                    alias = dict(zip(history.ARMS,spacing.ARMS,strict=True))
                    edited = {(i,m,s,o,alias[a],r):z for (i,m,s,o,a,r),z in data.items()}
                    t = history.summarize(pairs,edited,30,spacing.ARMS,spacing.EXTRA,spacing.decisions)
                for name in ("answers","main","products"):
                    table(bundle.out/f"{k}-{name}.csv",t[name])
                self.assertTrue(list(release.paired_flips(t["pairs"])))
                dup = t["pairs"].copy()
                dup[-1] = dup[-2]
                with self.assertRaises(ValueError):
                    list(release.paired_flips(dup))
            t = sender.summarize(*sender.index(list(cases())),draws=50)
            table(bundle.out/"sender-main.csv",t["main"])
            rows = []
            for m in ("ad","qwen"):
                for s in ("R1","R2"):
                    for g in (26,102):
                        for p in ("live","center","live-roll"):
                            rows.append(dict(model=m,support=s,gap=g,phase=p,term="same",metric="H",
                                             role="normal",lo=-.01,hi=.01,value=0))
            table(bundle.out/"affinity-main.csv",rows)
            html = page.build(bundle.out)
            tree = Parse()
            tree.feed(html)
            self.assertEqual(len(tree.ids),len(set(tree.ids)))
            self.assertTrue(set(tree.targets)<=set(tree.ids))
            self.assertEqual(tree.tags.count("article"),4)
            self.assertNotIn("script",tree.tags)
            self.assertTrue(all("://" not in f for f in tree.links))
            self.assertEqual(html.count('name="panel"'),4)
            self.assertIn("−",html)
            self.assertEqual(html,page.build(bundle.out))

    def test_index_uses_actual_counts_and_refuses_unknown_table(self):
        rows = {"sender-main":{"records":1031},"cost":{"records":1}}
        self.assertIn("[sender-main](sender-main.csv)（1,031）",page.guide(rows))
        with self.assertRaises(ValueError):
            page.guide({"other":{"records":1}})


if __name__=="__main__":
    unittest.main()
