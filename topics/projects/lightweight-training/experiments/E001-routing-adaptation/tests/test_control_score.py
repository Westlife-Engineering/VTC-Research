"""CPU-only visibility control fixtures, with no model calls or external data."""
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from unittest import TestCase, mock

from lt.control_score import LOCK, aligned, digest, main, matched_stats, threshold_table
from lt.score_io import FIELDS
if __package__:
    from .test_score import view, write, predictions, pick
else:
    from test_score import view, write, predictions, pick


def panel(name):
    rows = []
    for i, (state, pixels) in enumerate((("visible", 5), ("normal", 0), ("visible", 5000), ("invisible", 0))):
        r = view(i, state, pixels)
        r["image_sha256"] = f"photo{i}"
        if "pair" in name:
            r.update(pair_id=f"pair{i//2}", mate_view_id=f"view{i^1}")
        q = r["questions"]["vis"]
        if name.endswith("_rev"):
            q.update(prompt="vis\nA. No\nB. Yes\nChoose one", option_ids=dict(A="No", B="Yes"),
                     options=dict(A="No", B="Yes"), target=1-q["target"])
            q["answer"] = q["letters"][q["target"]]
        for item in r["questions"].values():
            item["question_id"] = name + "-" + item["question_id"]
        rows.append(r)
    return rows


def save(path, values):
    path.write_text(json.dumps(values))


class ControlTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.names = ["dev1", "dev1_rev", "dev1_pair", "dev1_pair_rev"]
        self.names += [name.replace("dev1", "dev2") for name in self.names]
        hashes = {n: digest(write(self.root / (n+".jsonl"), panel(n))) for n in self.names}
        patches = mock.patch.dict(LOCK, hashes)
        patches.start()
        self.addCleanup(patches.stop)
        host = self.root/"lt/host.py"
        host.parent.mkdir()
        host.write_text("class Text: pass\ndef template(): pass\n")
        save(self.root/"sha256.json", {"lt/host.py": digest(host)})

    def make_run(self, name, manifests, fields=("vis",), k=64, ref="fixed", weights="none"):
        folder = self.root/name
        folder.mkdir()
        paths = [self.root / (item+".jsonl") for item in manifests]
        c = dict(action="eval", adapter="none", slots=[0], k=k, ref_k=[16], source_dir=str(self.root),
                 source_hash=digest(self.root/"sha256.json"), fields=fields,
                 manifests={str(p):digest(p) for p in paths}, start=0, stop=None, stride=1,
                 panels=manifests, side=448, routes=["global"])
        save(folder/"config.json", c)
        save(folder/"request.json", dict(config_sha256=digest(folder/"config.json")))
        save(folder/"exit.json", dict(status="passed"))
        records, layouts = [], []
        for item in manifests:
            for r in panel(item):
                index = len(layouts)
                slots = [dict(idx=list(range(16)), feature_sha256=ref),
                         dict(idx=list(range(k)), feature_sha256=r["image_sha256"])]
                layouts.append(dict(id=index, slots=slots, positions=list(fields), route="global", view_id=r["view_id"]))
                for p in predictions([r], kq=k):
                    if p["field"] not in fields:
                        continue
                    q = r["questions"][p["field"]]
                    p.update(run_id=name, layout_id=index, object_id=r["object_id"], kextra=0,
                             option_order=list(q["option_ids"].values()))
                    records.append(p)
        write(folder/"pred.jsonl", records)
        with gzip.open(folder/"layouts.jsonl.gz", "wt") as stream:
            stream.writelines(json.dumps(o)+"\n" for o in layouts)
        counts = {}
        for label in manifests:
            ids = {q["question_id"] for r in panel(label) for q in r["questions"].values()}
            part = [r for r in records if r["question_id"] in ids]
            write(folder/("panel-"+label+".jsonl"), part)
            counts[label] = len(part)
        save(folder/"result.json", dict(complete=True, weights=weights, processed=len(layouts), panels=counts,
                                        layouts=len(layouts), predictions=len(records)))
        return str(folder)

    def score(self, *runs):
        out = self.root/"out"
        main(["--root", str(self.root), "--dev", "dev1", "--runs", *runs, "--out", str(out), "--bootstrap", "32"])
        tables = {}
        for path in out.glob("*.csv"):
            with path.open() as stream:
                tables[path.stem] = list(csv.DictReader(stream))
        return tables

    def test_mixed_batch_projection(self):
        a = self.make_run("a", ["dev1"], FIELDS)
        b = self.make_run("b", ["dev1_rev"])
        t = self.score(a, b)
        row = pick(t["pairs"], subset="all", metric="four_ok")
        self.assertEqual((row["n"], row["count"], row["pair_source"]), ("2", "2", "reused"))
        self.assertEqual(pick(t["order"], subset="all", metric="both_ok")["n"], "4")
        self.assertTrue(all(float(r["auroc"]) == 1 for r in t["auroc"]))
        self.assertEqual(len(t["thresholds"]), 3)

    def test_direct_both_orders(self):
        t = self.score(self.make_run("direct", self.names))
        row = pick(t["pairs"], subset="normal", metric="four_ok")
        self.assertEqual((row["n"], row["count"], row["pair_source"]), ("1", "1", "direct"))
        self.assertEqual(len(t["errors"]), 8)

    def test_reject_panel_mismatch(self):
        d = self.make_run("direct", self.names)
        (Path(d)/"panel-dev2_pair_rev.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "panel index drift"):
            self.score(d)

    def test_reject_protocol_drift(self):
        a = self.make_run("a", ["dev1"])
        for i, kwargs in enumerate((dict(ref="drift"), dict(k=16), dict(weights="bad"))):
            b = self.make_run("b"+str(i), ["dev1_rev"], **kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.score(a, b)

    def test_reject_partial_and_duplicate(self):
        a = self.make_run("a", ["dev1"])
        b = self.make_run("b", ["dev1_rev", "dev1_pair"])
        with self.assertRaisesRegex(ValueError, "missing predictions"):
            self.score(a, b)
        with self.assertRaisesRegex(ValueError, "duplicate vis"):
            self.score(a, a)

    def test_order_flip_and_pair_dependence(self):
        a, b = panel("dev1_pair"), panel("dev1_pair_rev")
        def answers(rows):
            preds = {}
            for p in predictions(rows):
                if p["field"] == "vis":
                    q = next(r for r in rows if r["view_id"] == p["view_id"])["questions"]["vis"]
                    p.update(option_order=list(q["option_ids"].values()), pred="A", logits=[3, 0])
                    preds[p["question_id"]] = p
            return preds
        items = aligned(a, b, answers(a), answers(b))
        self.assertTrue(all(r["semantic_flip"] and r["mean_margin"] == 0 for r in items))
        out = list(matched_stats(items, 20, 1))
        self.assertEqual(pick(out, subset="all", metric="four_ok")["count"], 0)
        self.assertEqual(pick(out, subset="all", metric="mean_rank_tie")["count"], 2)

    def test_threshold_boundaries_and_independent_normals(self):
        def item(i, score, state="normal"):
            return dict(group_id=i, visibility=state, tiny=state=="visible", original_margin=score,
                        reverse_margin=-score, mean_margin=0)
        cal = [item(i, i+1) for i in range(480)]
        dev = [item(500, 456), item(501, 457, "visible"), item(502, 432, "invisible")]
        result = list(threshold_table(dev, cal, 0, 1, True))
        row = pick(result, mode="original", target="5%", cal_n=480)
        self.assertEqual((row["threshold"], row["cal_alarms"]), (456, 24))
        self.assertEqual((row["normal_fpr"], row["tiny_recall"]), (0, 1))
        self.assertEqual(pick(result, mode="original", target="10%", cal_n=480)["threshold"], 432)
        self.assertEqual(pick(result, mode="mean", target="10%", cal_n=480)["cal_alarms"], 0)
        self.assertEqual(pick(result, mode="original", target="5%", cal_n=240)["threshold"], 228)
        with self.assertRaisesRegex(ValueError, "independent"):
            list(threshold_table(dev+[cal[0]], cal, 0, 1))
