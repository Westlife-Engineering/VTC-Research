"""Synthetic inputs and CPU tensors only. No parent predictions or model required."""
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import reference_score as rs
from lt.score_io import NAMES, NONE


class ToyTokenizer:
    def get_vocab_size(self):
        return 128

    def decode(self, ids, skip_special_tokens):
        return chr(ids[0])

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=[12] + [151655, 13] * text.count("<|image_pad|>"))


def tensor(root, vid, sha):
    return (torch.arange(256).reshape(256, 1) % 4 + ord(vid[0])).bfloat16()


def row(i, suffix):
    state = ["visible", "normal", "invisible"][i]
    truth = ["Yes", "HS", "upper-left", "HS@upper-left"] if i == 0 else ["No"] + [NONE]*3
    questions = {}
    for f, value in zip(rs.FIELDS, truth):
        options = (["HS@upper-left", "HS@lower-left", "AK@upper-left", "AK@lower-left", NONE]
                   if f == "binding" else list(NAMES[f]))
        ids = dict(zip("ABCDEFGHI", options))
        strings = {k: NAMES[f][v] for k, v in ids.items()}
        prompt = "\n".join([f, *(f"{k}. {v}" for k, v in strings.items()), "Choose one"])
        target = options.index(value)
        questions[f] = dict(letters=list(ids), option_ids=ids, answer=list(ids)[target], target=target,
                            options=strings, semantic_answer=value, prompt=prompt, question_id=f"{i}:{f}")
    refs = list({"": "ab", "_refswap": "ba", "_ref2027": "cd"}[suffix])
    return dict(group_id=f"g{i}", object_id=f"o{i}", view_id=f"v{i}", image_sha256=f"hash{i}",
                image=f"{i}.png", category="cat", camera="C1", visibility=state, mask_pixels=int(i == 0),
                questions=questions, support_view_ids=refs, supports=refs, support_group_ids=refs,
                support_sha256s=refs, scope="per-camera", role="design", support_role="bank",
                seed=2027 if suffix == "_ref2027" else 42)


def config(mode):
    suffix, slots, kr = rs.MODES[mode]
    return dict(action="eval", arch="m512", adapter="m512", init_sha256=rs.INIT,
                model_revision=rs.MODEL, dataset_revision=rs.DATA, attention="sdpa", deterministic=True,
                precision="BF16 host / FP32 adapter", side=448, taps=[8, 16, 24], k=64,
                start=0, stride=1, stop=None, fields=list(rs.FIELDS), routes=list(rs.ROUTES),
                panels=["dev1"+suffix, "dev2"+suffix], slots=slots, ref_k=kr)


def trace(root, tok, mode, r, route, number):
    _, slots, kr = rs.MODES[mode]
    vids = [r["support_view_ids"][s] for s in slots]
    refs = [rs.pool(root, vid, vid, k) for vid, k in zip(vids, kr)]
    idx = list(range(64))
    query = dict(idx=idx, sources=[[i] for i in idx], meta=dict(name=route, k=64, hw=[16, 16]),
                 feature_sha256=rs.signature(tensor(None, r["view_id"], None)[idx]))
    if route in ("lf", "ub"):
        query["meta"].update(shot=len(slots), branch=route)
    t = dict(id=number, view_id=r["view_id"], route=route, slots=[*refs, query], positions=[])
    preds = []
    for f, q in r["questions"].items():
        seq = rs.sequence(tok, q["prompt"], len(slots))
        h, length = rs.position(seq, t["slots"])
        t["positions"].append(h)
        letter = q["answer"]
        if mode == "B" and f == "vis":
            letter = "B" if letter == "A" else "A"
        preds.append(dict(run_id=mode, adapter="m512", route=route, field=f, object_id=r["object_id"],
                          group_id=r["group_id"], view_id=r["view_id"], support_view_ids=vids,
                          question_id=q["question_id"], kq=64, kr=kr, kextra=0, length=length,
                          layout_id=number, target=q["target"], option_order=list(q["option_ids"].values()),
                          prompt_sha256=sha256(q["prompt"].encode()).hexdigest(),
                          first_id=ord(letter), pred=letter, logits=[int(x == letter) for x in q["letters"]]))
    return t, preds


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tok = ToyTokenizer()
        fake = patch.object(rs, "cached", new=tensor)
        fake.start()
        self.addCleanup(fake.stop)
        self.addCleanup(rs.pool.cache_clear)

    def test_identification(self):
        for m in rs.MODES:
            self.assertEqual(rs.identify(config(m)), m)
        for change in (dict(routes=["wide"]*4), dict(ref_k=[8]), dict(slots=[1]),
                       dict(mass_base="wide"), dict(k=128), dict(init_sha256="bad")):
            with self.assertRaises(ValueError):
                rs.identify(dict(config("A"), **change))
        self.assertEqual(rs.identify(dict(config("AB8"), routes=[*rs.ROUTES, "r69-2s"])), "AB8")

    def test_mrope(self):
        # Text positions 0,17,34,51 follow the 16-wide native grid advances.
        seq = rs.sequence(self.tok, "q", 2)
        h, n = rs.position(seq, [{"idx": [0]}, {"idx": [17]}, {"idx": [255]}])
        expected = np.array([[0, 1, 17, 18, 34, 35, 51], [0, 1, 17, 19, 34, 50, 51],
                             [0, 1, 17, 19, 34, 50, 51]], dtype="<i8")
        self.assertEqual((h, n), (sha256(expected.tobytes()).hexdigest(), 7))

    def test_layout(self):
        r = row(0, "")
        t, _ = trace(self.root, self.tok, "AB8", r, "wide", 0)
        refs = t["slots"][:-1]
        z = tensor(None, r["view_id"], None)
        rs.layout(t, "wide", r, 0, refs, z)
        self.assertEqual(refs[1]["idx"], [0, 4, 8, 12, 128, 132, 136, 140])
        self.assertNotEqual(refs[0]["feature_sha256"], refs[1]["feature_sha256"])
        for invalid, value in ((refs[::-1], z), ([refs[0]]*2, z), (refs, z+5)):
            with self.assertRaises(ValueError):
                rs.layout(t, "wide", r, 0, invalid, value)
        t["slots"][-1]["idx"][1] = 0
        with self.assertRaises(ValueError):
            rs.layout(t, "wide", r, 0, refs, z)

    def test_duplicate_control_and_identity(self):
        r = row(0, "")
        t, ps = trace(self.root, self.tok, "AA8", r, "wide", 0)
        def validate(p):
            return rs.prediction(self.tok, p, r, "vis", "AA8", "AA8", "wide", t, 0)
        self.assertEqual(validate(ps[0]), "0:vis")
        for bad in (ps[1], dict(support_view_ids=["a", "b"]), dict(object_id="other"),
                    dict(kr=[16, 16]), dict(question_id="other"), dict(option_order=[]),
                    dict(first_id=0), dict(logits=[1, float("nan")]), dict(length=1), dict(layout_id=5)):
            with self.assertRaises(ValueError):
                validate(dict(ps[0], **bad))
        t["positions"][0] = "wrong"
        with self.assertRaises(ValueError):
            validate(ps[0])

    def test_invariance_warning(self):
        pairs = [dict(base_adapter="AB8", adapter="BA8", route="wide")]
        rs.layout_stats({("AB8", "wide"): [range(64)], ("BA8", "wide"): [range(1, 65)]}, pairs)
        self.assertEqual(pairs[0]["common_query_min"], 63)
        self.assertTrue(pairs[0]["investigate_drift"])

    def test_manifest_join(self):
        folder = self.root/"manifests"
        folder.mkdir()
        locks = {}
        for suffix in ("", "_refswap", "_ref2027"):
            name = "dev1"+suffix
            path = folder/(name+".jsonl")
            with path.open("w") as stream:
                for i in range(3):
                    r = row(i, suffix)
                    if suffix:
                        r.update(question_seed=42, control=name, version="lt-reference-v1")
                    stream.write(json.dumps(r)+"\n")
            locks[name] = rs.digest(path)
        with patch.object(rs, "LOCKS", locks), patch.object(rs, "N", 3):
            banks, lookup = rs.panels(self.root, "dev1")
            self.assertEqual(len(lookup), 12)
            self.assertEqual(banks["_refswap"][0]["support_view_ids"], ["b", "a"])
            path.write_text(path.read_text().replace("0:vis", "0:bad"))
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                rs.panels(self.root, "dev1")
            locks[name] = rs.digest(path)
            with self.assertRaisesRegex(ValueError, "questions"):
                rs.panels(self.root, "dev1")

    def test_synthetic_dev2(self):
        banks = {s: [row(i, s) for i in range(3)] for s in ("", "_refswap", "_ref2027")}
        qs = {q["question_id"]: (r, f, q) for r in banks[""] for f, q in r["questions"].items()}
        runs = []
        for m, (suffix, _, _) in rs.MODES.items():
            path = self.root/m
            path.mkdir()
            runs.append(path)
            with gzip.open(path/"layouts.jsonl.gz", "wt") as layouts, (path/f"panel-dev2{suffix}.jsonl").open("w") as pred:
                for i, r in enumerate(banks[suffix]*2):
                    for j, route in enumerate(rs.ROUTES):
                        t, ps = trace(self.root, self.tok, m, r, route, i*4+j)
                        layouts.write(json.dumps(t)+"\n")
                        if i >= 3:
                            for p in ps:
                                pred.write(json.dumps(p)+"\n")
        def receipt(root, path):
            return path.name, config(path.name), {}
        with patch.object(rs, "provenance", new=receipt), patch.object(rs, "N", 3):
            arms, layouts, info = rs.audit(self.root, "dev2", self.tok, banks, runs[::-1])
        summary = rs.report(self.root, "dev2", banks, qs, arms, layouts, info, 10, 42, [])
        self.assertEqual(len(summary["arms"]), 32)
        self.assertEqual(summary["panel"]["groups"], 3)
        self.assertEqual(summary, rs.read(self.root/"summary.json"))
        banks["_ref2027"][0]["support_view_ids"][0] = "a"
        arms["C", "wide"]["0:vis"]["logits"][0] += 2
        same = rs.repeatability(banks, arms, layouts)[0]
        self.assertEqual((same["groups"], same["changed_option_vectors"], same["max_abs_logit_delta"]), (1, 1, 2))
        for f, h in summary["outputs"].items():
            self.assertEqual(rs.digest(self.root/f), h)
        for arm in summary["arms"]:
            if arm["adapter"] == "AA8":
                self.assertEqual((arm["shot"], arm["slots"], arm["format_diagnostic"]), (1, [0, 0], True))
        with (self.root/"paired.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["pair"] == "wide_A_B" and r["field"] == "vis"]
        hit = next(r for r in rows if r["mode"] == "first" and r["metric"] == "accuracy" and r["subset"] == "all")
        self.assertEqual((hit["rescued"], hit["lost"], hit["retained"]), ("0", "3", "0"))
        auc = next(r for r in rows if r["metric"] == "auroc" and r["subset"] == "visible_vs_both")
        self.assertEqual(float(auc["delta"]), -1.0)
