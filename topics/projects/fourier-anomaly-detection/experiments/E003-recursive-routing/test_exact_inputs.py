"""Synthetic D91 tests. No GPU, real prompts or run registry."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import exact_inputs as ex


def hashed(s):
    return sha256(s.encode()).hexdigest()


def stop():
    pass


def fixture():
    samples, cache = {}, {}
    rows = {"R01": [], "GX": []}
    meta = dict(run="d91", source_run="r01", arms=["a", "b", "c"],
                inputs={"a": "R01", "b": "GX", "c": "GX"})
    for sid, role in (("乙", "A"), ("a", "calibration")):
        samples[sid] = dict(id=sid, role=role, sha256=hashed("image/"+sid))
        signature = dict(visual_hash=hashed("q/"+sid), ids_hash=hashed("ids"), mask_hash=hashed("mask"),
                         position_hash_full=hashed("pos"), grid=[24, 24], n=576, text_rows=37)
        cache[sid] = dict(id=sid, image=samples[sid]["sha256"], file=hashed("cache/"+sid), signature=signature)
        for arm in meta["arms"]:
            other = arm == "c" and role == "A"
            kept = list(range(1, 193)) if other else list(range(192))
            score = 1.25 if other else 0.25
            row = dict(**samples[sid], **signature, arm=arm, branch="H" if arm == "b" else "L",
                       k=192, order=kept[::-1] if arm == "b" else kept.copy(), selected=kept,
                       position_hash=hashed("other" if other else "first"), yes=-2.+score, no=-2., score=score)
            rows[meta["inputs"][arm]].append(row)
    rows["GX"].reverse()
    return samples, cache, rows, meta


def collect(samples, cache, rows, meta):
    ex.authenticate(samples, cache)
    obs = {sid: {} for sid in samples}
    for tag in ("GX", "R01"):
        ex.collect(rows[tag], tag, meta["inputs"], samples, cache, obs, stop)
    return obs


class ExactInputs(unittest.TestCase):
    def test_order_and_image_boundaries(self):
        args = fixture()
        samples, cache, rows, meta = args
        skipped = dict(rows["GX"][0], arm="unused")
        rows["GX"].append(skipped)
        obs = collect(*args)
        a = ex.assemble(samples["乙"], cache["乙"], obs["乙"], meta["arms"])
        b = ex.assemble(samples["a"], cache["a"], obs["a"], meta["arms"])
        self.assertEqual(a["branches"], {"a":"L", "b":"H", "c":"L"})
        self.assertEqual([g["arms"] for g in a["groups"]], [["a", "b"], ["c"]])
        self.assertEqual(a["groups"][0]["selected"], list(range(192)))
        self.assertEqual(a["groups"][1]["selected"], list(range(1, 193)))
        self.assertEqual(a["groups"][1]["score"], 1.25)
        self.assertEqual(b["groups"][0]["arms"], meta["arms"])
        self.assertNotEqual(a["signature"], b["signature"])
        self.assertEqual(a["cache_sha"], cache["乙"]["file"])

    def test_conflicting_readout(self):
        for mismatch in ({"position_hash": hashed("wrong")},
                         {"yes": -1.5, "no": -1.75},  # score unchanged, both log-probs changed
                         {"yes": -1.5, "score": 0.5}):
            args = fixture()
            samples, cache, rows, meta = args
            rows["R01"][0].update(mismatch)
            obs = collect(*args)
            with self.assertRaisesRegex(ValueError, "conflict"):
                ex.assemble(samples["乙"], cache["乙"], obs["乙"], meta["arms"])

    def test_reject_bad_rows(self):
        for field, value in (("id", "foreign"), ("role", "B"), ("sha256", hashed("other")),
                             ("arm", "c"), ("visual_hash", hashed("bad")), ("grid", [23, 24]),
                             ("selected", list(range(192))[::-1]), ("selected", [1]*192),
                             ("order", list(range(1, 193))), ("order", [False]+list(range(1, 192))),
                             ("k", 72), ("position_hash", "bad"), ("branch", ""),
                             ("yes", float("inf")), ("score", float("nan")), ("no", 1.)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                args = fixture()
                args[2]["R01"][0][field] = value
                collect(*args)
        args = fixture()
        del args[2]["R01"][0]["position_hash"]
        with self.assertRaisesRegex(ValueError, "position"):
            collect(*args)

    def test_cache_and_coverage(self):
        for k in ("id", "image", "file"):
            args = fixture()
            args[1]["a"][k] = "invalid"
            with self.assertRaises(ValueError):
                collect(*args)
        for mutate in (lambda d: d.pop("a"), lambda d: d["a"]["signature"].update(extra="bad")):
            args = fixture()
            mutate(args[1])
            with self.assertRaises(ValueError):
                collect(*args)
        for mutate in (lambda seq: seq.pop(), lambda seq: seq.append(deepcopy(seq[0]))):
            args = fixture()
            mutate(args[2]["GX"])
            with self.assertRaises(ValueError):
                collect(*args)

    def test_random_access_and_byte_proof(self):
        samples, cache, rows, meta = fixture()
        obs = collect(samples, cache, rows, meta)
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()/"out"
            summary = ex.build(out, meta, samples, cache, obs, stop)
            self.assertEqual((summary["images"], summary["predictions"], summary["unique"]), (2, 6, 3))
            self.assertEqual(summary["counts"]["A_unique"], 2)
            index, data = out/"index.json", out/"inputs.jsonl"
            sha = sha256(index.read_bytes()).hexdigest()
            self.assertEqual(summary["index_sha"], sha)
            self.assertEqual(summary["sha256"], sha256(data.read_bytes()).hexdigest())
            lines = data.read_bytes().splitlines(keepends=True)
            self.assertEqual([json.loads(line)["id"] for line in lines], ["a", "乙"])
            with patch.dict(os.environ, R=str(out.parent)):
                with ex.Reader("out/index.json", sha, source_run="r01") as reader:
                    self.assertEqual(reader.ids, ("a", "乙"))
                    self.assertEqual(len(reader), 2)
                    self.assertEqual(reader.count("乙"), 2)
                    self.assertEqual([r["id"] for r in reader.rows(["乙", "a"])], ["乙", "a"])
                    self.assertEqual(list(reader), [json.loads(line) for line in lines])
                    with self.assertRaises(KeyError):
                        reader["unknown"]
            with self.assertRaises(ValueError):
                ex.Reader(index, sha, source_run="different")
            with self.assertRaises(ValueError):
                ex.Reader(index, "0"*64)
            # Mutating a single original byte invalidates only that indexed line.
            data.write_bytes(lines[0]+b"X"+lines[1][1:])
            with ex.Reader(index, sha) as reader:
                self.assertEqual(reader["a"]["id"], "a")
                with self.assertRaisesRegex(ValueError, "hash"):
                    reader["乙"]
            data.write_bytes(lines[0])
            with self.assertRaisesRegex(ValueError, "size"):
                ex.Reader(index, sha)

    def test_invalid_offset_and_duplicate_group(self):
        samples, cache, rows, meta = fixture()
        obs = collect(samples, cache, rows, meta)
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()/"out"
            ex.build(out, meta, samples, cache, obs, stop)
            index = out/"index.json"
            spec = json.loads(index.read_bytes())
            spec["offsets"]["a"][0] = 1
            index.write_bytes(ex._packed(spec))
            with self.assertRaisesRegex(ValueError, "offset"):
                ex.Reader(index, ex.digest(index))
        row = ex.assemble(samples["乙"], cache["乙"], obs["乙"], meta["arms"])
        row["groups"][1]["selected"] = row["groups"][0]["selected"]
        with self.assertRaisesRegex(ValueError, "grouping"):
            ex._validate(row, "乙", meta["arms"], 2)


if __name__ == "__main__":
    unittest.main()
