"""CPU-only synthetic R01 prompts and a mocked registered study entry."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

import reuse as r


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def write(path, obj, new=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if new else "w") as f:
        f.write(json.dumps(obj)+"\n")


def read(path):
    return json.loads(path.read_text())


def sample(base, role, value):
    sid = role+"/image"
    image = dict(id=sid, dataset="sim", product="a", role=role, sha256="test"+role)
    qpos = np.arange(5,581)
    ids = np.zeros((1,613), dtype=np.int64)
    ids[0,qpos] = 151655
    mask = np.ones_like(ids)
    pos = np.arange(3*613).reshape(3,1,613)
    query = torch.zeros((576,3584), dtype=torch.bfloat16)
    # Intentionally identical prompts across IDs. ID isolation must still hold.
    sig = dict(n=576, text_rows=37, grid=[24,24], visual_hash=sha(query.view(torch.uint8).numpy()),
               ids_hash=sha(ids), mask_hash=sha(mask), position_hash_full=sha(pos))
    key = hashlib.sha256(sid.encode()).hexdigest()
    path = base/"cache/prompts"/key[:2]/(key+".safetensors")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(dict(query=query, inputs=torch.from_numpy(ids), mask=torch.from_numpy(mask),
                   pos=torch.from_numpy(pos), qpos=torch.from_numpy(qpos)),
              str(path), metadata=dict(model=r.MODEL, bank="bank", id=sid))
    index = dict(id=sid, image=image["sha256"], signature=sig, file=r.digest(path))
    rows = []
    for arm, selected in [("Full", []), ("one", list(range(192))), ("two", list(range(192)))]:
        order = selected[::-1] if arm == "two" else selected
        live = list(range(5)) + [5+i for i in selected] + list(range(581,613))
        ph = sha(pos[:, :, live]) if selected else sha(pos)
        yes, no = (value if selected else -2.125), -1.123456789123456
        rows.append(dict(**sig, id=sid, role=role, sha256=image["sha256"], arm=arm, order=order,
                         selected=selected, k=len(selected) or 576, yes=yes, no=no, score=yes-no,
                         readout_arm="one" if selected else "Full", position_hash=ph))
    return image, index, rows


class Reuse(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = base = Path(tmp.name)
        self.parent = parent = base/"runs/source"
        self.file = base/"runs/index/study.json"
        self.db = self.file.parent/"out/readouts.sqlite"
        self.path = self.db.relative_to(base)
        self.pred = parent/"attempt-001/shard-00/predictions.jsonl"
        self.pred.parent.mkdir(parents=True)
        self.rows, self.index, manifests = [], {}, {}
        for role, score in (("A", -1.0000000000000002), ("calibration", -0.0)):
            s, cc, block = sample(base, role, score)
            self.index[s["id"]] = cc
            self.rows += block
            write(base/role, s)
            manifests[role] = r.digest(base/role)
        self.save_predictions()
        write(parent/"cache_index.json", self.index)
        write(parent/"review.json", dict(details=dict(images=2, predictions=6, primary_forwards=4,
              cache_index=r.digest(parent/"cache_index.json"))))
        write(base/"bank/sim/a/verified.json", dict(product="sim/a", revision=r.MODEL,
              files={"bank.safetensors": dict(sha="bank")}))
        write(self.file, dict(run_id="index", config=dict(parents=["R01"], pred=["R01"], samples=list(manifests)),
                              receipts=dict(R01="receipt"), parents=["source"], samples=manifests))
        config = dict(**r.PROTOCOL, name="R01", write_cache=True, cache_run=None, audit=False,
                      arms=["Full","one","two"], samples=list(manifests), stage="inference")
        self.frozen = dict(run_id="source", samples=manifests, config=config, config_hash="cfg")
        self.status = dict(status="verified", receipt="receipt")
        study = SimpleNamespace(R=base, get=read, put=write, manifest=lambda k: base/k,
              info=lambda tag: (parent, self.frozen, self.status, [str(self.pred)]))
        env = patch.dict(os.environ, R=str(base), CUDA_VISIBLE_DEVICES="")
        modules = patch.dict(sys.modules, study=study)
        for p in (env, modules):
            p.start()
            self.addCleanup(p.stop)

    def save_predictions(self):
        self.pred.write_text("".join(json.dumps(x)+"\n" for x in self.rows))

    def test_reuse(self):
        r.main(self.file)
        info = read(self.db.parent/"summary.json")
        self.assertEqual(info["unique_readouts"], 4)
        self.assertEqual(info["primary_by_arm"], {"Full": 2, "one": 2})
        sig = self.index["A/image"]["signature"]
        ids = list(range(192))
        with r.Reader(info["path"], info["sha256"], source_run="source") as reader:
            for row in self.rows:
                arm, data = reader.lookup(row["id"], sig, row["selected"])
                self.assertEqual(arm, row["readout_arm"])
                self.assertEqual(data, {k: row[k] for k in ("score","yes","no","position_hash")})
                self.assertEqual(data["yes"].hex(), row["yes"].hex())
            self.assertIsNone(reader.lookup("A/image", sig, [*ids[:-1], 575]))
            for new in (dict(sig, ids_hash="f"*64), dict(sig, visual_hash="f"*64),
                        dict(sig, n=72), dict(sig, extra=True)):
                with self.assertRaises(ValueError):
                    reader.lookup("A/image", new, [*ids[:-1], 575])
            with self.assertRaises(ValueError):
                reader.lookup("unknown", sig, ids)
            for bad in (ids[::-1], [*ids[:-1], 190], [*ids[:-1], 576], ids[:72], [False, *ids[1:]]):
                with self.assertRaises(ValueError):
                    reader.lookup("A/image", sig, bad)
            with self.assertRaises(sqlite3.OperationalError):
                reader.db.execute("DELETE FROM readouts")
        for path, h, parent in ((self.db, info["sha256"], "source"), (self.path, "bad", "source"),
                               (self.path, info["sha256"], "other")):
            with self.assertRaises(ValueError):
                r.Reader(path, h, source_run=parent)

    def test_row_errors(self):
        role = "A"
        sample_row = read(self.base/role)
        sid = sample_row["id"]
        verified = r.prompt(self.base, sid, self.index[sid], sample_row["sha256"], "bank")
        for edit in (dict(score=0.), dict(yes=0., no=0., score=0.), dict(position_hash="f"*64),
                     dict(visual_hash="f"*64), dict(id="calibration/image"), dict(role="calibration"),
                     dict(order=[2]*192), dict(readout_arm="two")):
            rows = copy.deepcopy(self.rows[:3])
            rows[2].update(edit)
            with self.assertRaises(ValueError):
                r.readouts(rows, sample_row, verified)
        bad_sig = copy.deepcopy(self.index[sid])
        bad_sig["signature"]["mask_hash"] = "0"*64
        with self.assertRaises(ValueError):
            r.prompt(self.base, sid, bad_sig, sample_row["sha256"], "bank")
        with self.assertRaises(ValueError):
            r.prompt(self.base, sid, self.index[sid], sample_row["sha256"], "other bank")

    def test_parent_errors(self):
        self.status["status"] = "failed"
        with self.assertRaises(ValueError):
            r.main(self.file)
        self.status["status"] = "verified"
        self.frozen["config"]["name"] = "other"
        with self.assertRaises(ValueError):
            r.main(self.file)
        self.frozen["config"]["name"] = "R01"
        self.rows.pop()
        self.save_predictions()
        with self.assertRaises(ValueError):
            r.main(self.file)
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()

