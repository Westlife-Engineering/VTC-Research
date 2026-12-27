"""R106 synthetic train-only reconstruction and immutable publication."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import reserve_normal as r


def sample(ds, product, i):
    identity = f"{ds}/{product}/{i}"
    return dict(id=identity, source=ds, official="train", category=product, split="dev",
                group_id=identity, gold=0, mask_path=None, image_path="/test/" + identity,
                size=[200, 120], sha256="file-" + identity, pixel_sha="pixels-" + identity)


def source():
    rows = [sample("D", "full", i) for i in range(8)] + [sample("D", "empty", 0)]
    # No labels or image paths on these objects. The test fails on any attempt
    # to classify them, enrich them, or pass them to the training partition.
    rows += [dict(id=k, group_id=k, pixel_sha="p"+k, sha256="f"+k, split=k,
                  official="test" if k == "test" else "train")
             for k in ("test", "cal", "quarantined")]
    return {"D": rows}


class Fixture:
    @staticmethod
    def partition(rows):
        if any(x["split"] != "dev" for x in rows):
            raise AssertionError("unexpected non-dev access")
        return {"full": rows[:1], "empty": rows[-1:]}, rows[-2:0:-1]


class ReserveNormalChecks(unittest.TestCase):
    def test_exhaustive_and_ordered(self):
        src = source()
        pools, report = r._derive(Fixture, src)
        self.assertEqual(set(pools), set(r.EXCLUDE) | {"normal_dev"})
        self.assertEqual(report["D"]["missing"], ["empty"])
        self.assertEqual(report["D"]["products"]["full"],
                         dict(dev=8, support=1, scale=2, latency_warm=1, normal_dev=4))
        self.assertEqual(report["D"]["products"]["empty"]["dev"], 1)
        self.assertFalse(any("role" in x for x in src["D"]))
        blocked = {x["id"] for key in r.EXCLUDE for x in pools[key]}
        keep = pools["normal_dev"]
        self.assertEqual([x["id"] for x in keep],
                         [x["id"] for x in reversed(src["D"][:9]) if x["id"] not in blocked])
        self.assertTrue(all(x["role"] == "normal_dev" and x["split"] == "dev"
                            and x["image"] == x["image_path"] and x["label"] == 0
                            and x["mask"] is None and not x["tiny"] for x in keep))
        raw, info = r._artifact(keep)
        self.assertEqual(info, dict(rows=4, groups=4, dataset_rows={"D": 4},
                                    bytes=len(raw), sha256=r.sha(raw)))
        self.assertEqual(len(raw.splitlines()), 4)

    def test_collisions_and_non_normal(self):
        for key in ("id", "group_id", "sha256", "pixel_sha"):
            for slot in (1, -3, -2, -1):
                src = source()
                src["D"][slot][key] = src["D"][0][key]
                with self.subTest(key=key, slot=slot), self.assertRaises(ValueError):
                    r._derive(Fixture, src)
            src = source()
            other = sample("E", "another", 0)
            other[key] = src["D"][0][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                r._train(dict(src, E=[other]))
        for update in (dict(official="test"), dict(gold=1), dict(mask_path="/mask"),
                       dict(source="unknown"), dict(split="unknown")):
            src = source()
            src["D"][0].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                r._derive(Fixture, src)

    def test_frozen_exclusion_witnesses(self):
        pools, _ = r._derive(Fixture, source())
        with TemporaryDirectory() as tmp, patch.object(r.p, "OUT", Path(tmp)):
            old = dict(files={})
            for name in r.EXCLUDE:
                k = name + ".jsonl"
                raw, old["files"][k] = r._artifact(pools[name])
                (r.p.OUT / k).write_bytes(raw)
            self.assertEqual(r._check_exclusions(pools, old), old["files"])
            pools["scale"].reverse()
            with self.assertRaises(ValueError):
                r._check_exclusions(pools, old)
            pools["scale"].reverse()
            (r.p.OUT / "latency_warm.jsonl").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                r._check_exclusions(pools, old)

    def test_no_clobber_and_partial_retry(self):
        with TemporaryDirectory() as tmp, patch.object(r.p, "OUT", Path(tmp)), \
                patch.object(r.p, "CONFIG", Path(tmp)), \
                patch.object(r, "build", return_value=(b"rows", b"stamp")), patch("builtins.print"):
            lock = Path(tmp) / "normal_dev.json"
            path = Path(tmp) / "normal_dev.jsonl"
            lock.write_bytes(b"different")
            with self.assertRaises(ValueError):
                r.freeze()
            self.assertFalse(path.exists())
            self.assertEqual(lock.read_bytes(), b"different")
            lock.unlink()
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                r.freeze()
            self.assertFalse(lock.exists())
            self.assertEqual(path.read_bytes(), b"changed")
            path.write_bytes(b"rows")
            r.freeze()
            r.freeze()
            self.assertEqual(path.read_bytes(), b"rows")
            self.assertEqual(lock.read_bytes(), b"stamp")


if __name__ == "__main__":
    unittest.main()
