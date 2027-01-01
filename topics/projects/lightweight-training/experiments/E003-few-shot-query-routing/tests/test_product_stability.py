import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import product_stability as stability


HERE = Path(__file__).resolve().parents[1]
EDGES = (("k16.a", "k16.b"), ("k16.c", "k16.d"))


def json_write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csv_read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def seal(directory):
    path = directory / "source.json"
    source = json.loads(path.read_text())
    source["outputs"] = {name: sha256((directory / name).read_bytes()).hexdigest()
                         for name in ("pairs.csv", "strata.csv")}
    json_write(path, source)


def make_publication(directory, split):
    directory.mkdir()
    pairs, strata = [], []
    for i, (base, other) in enumerate(EDGES):
        deltas = (2, -1, 1) if split == "dev1" else (1, -1, 0)
        deltas = [*deltas, *([0] * 21)] if i == 0 else [0] * 24
        normal = [-1, 1, *([0] * 22)] if i == 0 else [0] * 24
        invisible = [0, -1, *([0] * 22)] if i == 0 else [0] * 24
        invisible_n = [3, 1] if split == "dev1" else [1, 3]
        for j, (delta, n, v) in enumerate(zip(deltas, normal, invisible)):
            strata.append(dict(base=base, other=other, group="by_product", value=f"product{j:02d}",
                               n=4, rescued=max(delta, 0), lost=max(-delta, 0), retained=1,
                               base_count=1 + max(-delta, 0), net=delta, normal=2, delta_normal=n,
                               invisible=invisible_n[j] if j < 2 else 2, delta_invisible=v))
        rescued = sum(max(delta, 0) for delta in deltas)
        lost = sum(max(-delta, 0) for delta in deltas)
        pairs.append(dict(base=base, other=other, n=96, before=24 + lost, retained=24,
                          rescued=rescued, lost=lost, net=sum(deltas), normal_fpr=sum(normal),
                          invisible_fpr=sum(invisible)))
    strata.append(dict(strata[0], group="by_camera", value="C1"))
    csv_write(directory / "pairs.csv", list(reversed(pairs)))
    csv_write(directory / "strata.csv", list(reversed(strata)))
    json_write(directory / "source.json", dict(split=split, n=192, pairs=2, support_seed=42,
                                               option_permutation=False, batch=3,
                                               thresholds="fitted_dev1" if split == "dev1" else "locked_dev1"))
    seal(directory)


class ProductStability(TestCase):
    def fixture(self, root):
        selection = root / "selection.json"
        json_write(selection, dict(deployment_pairs=[dict(base=a, other=b, family="fixture") for a, b in EDGES]))
        dev1, dev2 = root / "dev1", root / "dev2"
        make_publication(dev1, "dev1")
        make_publication(dev2, "dev2")
        return selection, dev1, dev2, root / "products"

    def test_cli_joins_by_keys_and_adjusts_within_split(self):
        with TemporaryDirectory() as scratch:
            selection, dev1, dev2, out = self.fixture(Path(scratch))
            command = [sys.executable, "-B", str(HERE / "product_stability.py"),
                       str(selection), str(dev1), str(dev2), str(out)]
            result = subprocess.run(command, text=True, capture_output=True, check=True)
            self.assertIn("4 split-by-pair rows verified", result.stdout)
            rows = csv_read(out / "products.csv")
            self.assertEqual([(r["split"], r["base"], r["other"]) for r in rows],
                             [(split, *edge) for split in ("dev1", "dev2") for edge in EDGES])
            self.assertEqual(rows[0], dict(
                split="dev1", family="fixture", base="k16.a", other="k16.b", net="2", normal_fpr="0",
                invisible_fpr="-1", j_positive_products="2", j_negative_products="1", j_zero_products="21",
                loo_net_min="0", loo_net_max="3", loo_normal_fpr_max="1", loo_invisible_fpr_max="0",
                loo_pass_count="23", loo_total="24", sign_flip_p="0.375", sign_flip_holm_p="0.75"))
            self.assertEqual([float(r["sign_flip_p"]) for r in rows], [0.375, 1, 0.75, 1])
            self.assertEqual([float(r["sign_flip_holm_p"]) for r in rows], [0.75, 1, 1, 1])
            manifest = json.loads((out / "source.json").read_text())
            files = [manifest["inputs"]["selection"], manifest["implementation"],
                     *manifest["inputs"]["dev1"].values(), *manifest["inputs"]["dev2"].values()]
            for entry in files:
                self.assertFalse(Path(entry["path"]).is_absolute())
                self.assertEqual(sha256((out / entry["path"]).read_bytes()).hexdigest(), entry["sha256"])
            self.assertEqual(sha256((out / "products.csv").read_bytes()).hexdigest(),
                             manifest["outputs"]["products.csv"])
            existing = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(existing.returncode, 0)
            self.assertEqual(csv_read(out / "products.csv"), rows)

    def test_rejects_wrong_split_condition_or_undigested_change(self):
        changes = {"split": "dev1", "support_seed": 2027, "option_permutation": True, "batch": 1,
                   "model_seed": 43, "thresholds": "fitted_dev1"}
        for name, value in changes.items():
            with self.subTest(name=name), TemporaryDirectory() as scratch:
                selection, dev1, dev2, out = self.fixture(Path(scratch))
                path = dev2 / "source.json"
                source = json.loads(path.read_text())
                json_write(path, dict(source, **{name: value}))
                with self.assertRaisesRegex(ValueError, "wrong split or main condition"):
                    stability.report(selection, dev1, dev2, out)
                self.assertFalse(out.exists())
        with TemporaryDirectory() as scratch:
            selection, dev1, dev2, out = self.fixture(Path(scratch))
            with (dev1 / "strata.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                stability.report(selection, dev1, dev2, out)
            self.assertFalse(out.exists())

    def test_rejects_duplicate_missing_or_inconsistent_product_rows(self):
        def edit(rows, change):
            first = next(r for r in rows if r["base"] == "k16.a" and r["value"] == "product00")
            second = next(r for r in rows if r["base"] == "k16.a" and r["value"] == "product01")
            if change == "duplicate":
                rows.append(first.copy())
            elif change == "missing":
                rows.remove(first)
            elif change == "roster":
                first["value"] = "different"
            elif change == "denominators":
                first["invisible"], second["invisible"] = second["invisible"], first["invisible"]
            elif change == "transitions":
                first["base_count"] = "4"
            elif change == "false positives":
                first["delta_normal"] = "-3"

        failures = {"duplicate": "duplicate product", "missing": "expected 24 products",
                    "roster": "roster or denominators", "denominators": "roster or denominators",
                    "transitions": "visible-joint transitions", "false positives": "invalid metric denominators"}
        for change, error in failures.items():
            with self.subTest(change=change), TemporaryDirectory() as scratch:
                selection, dev1, dev2, out = self.fixture(Path(scratch))
                path = dev1 / "strata.csv"
                rows = csv_read(path)
                edit(rows, change)
                csv_write(path, rows)
                seal(dev1)
                with self.assertRaisesRegex(ValueError, error):
                    stability.report(selection, dev1, dev2, out)
                self.assertFalse(out.exists())

    def test_rejects_pair_duplicates_and_totals_that_disagree_with_strata(self):
        failures = {"duplicate": "duplicate directed pair", "normal_fpr": "disagree with normal_fpr",
                    "invisible_fpr": "disagree with invisible_fpr", "rescued": "disagree with rescued"}
        for change, error in failures.items():
            with self.subTest(change=change), TemporaryDirectory() as scratch:
                selection, dev1, dev2, out = self.fixture(Path(scratch))
                path = dev1 / "pairs.csv"
                rows = csv_read(path)
                if change == "duplicate":
                    rows.append(rows[0].copy())
                elif change == "rescued":
                    rows[0].update(rescued="1", net="1")
                else:
                    rows[0][change] = "1"
                csv_write(path, rows)
                seal(dev1)
                with self.assertRaisesRegex(ValueError, error):
                    stability.report(selection, dev1, dev2, out)
                self.assertFalse(out.exists())

    def test_exact_tail_matches_enumeration_and_holm_is_monotone(self):
        for deltas in ([0] * 24, [2, -1, 1, 0], [-3, 0, -2, 1], [2, 2]):
            with self.subTest(deltas=deltas):
                nonzero = [delta for delta in deltas if delta]
                signs = list(product((-1, 1), repeat=len(nonzero)))
                expected = Fraction(sum(sum(x * s for x, s in zip(nonzero, sign)) >= sum(deltas)
                                        for sign in signs), len(signs))
                self.assertEqual(stability.sign_flip_p(deltas), expected)
        self.assertEqual(stability.holm_adjust([Fraction(1, 8), Fraction(1, 2), Fraction(1, 8)]),
                         [Fraction(3, 8), Fraction(1, 2), Fraction(3, 8)])

    def test_existing_dev1_publication(self):
        directory = HERE / "results/dev1-training/primary"
        source = json.loads((directory / "source.json").read_text())
        pairs = {tuple(key): "existing" for key in source["focus"]}
        totals, strata, panel, _ = stability.read_publication(directory, "dev1", pairs, HERE)
        self.assertEqual(len(panel), 24)
        self.assertEqual(panel["pcb"], (4, 2, 3))
        key = ("k16.wide_ab", "k16.t3_wide_p0")
        row = stability.summarize("dev1", pairs[key], key, totals[key], strata[key])
        self.assertEqual((row["net"], row["normal_fpr"], row["invisible_fpr"]), (6, -9, -9))
        self.assertEqual((row["j_positive_products"], row["j_negative_products"], row["j_zero_products"]),
                         (6, 0, 18))
        self.assertEqual((row["loo_net_min"], row["loo_net_max"], row["loo_pass_count"]), (5, 6, 24))
        self.assertEqual(row["sign_flip_p"], Fraction(1, 64))
