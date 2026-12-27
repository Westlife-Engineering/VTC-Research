"""R106. Freeze residual official-train normal groups under the E003 split lock."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path

import split_pool as p
from split_pool import check, encode, sha


SPLIT_SHA = "f5b8a9cf714217b91d8785e3502b909f80a236503e2044a1b4fc9e137fe6147c"
ROLE = "normal_dev"
EXCLUDE = ("support", "scale", "latency_warm")
TOTAL = {"VisA": 1313, "MVTec": 228}
MISSING = {"VisA": [], "MVTec": ["toothbrush"]}


def _verified(path, digest):
    check(path.is_file() and not path.is_symlink(), "expected regular file: " + str(path))
    raw = path.read_bytes()
    check(sha(raw) == digest, "hash drift: " + str(path))
    return raw


def _inputs():
    """Keep source verification separate from the historical test cohort code."""
    old = json.loads(_verified(p.CONFIG / "lock.json", SPLIT_SHA))
    check(old["manifest_dir"] == str(p.OUT) and old["source"] == str(p.SOURCE),
          "different frozen paths")
    if "R" in os.environ:
        check(Path(os.environ["R"]) / "manifests" == p.OUT, "unexpected run directory")
    _verified(Path(p.__file__), old["split_pool_sha256"])
    receipt = json.loads(_verified(p.OUT / "source_check.json", old["source_check_sha256"]))
    check(receipt == old["source_check"] and receipt["lock_sha256"] == old["source_lock"]
          and receipt["protocol_sha256"] == old["protocol"] == p.PROTOCOL
          and receipt["mask_audit_sha256"] == p.AUDIT and old["roles_csv"] == p.ROLES,
          "historical verification receipt")
    src = p.E005 / "protocol.py"
    _verified(src, p.PROTOCOL)
    _verified(p.E005 / "results/roles.csv", p.ROLES)
    _verified(p.E005 / "audit_inputs.py", p.AUDIT)
    spec = importlib.util.spec_from_file_location("protocol", src)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    check(protocol.LOCK_SHA == old["source_lock"], "historical lock drift")
    assets = json.loads(_verified(protocol.LOCK, protocol.LOCK_SHA))["data"]
    sources = {}
    for ds in p.DATASETS:
        meta, prior = assets[ds], old["datasets"][ds]
        digest = prior["input_sha256"]
        check(meta["sha256"] == receipt[ds]["manifest_sha256"] == digest and
              meta["revision"] == prior["revision"] and prior["unused_dev"] == TOTAL[ds],
              "dataset identity: " + ds)
        rows = json.loads(_verified(p.SOURCE / (ds + ".json"), digest))
        splits = Counter(r["split"] for r in rows)
        check(splits == meta["splits"] and splits["quarantined"] == prior["quarantined"]
              and len(rows) - splits["quarantined"] == receipt[ds]["rows"],
              "source counts: " + ds)
        sources[ds] = rows
    return old, protocol, sources


def _train(sources):
    # No labels, product information, paths or masks are needed from official test.
    dev, outside = {}, []
    for ds, source in sources.items():
        dev[ds] = []
        for row in source:
            split = row["split"]
            check(split in ("dev", "cal", "test", "quarantined") and
                  row["official"] == ("test" if split == "test" else "train"),
                  "official split mismatch")
            if split != "dev":
                outside.append(row)
                continue
            check(row["source"] == ds and row["gold"] == 0 and row["mask_path"] is None,
                  "non-normal development pool")
            dev[ds].append(dict(row))
    all_dev = [r for rows in dev.values() for r in rows]
    for key in ("id", "group_id", "sha256", "pixel_sha"):
        values = {r[key] for r in all_dev}
        check(len(values) == len(all_dev) and all(isinstance(v, str) and v for v in values),
              "non-singleton or duplicate in dev: " + key)
        check(values.isdisjoint(r[key] for r in outside), "conflict outside dev: " + key)
    return dev


def _derive(protocol, sources):
    """Recreate only the original training roles, respecting E005 query order."""
    pools = {key: [] for key in (*EXCLUDE, ROLE)}
    report = {}
    for ds, train in _train(sources).items():
        banks, free = protocol.partition(train)
        bank = [r for batch in banks.values() for r in batch]
        check(Counter(r["id"] for r in bank + free) == Counter(r["id"] for r in train),
              "incomplete training partition")
        p.enrich(bank + free)
        scale, warm = p.normal_development(free)
        occupied = set(p.groups(bank + scale + warm))
        reserve = [r for r in free if r["group_id"] not in occupied]
        subsets = dict(support=bank, scale=scale, latency_warm=warm, normal_dev=reserve)
        check(Counter(r["id"] for rows in subsets.values() for r in rows) ==
              Counter(r["id"] for r in train), "roles do not partition dev")
        products = {cat: dict(dev=0, **{role: 0 for role in pools}) for cat in sorted(banks)}
        for name, rows in subsets.items():
            for r in rows:
                check(r["product"] in products and r["group_label"] == "normal"
                      and not r["tiny"] and r["mask"] is None, "normal row identity")
                r["role"] = name
                products[r["product"]][name] += 1
                products[r["product"]]["dev"] += 1
            pools[name].extend(rows)
        report[ds] = dict(dev=len(train), products=products, normal_dev=len(reserve),
                          missing=[k for k, v in products.items() if not v[ROLE]])
    for name in ("scale", "latency_warm"):
        pools[name].sort(key=lambda r: p.rank("order", r["group_id"]))
    p.isolate(pools)
    return pools, report


def _artifact(rows):
    raw = b"".join(encode(r) for r in rows)
    info = dict(sha256=sha(raw), rows=len(rows), groups=len(p.groups(rows)), bytes=len(raw),
                dataset_rows=Counter(r["dataset"] for r in rows))
    return raw, info


def _check_exclusions(pools, old):
    # Compare all fields, order and role with the three verified JSONLs.
    evidence = {}
    for role in EXCLUDE:
        name = role + ".jsonl"
        raw, info = _artifact(pools[role])
        check(info == old["files"][name], "exclusion reconstruction drift: " + role)
        check(_verified(p.OUT / name, info["sha256"]) == raw, "exclusion mismatch: " + role)
        evidence[name] = info
    return evidence


def build():
    old, protocol, sources = _inputs()
    pools, report = _derive(protocol, sources)
    excluded = _check_exclusions(pools, old)
    raw, info = _artifact(pools[ROLE])
    check(info["dataset_rows"] == TOTAL and info["rows"] == info["groups"] == 1541,
          "normal_dev totals")
    for ds in p.DATASETS:
        meta = old["datasets"][ds]
        report[ds].update(revision=meta["revision"], input_sha256=meta["input_sha256"])
        check(report[ds]["missing"] == meta["scale_missing"] == MISSING[ds]
              and len(report[ds]["products"]) == (12 if ds == "VisA" else 15),
              "normal_dev product coverage: " + ds)
    summary = dict(role=ROLE, split_lock_sha256=SPLIT_SHA, manifest_dir=str(p.OUT),
                   split_pool_sha256=old["split_pool_sha256"], source_lock=old["source_lock"],
                   source_check_sha256=old["source_check_sha256"], protocol=p.PROTOCOL,
                   roles_csv=p.ROLES, reserve_normal_sha256=sha(Path(__file__).read_bytes()),
                   excluded=excluded, datasets=report, files={ROLE + ".jsonl": info})
    return raw, encode(summary, True)


def freeze():
    raw, stamp = build()
    pair = ((p.OUT / (ROLE + ".jsonl"), raw), (p.CONFIG / (ROLE + ".json"), stamp))
    for path, data in pair:
        check(not path.is_symlink() and (not path.exists() or
              (path.is_file() and path.read_bytes() == data)), "conflicting artifact: " + str(path))
    for path, data in pair:
        p.publish(path, data)
    print("normal_dev rows", 1541, "sha256", sha(raw))
    print("normal_dev lock sha256", sha(stamp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze"])
    parser.parse_args()
    freeze()
