"""Build E003 from the E005 cohort. No model, scores or predictions enter the split."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, __version__ as pillow

HERE = Path(__file__).resolve().parent
E005 = HERE.parents[2] / "industrial-visual-routing/experiments/E005-divprune-anomaly-routing"
SOURCE = Path.home() / "VTC-Research-routing/.tmp/ivr/inputs"
OUT = Path.home() / "vtc-runs/fourier-anomaly-detection/E003-recursive-routing/manifests"
CONFIG = HERE / "configs/split"
DATASETS = ("VisA", "MVTec")
PROTOCOL = "0f493707b5a3f87a5d1e289211cb30b63e28293b088cd38912f8c69bd7ca6a4e"
ROLES = "1fb6cfda707ccb2242ecc4d68ba0e9c9913f75d60961f9dc6f1aad41c9ef4c8f"
AUDIT = "2d42e9be16e4fd407ea946f014e0172574bc0b557151fa88a56628e6f0be45c4"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data, pretty=False):
    opts = {"indent": 2} if pretty else {"separators": (",", ":")}
    return json.dumps(data, sort_keys=True, allow_nan=False, **opts).encode() + b"\n"


def historical():
    for name, expected in [("protocol.py", PROTOCOL), ("results/roles.csv", ROLES),
                           ("audit_inputs.py", AUDIT)]:
        check(sha((E005 / name).read_bytes()) == expected, "E005 drift: " + name)
    spec = importlib.util.spec_from_file_location("protocol", E005 / "protocol.py")
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    check(sha(protocol.LOCK.read_bytes()) == protocol.LOCK_SHA, "historical asset lock")
    lock = json.loads(protocol.LOCK.read_bytes())["data"]
    sources = {}
    for ds in DATASETS:
        raw = (SOURCE / (ds + ".json")).read_bytes()
        meta = lock[ds]
        check(sha(raw) == meta["sha256"], "wrong manifest: " + ds)
        rows = json.loads(raw)
        check(all(r["source"] == ds and r["revision"] == meta["revision"]
                  and r["prompt"] == protocol.PROMPT for r in rows), "input identity")
        check(Counter(r["split"] for r in rows) == meta["splits"], "split counts")
        sources[ds] = rows
    return protocol, sources


def verify_source(threads):
    """Before A/B assignment, check the existing E005 input pool, excluding quarantine."""
    protocol, sources = historical()
    sys.modules["protocol"] = protocol
    spec = importlib.util.spec_from_file_location("audit_inputs", E005 / "audit_inputs.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    def validate(r):
        raw = Path(r["image_path"]).read_bytes()
        check(sha(raw) == r["sha256"], "file drift: " + r["id"])
        with Image.open(io.BytesIO(raw)) as im:
            with im.convert("RGB") as rgb:
                check(list(rgb.size) == r["size"] and sha(rgb.tobytes()) == r["pixel_sha"],
                      "RGB drift: " + r["id"])
        result = audit.check_mask(r)
        check(not result or not result[0], "mask-grid disagreement: " + r["id"])
        return len(raw)

    result = dict(python=sys.version, pillow=pillow, numpy=np.__version__, threads=threads,
                  protocol_sha256=PROTOCOL, mask_audit_sha256=AUDIT, lock_sha256=protocol.LOCK_SHA)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for ds, rows in sources.items():
            usable = [r for r in rows if r["split"] != "quarantined"]
            total = 0
            for i, nbytes in enumerate(pool.map(validate, usable), 1):
                total += nbytes
                if i % 1000 == 0:
                    print(ds, i, file=sys.stderr, flush=True)
            result[ds] = dict(rows=len(usable), image_bytes=total, masks=sum(r["gold"] for r in usable),
                              manifest_sha256=sha((SOURCE / (ds + ".json")).read_bytes()))
    return result


def rank(*parts):
    return sha(encode([42, "E003", *parts]))


def grouped(rows, key):
    table = defaultdict(list)
    for r in rows:
        table[key(r)].append(r)
    return dict(table)


def groups(rows):
    return grouped(rows, lambda r: r["group_id"])


def label(r):
    return "normal" if not r["label"] else "tiny" if r["tiny"] else "other"


def enrich(rows):
    for r in rows:
        area = r.get("area", 0)
        w, h = r["size"]
        tiny = 0 < 400 * area < w * h
        check((area > 0) == bool(r["gold"]) == bool(r["mask_path"])
              and tiny == bool(r.get("micro")), "label, mask or tiny inconsistency")
        check(Path(r["image_path"]).is_absolute() and
              (not area or Path(r["mask_path"]).is_absolute()), "relative path")
        r.update(dataset=r["source"], product=r["category"], image=r["image_path"],
                 mask=r["mask_path"], label=r["gold"], tiny=tiny)
    for members in groups(rows).values():
        kinds = {label(r) for r in members}
        for r in members:
            r["group_label"] = "+".join(t for t in ("normal", "tiny", "other") if t in kinds)


def split(rows, pct):
    """Seeded, nearest-number-of-groups allocation to B within each stratum."""
    strata = grouped(groups(rows).items(),
                     lambda pair: (pair[1][0]["product"], pair[1][0]["group_label"]))
    chosen = set()
    for key, members in strata.items():
        n = len(members)
        b, rem = divmod(n * pct, 100)
        if rem > 50 or (rem == 50 and int(rank("tie", *key), 16) % 2):
            b += 1
        if n == 1:
            b = int(int(rank("single", members[0][0]), 16) % 100 < pct)
        else:
            b = min(n - 1, max(1, b))
        ordered = sorted(g for g, _ in members)
        chosen.update(sorted(ordered, key=lambda g: rank("split", g))[:b])
    return {k: [r for r in rows if (r["group_id"] in chosen) == (k == "B")] for k in ("A", "B")}


def endpoints(rows):
    result = {}
    for name, applies, tol in [("tiny", lambda r: r["tiny"], 2),
                               ("normal", lambda r: not r["label"], 1),
                               ("anomaly", lambda r: r["label"], 2)]:
        counts = Counter(r["group_id"] for r in rows if applies(r))
        n, largest = sum(counts.values()), max(counts.values(), default=0)
        result[name] = dict(n=n, groups=len(counts), largest=largest, tolerance_pp=tol,
                            max_share_pp=100 * largest / n if n else None,
                            single_pp=100 / n if n else None, descriptive_only=n * tol < 100)
    return result


def resolve(rows):
    previews = {}
    for pct in (30, 50):
        pools = split(rows, pct)
        report = {k: endpoints(v) for k, v in pools.items()}
        previews[str(pct)] = report
        if not any(v["descriptive_only"] for v in report["B"].values()):
            break
    return pools, dict(test=endpoints(rows), previews=previews, chosen_B_percent=pct,
                       actual_B_images_percent=100 * len(pools["B"]) / len(rows),
                       actual_B_groups_percent=100 * len(groups(pools["B"])) / len(groups(rows)))


def isolate(pools):
    ids = set()
    owners = {k: {} for k in ("group_id", "sha256", "pixel_sha")}
    for role, rows in pools.items():
        for r in rows:
            check(r["id"] not in ids, "duplicate id")
            ids.add(r["id"])
            check(r["role"] == role, "role mismatch")
            check(r["split"] == {"A": "test", "B": "test", "calibration": "cal"}.get(role, "dev"),
                  "historical split drift")
            check(role in ("A", "B") or not r["label"], "positive train image")
            for key, lookup in owners.items():
                owner = role, r["dataset"], r["product"], r["group_id"]
                check(lookup.setdefault(r[key], owner) == owner, "leakage: " + key)
    return {"ids": len(ids), **{k: len(v) for k, v in owners.items()}}


def latency(rows, cap=100):
    """Round-robin across product and binary-label strata, never split a group."""
    strata = grouped(groups(rows).values(), lambda m: tuple(sorted({r["label"] for r in m})))
    out = []
    for i, (_, batches) in enumerate(sorted(strata.items())):
        quota = cap // len(strata) + int(i < cap % len(strata))
        by_product = grouped(batches, lambda m: m[0]["product"])
        queue = []
        for product, items in by_product.items():
            ordered = sorted(items, key=lambda m: rank("latency", m[0]["group_id"]))
            queue.extend((depth, rank("stratum", i, product), m) for depth, m in enumerate(ordered))
        for _, _, batch in sorted(queue):
            if len(batch) <= quota:
                out.extend(batch)
                quota -= len(batch)
    return out


def quick_checks(rows):
    """Regression covers each available product × group-label in A. Smoke uses one complete product."""
    buckets = grouped(groups(rows).values(), lambda m: (m[0]["product"], m[0]["group_label"]))
    regression = []
    for _, batches in sorted(buckets.items()):
        regression.extend(min(batches, key=lambda g: rank("regression", g[0]["group_id"])))
    by_product = grouped(regression, lambda r: r["product"])
    smoke = next(rr for rr in by_product.values()
                 if len(rr) == 3 and {label(r) for r in rr} == {"normal", "tiny", "other"})
    return smoke, regression


def normal_development(rows):
    by_product = grouped(rows, lambda r: r["product"])
    check(len(groups(rows)) == len(rows) and all(not r["label"] for r in rows),
          "scale/warm selection requires singleton normal groups")
    scale, remaining = [], []
    for product, items in sorted(by_product.items()):
        ordered = sorted(items, key=lambda r: rank("scale", r["group_id"]))
        scale.extend(ordered[:2])
        remaining.append(ordered[2])
    warm = sorted(remaining, key=lambda r: rank("warm", r["group_id"]))[:5]
    return scale, warm


def check_subset(parent, rows):
    ids = [r["id"] for r in rows]
    chosen = {r["group_id"] for r in rows}
    check(len(set(ids)) == len(ids) and
          set(ids) == {r["id"] for r in parent if r["group_id"] in chosen},
          "split, repeated or foreign group")


def build():
    protocol, sources = historical()
    with (E005 / "results/roles.csv").open() as f:
        roles = {(r["dataset"], r["role"]): r for r in csv.DictReader(f)}
    pools = defaultdict(list)
    summary = dict(seed=42, source=str(SOURCE), source_lock=protocol.LOCK_SHA,
                   protocol=PROTOCOL, roles_csv=ROLES, datasets={})
    for ds, rows in sources.items():
        banks, query = protocol.partition(rows)
        bank = [r for batch in banks.values() for r in batch]
        cal, test, dev = ([r for r in query if r["split"] == part] for part in ("cal", "test", "dev"))
        for name, rr in [("bank", bank), ("cal", cal), ("test", test)]:
            keys = [[r[k] for k in ("id", "group_id", "sha256", "annotation_sha256")] for r in rr]
            check(sha(encode(keys).rstrip()) == roles[ds, name]["identity_sha256"], "E005 order drift")
        enrich(bank + query)
        parts, report = resolve(test)
        scale, warm = normal_development(dev)
        report.update(revision=rows[0]["revision"], input_sha256=sha((SOURCE / (ds + ".json")).read_bytes()),
                      quarantined=sum(r["split"] == "quarantined" for r in rows),
                      unused_dev=len(dev)-len(scale)-len(warm),
                      scale_missing=sorted(set(banks) - {r["product"] for r in scale}))
        summary["datasets"][ds] = report
        for role, rr in dict(support=bank, calibration=cal, scale=scale, latency_warm=warm, **parts).items():
            for r in rr:
                r["role"] = role
            pools[role].extend(rr)
        for k in ("A", "B"):
            timing = latency(parts[k])
            check(len(timing) <= 100 and
                  {(r["product"], r["label"]) for r in timing} ==
                  {(r["product"], r["label"]) for r in parts[k]}, "timing strata")
            pools["latency_" + k].extend(timing)
        smoke, regression = quick_checks(parts["A"])
        pools["smoke"].extend(smoke)
        pools["regression"].extend(regression)
    parents = {"latency_A": "A", "latency_B": "B", "smoke": "A", "regression": "A"}
    summary["unique"] = isolate({k: rr for k, rr in pools.items() if k not in parents})
    for child, parent in parents.items():
        check_subset(pools[parent], pools[child])
    summary["parents"] = parents
    for key in ("scale", "latency_warm", "latency_A", "latency_B"):
        pools[key].sort(key=lambda r: rank("order", r["group_id"]))
    return pools, summary


def products(pools):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["dataset", "product", "pool", "images", "groups", "normal", "tiny",
                     "other", "anomaly", "mixed_groups"])
    categories = sorted({(r["dataset"], r["product"]) for r in pools["support"]})
    for pool, rows in pools.items():
        table = grouped(rows, lambda r: (r["dataset"], r["product"]))
        for key in categories:
            rr = table.get(key, [])
            counts = Counter(label(r) for r in rr)
            mixed = len({r["group_id"] for r in rr if "+" in r["group_label"]})
            writer.writerow([*key, pool, len(rr), len(groups(rr)), counts["normal"], counts["tiny"],
                             counts["other"], counts["other"] + counts["tiny"], mixed])
    return out.getvalue().encode()


def publish(path, raw):
    """A retry can complete identical files only. The lock is published last."""
    if not path.exists():
        import tempfile
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.chmod(tmp.name, 0o400 if path.parent == OUT else 0o600)
            os.link(tmp.name, path)
    check(path.read_bytes() == raw, f"artifact drift: {path}")


def freeze(pools, summary):
    receipt = (OUT / "source_check.json").read_bytes()
    check_record = json.loads(receipt)
    for ds, meta in summary["datasets"].items():
        audit = check_record[ds]
        n = sum(sum(r["dataset"] == ds for r in pools[k]) for k in pools if k not in summary["parents"])
        check(audit["manifest_sha256"] == meta["input_sha256"]
              and audit["rows"] == n + meta["unused_dev"]
              and audit["masks"] == meta["test"]["anomaly"]["n"], "source check missing or stale")
    check(check_record["lock_sha256"] == summary["source_lock"] and
          check_record["mask_audit_sha256"] == AUDIT and check_record["protocol_sha256"] == PROTOCOL,
          "stale verification code")
    CONFIG.mkdir(parents=True, exist_ok=True)
    stats = products(pools)
    summary.update(files={}, manifest_dir=str(OUT), source_check=check_record,
                   source_check_sha256=sha(receipt), products_sha256=sha(stats),
                   split_pool_sha256=sha(Path(__file__).read_bytes()))
    encoded = {}
    for k, rr in pools.items():
        name = k + ".jsonl"
        encoded[name] = raw = b"".join(encode(r) for r in rr)
        summary["files"][name] = dict(sha256=sha(raw), rows=len(rr), groups=len(groups(rr)),
                                      bytes=len(raw), dataset_rows=Counter(r["dataset"] for r in rr))
    lock = CONFIG / "lock.json"
    stamp = encode(summary, True)
    if lock.exists():
        check(lock.read_bytes() == stamp, "existing split lock differs")
    for name, raw in encoded.items():
        publish(OUT / name, raw)
    publish(CONFIG / "products.csv", stats)
    publish(lock, stamp)
    print("lock sha256", sha(stamp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preview", "source-check", "freeze"])
    args = parser.parse_args()
    if args.action == "source-check":
        sys.stdout.buffer.write(encode(verify_source(4), True))
        return
    pools, summary = build()
    if args.action == "preview":
        print(encode(summary, True).decode(), {k: len(v) for k, v in pools.items()})
    else:
        freeze(pools, summary)


if __name__ == "__main__":
    main()
