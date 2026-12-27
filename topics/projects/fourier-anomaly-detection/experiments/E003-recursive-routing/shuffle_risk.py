"""R01s: verified, label-free risk permutation for a subsequent GPU run."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np
from safetensors import safe_open

from minimal import shuffled_r


ARMS = ("ff", "fg", "af", "ag", "mean")
MAPS = ("a", "layer8", "layer16", "layer24")
ROLES = {"A", "calibration"}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(obj):
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def rank2(x, distribution):
    """Twice the midrank numerator, counting ties with multiplicity."""
    return sum(2 if y < x else int(y == x) for y in distribution)


def support(normal):
    check(normal.dtype == np.float32 and normal.shape[1:] == (4, 576)
          and 2 <= len(normal) <= 32 and 0 <= normal.min() <= normal.max() <= 2, "invalid LOO maps")
    dist = tuple(sorted(r.tolist())[-2] for r in normal[:, 0])
    fixed = statistics.median(rank2(v, dist) for v in dist) / (2 * len(dist))
    return dist, fixed


def check_one(maps, bank, predictions, k=192):
    check(maps.dtype == np.float32 and maps.shape == (4, 576)
          and 0 <= maps.min() <= maps.max() <= 2, "invalid cached maps")
    for arm, matrix in (("merger-only", maps[:1]), ("P61-160510", maps)):
        check(hashlib.sha256(matrix.tobytes()).hexdigest() == predictions[arm]["maps_sha"],
              "cache/prediction map drift")
    dist, fixed = bank
    a = maps[0].tolist()
    r = rank2(sorted(a)[-2], dist) / (2 * len(dist))
    first = a.index(max(a))
    for arm in ARMS:
        p = predictions[arm]
        effective = fixed if arm in ("ff", "fg") else r
        check(type(p["original_r"]) is float and type(p["r"]) is float and
              p["original_r"] == r and p["r"] == effective, f"{arm} risk drift")
        check(p["steps"] == (k if arm in ("ag", "fg") else 2) and p["branch"] == "single"
              and p["action"] == arm and p["x"] is None and p["k"] == k, "wrong selector")
        check(len(p["order"]) == k and p["order"][0] == first, "first cell drift")
    for left, right in (("af", "ag"), ("ff", "fg")):
        check(predictions[left]["order"][:2] == predictions[right]["order"][:2], "second cell drift")
    if fixed == r:
        for left, right in (("af", "ff"), ("ag", "fg")):
            check(predictions[left]["order"] == predictions[right]["order"], "same-risk order drift")
    return r


def permute(entries, seed=42):
    """Consume (id, dataset, product, role, risk) only, never labels or scores."""
    check(type(seed) is int and seed == 42, "unexpected seed")
    groups = defaultdict(dict)
    seen = set()
    for sid, ds, product, role, r in entries:
        check(role in ROLES and isinstance(sid, str) and sid and sid not in seen, "duplicate/invalid ID or role")
        check(type(r) is float and math.isfinite(r) and 0 <= r <= 1, "invalid risk")
        seen.add(sid)
        groups[ds, product, role][sid] = r
    check(seen, "empty inputs")
    result, strata = {}, []
    for key, items in sorted(groups.items()):
        ids = sorted(items)
        values = [items[sid] for sid in ids]
        stream = digest([seed, *key])
        entropy = int(stream, 16)
        shuffled = shuffled_r(values, seed=entropy).tolist()
        donor_idx = np.random.Generator(np.random.PCG64(entropy)).permutation(len(ids))
        donors = [ids[i] for i in donor_idx]
        check(sorted(donors) == ids and [items[i] for i in donors] == shuffled, "donor identity drift")
        check(Counter(values) == Counter(shuffled), "risk multiset drift")
        changed = sum(x != y for x, y in zip(values, shuffled, strict=True))
        fixed = sum(i == j for i, j in zip(ids, donors, strict=True))
        result.update(zip(ids, shuffled, strict=True))
        strata.append(dict(dataset=key[0], product=key[1], role=key[2], n=len(ids),
                           unique_risks=len(set(values)), changed=changed, changed_fraction=changed / len(ids),
                           fixed_ids=fixed, tied_unmoved=len(ids)-changed-fixed, seed_sha256=stream,
                           id_hash=digest(ids), donor_hash=digest(donors), multiset_hash=digest(sorted(values))))
    check(result.keys() == seen, "shuffle coverage")
    return result, strata


def totals(strata):
    n = sum(s["n"] for s in strata)
    changed = sum(s["changed"] for s in strata)
    return dict(n=n, changed=changed, changed_fraction=changed/n, fixed_ids=sum(s["fixed_ids"] for s in strata))


def read_maps(base, sid, record, bank_sha, model, sha):
    key = hashlib.sha256(sid.encode()).hexdigest()
    path = base / "cache/prompts" / key[:2] / (key + ".safetensors")
    check(sha(path) == record["file"], "cache checksum drift")
    with safe_open(path, framework="np") as src:
        check(src.metadata() == dict(id=sid, bank=bank_sha, model=model), "cache identity drift")
        arrays = [src.get_tensor(k) for k in MAPS]
    check(all(v.dtype == np.float32 and v.shape == (576,) for v in arrays), "cache field contract")
    return np.stack(arrays)


def bank_data(base, parent, required, sha, get):
    path = base / "bank/certified.json"
    check(sha(path) == parent["assets"][str(path)], "R01 certification drift")
    certified = get(path)
    cpu = base / "runs" / certified["run_id"]
    check(get(cpu / "review.json") == certified, "CPU receipt drift")
    root = base / "runs" / get(cpu / "frozen.json")["parent"]
    status = get(root / "state.json")
    check(status["status"] == "verified" and status["receipt"] == sha(root / "review.json"),
          "unverified support run")
    check(sha(root / "products.json") == get(root / "review.json")["details"]["banks"], "bank index drift")
    products = get(root / "products.json")
    check(set(products) == set(certified["products"]) == required, "product coverage")
    banks = {}
    for name, meta in products.items():
        folder = base / "bank" / name
        check(sha(folder / "verified.json") == meta["stamp"], "bank receipt drift")
        normal = folder / "normal.npy"
        check(sha(normal) == certified["products"][name] == meta["normal"], "LOO checksum drift")
        matrix = np.load(normal, allow_pickle=False)
        check(len(matrix) == meta["images"], "support count drift")
        banks[name] = support(matrix), meta["files"]["bank.safetensors"]["sha"]
    return banks


def risk_rows(paths, samples, arms, cache, read):
    """Check the R01 contiguous arm blocks before accepting each subset of fields."""
    seen = set()
    for path in paths:
        with Path(path).open("rb") as src:
            for sid, block in itertools.groupby(map(json.loads, src), key=lambda x: x["id"]):
                check(sid not in seen and sid in samples, "unexpected prediction ID")
                seen.add(sid)
                ds, product, role, image = samples[sid]
                rec = cache[sid]
                check((rec["id"], rec["image"]) == (sid, image), "cache row drift")
                predictions = {}
                for arm, row in zip(arms, block, strict=True):
                    check((row["arm"], row["role"], row["sha256"]) == (arm, role, image),
                          "prediction order or identity")
                    check(all(row[k] == v for k, v in rec["signature"].items()), "prompt signature drift")
                    if arm in ARMS:
                        keys = ("original_r", "r", "steps", "branch", "action", "k", "x", "order")
                        predictions[arm] = {k: row[k] for k in keys}
                    elif arm in ("merger-only", "P61-160510"):
                        predictions[arm] = {"maps_sha": row["maps_sha"]}
                maps, bank = read(sid, rec, ds + "/" + product)
                yield sid, ds, product, role, check_one(maps, bank, predictions)
    check(seen == samples.keys(), "incomplete predictions")


def main(path):
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU only")
    from control import R, get, put, sha
    from study import info, select_paths
    from launch import manifest
    job = get(path)
    cfg = job["config"]
    check(path == R / "runs" / job["run_id"] / "study.json", "unexpected study path")
    check(cfg["pred"] == ["R01"] and cfg["seed"] == 42 and set(cfg["samples"]) == ROLES,
          "wrong study configuration")
    root, f, status, _ = info("R01")
    check(status["status"] == "verified" and job["receipts"]["R01"] == status["receipt"]
          and root.name in job["parents"], "parent receipt drift")
    parent = f["config"]
    check(parent["name"] == "R01" and parent["stage"] == "inference" and parent["write_cache"]
          and parent["k"] == 192 and parent["seed"] == cfg["seed"] and f["samples"] == job["samples"]
          and set(parent["samples"]) == ROLES and parent["model"] == f["model"], "parent config drift")
    check(parent["arms"] and len(set(parent["arms"])) == len(parent["arms"]) and
          set((*ARMS, "P61-160510", "merger-only")) <= set(parent["arms"]), "missing R01 arms")
    check(f["code"]["minimal.py"] == job["code"]["minimal.py"], "selector source drift")
    samples = {}
    for role in sorted(ROLES):
        source = manifest(role)
        check(sha(source) == job["samples"][role], "sample drift")
        with source.open("rb") as fp:
            for row in map(json.loads, fp):
                check(row["role"] == role and row["id"] not in samples, "duplicate or misassigned sample")
                samples[row["id"]] = row["dataset"], row["product"], role, row["sha256"]
    idx = root / "cache_index.json"
    check(sha(idx) == get(root / "review.json")["cache_index"], "cache index drift")
    cache = get(idx)
    check(cache.keys() == samples.keys(), "wrong cache IDs")
    products = {ds + "/" + p for ds, p, _, _ in samples.values()}
    banks = bank_data(R, f, products, sha, get)

    def read(sid, rec, name):
        dist, bank_sha = banks[name]
        return read_maps(R, sid, rec, bank_sha, f["model"], sha), dist

    paths = select_paths(cfg["pred"])
    entries = risk_rows(paths, samples, parent["arms"], cache, read)
    output, strata = permute(entries, cfg["seed"])
    check(output.keys() == samples.keys() and len(strata) == 2*len(products), "incomplete risk groups")
    out = path.parent / "out"
    out.mkdir()
    put(out / "shuffle.json", output, new=True)
    check(get(out / "shuffle.json") == output, "shuffle roundtrip")
    parts = [dict(dataset=ds, role=role,
                  **totals([s for s in strata if (s["dataset"], s["role"]) == (ds, role)]))
             for ds, role in sorted({(s["dataset"], s["role"]) for s in strata})]
    summary = dict(parent_run=root.name, receipt=status["receipt"], cache_index_sha256=sha(idx),
                   certification_sha256=f["assets"][str(R / "bank/certified.json")],
                   seed=cfg["seed"], generator="PCG64", numpy=np.__version__, samples=job["samples"],
                   checked_images=len(samples), checked_rank_records=len(ARMS)*len(samples),
                   checked_maps=len(MAPS)*len(samples), checked_strata=len(strata),
                   sha256=sha(out / "shuffle.json"), totals=totals(strata), by_role=parts, strata=strata)
    put(out / "summary.json", summary, new=True)
    print(summary["totals"], "verified strata", len(strata), "sha256", summary["sha256"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
