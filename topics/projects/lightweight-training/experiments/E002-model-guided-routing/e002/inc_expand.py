"""Plan additional E002 train discovery pairs, then materialize only a separately frozen ID list.

capacity reads metadata only. Pin the proposed methods/config in an independent file before lock.
lock takes this file and its SHA-256, recording the exact pair IDs and support views per batch.
materialize takes the SHA-256 of expansion.json, revalidates the plan and extracts only new queries.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
from pathlib import Path
import shutil
import sys
import time

import PIL

from . import catalog, deep_data, materialize, prepare, questions, split
from .cohort import Sample, read_lines
from .config import PILOT, digest, load_pilot
from .runlog import now, write_json

# results/deep/acceptance/data-freeze-audit.json, as independently recorded at deep closeout.
PARENT = "178b9b970484a7ab4590f8ecea96302b70fbd397f8d339aacff3e853c8aec236"
SIDES = ("normal", "visible")


def hashed(value):
    return sha256(prepare.line(value).encode()).hexdigest()


def load_parent(parent, config, book):
    """No Sample here. Sample.verify would touch originals even in the metadata-only phases."""
    data = parent / "data"
    index = data / "MANIFEST.sha256"
    if digest(index) != PARENT:
        raise ValueError("parent manifest differs from the accepted 180-pair freeze")
    for line in index.read_text().splitlines():
        expected, name = line.split("  ")
        if digest(data / name) != expected:
            raise ValueError(f"parent metadata changed: {name}")
    old = json.loads((data / "manifest.json").read_bytes())
    inputs = dict(pilot_sha256=digest(PILOT), lock_sha256=book["hashes"]["lock.json"],
                  catalog_sha256=book["hashes"]["catalog.jsonl"], splits_sha256=book["hashes"]["splits.json"],
                  dataset_revision=config["revisions"]["real_iad"], catalog_role="train", s0_train_views=book["s0_train"])
    if old["inputs"] != inputs or old["resize"]["pillow"] != PIL.__version__ or config["data"]["catalog_role"] != "train":
        raise ValueError("catalog, frozen config or Pillow differs from parent")
    if (old["products"]["discovery"] + old["products"]["reserved"]
            != split.product_order(book["training_categories"], config["seed"])):
        raise ValueError("product partition changed")
    pairs = read_lines(data / "pairs.jsonl")
    prior = defaultdict(list)
    for pair in pairs:
        prior[pair["product"]].append(pair)
    if len(pairs) != 180 or any(len(prior[c]) != 10 for c in old["products"]["discovery"]):
        raise ValueError("incomplete parent pairs")
    return old, prior


def previous_attempts(root, spec):
    """Verify and follow the failed-QC chain pinned by an accepted prior run.

    Newly sampled runs must exclude groups that only reached a historical
    materialization attempt, even when their own views were not quarantined.
    """
    accepted = {s["group_id"] for s in split.query_views(spec["plan"])}
    records, excluded, seen = [], {}, set()
    link = spec["retry"]
    while link:
        qc_path = Path(link["qc"]).resolve(strict=True)
        if not qc_path.is_relative_to(root.parent) or qc_path in seen:
            raise ValueError("invalid or repeated historical QC path")
        seen.add(qc_path)
        require_hash(qc_path, link["qc_sha256"])
        qc = json.loads(qc_path.read_bytes())
        path = qc_path.parents[2] / "expansion.json"
        require_hash(path, link["prior_lock_sha256"])
        attempt = json.loads(path.read_bytes())
        if (qc["lock_sha256"] != link["prior_lock_sha256"] or not qc["quarantine"]
                or qc["thresholds"] != materialize.QC or attempt["parent_sha256"] != PARENT
                or attempt["batches"] != spec["batches"]
                or attempt["candidate_sha256"] != spec["candidate_sha256"]):
            raise ValueError("earlier attempt inconsistent with accepted experiment")
        records.append(dict(path=str(path), lock_sha256=qc["lock_sha256"], qc_sha256=link["qc_sha256"]))
        for item in split.query_views(attempt["plan"]):
            if item["group_id"] not in accepted:
                excluded[item["view_id"]] = ["previous discovery QC attempt, exclude whole group"]
        link = attempt["retry"]
    return records, excluded


def extend_prior(prior, old, history, parent):
    """Take earlier expansion directories only after verifying metadata. No query extraction here."""
    seen={z[s]["group_id"] for g in prior.values() for z in g for s in SIDES}
    used=set()
    specs=[]
    for folder, expected in history:
        root=Path(folder).resolve(strict=True)
        if root==parent or root in used:
            raise ValueError("duplicate expansion")
        used.add(root)
        data=root/"data"
        require_hash(data/"MANIFEST.sha256",expected)
        for line in (data/"MANIFEST.sha256").read_text().splitlines():
            sha, name=line.split("  ")
            require_hash(data/name,sha)
        manifest=json.loads((data/"manifest.json").read_bytes())
        spec=json.loads((root/"expansion.json").read_bytes())
        if (manifest["inputs"]!=old["inputs"] or manifest["products"]!=old["products"]
                or manifest["parent"]["manifest_sha256"]!=PARENT or spec["parent"]!=str(parent)
                or spec["parent_sha256"]!=PARENT or digest(root/"expansion.json")!=manifest["expansion_lock_sha256"]
                or json.loads((data/"qc.json").read_bytes())["quarantine"]):
            raise ValueError("other or quarantined expansion")
        pairs=read_lines(data/"pairs.jsonl")
        if not pairs or hashed(pairs)!=spec["pairs_sha256"] or len(pairs)!=manifest["counts"]["pairs"]:
            raise ValueError("incomplete previous expansion")
        for pair in pairs:
            if pair["product"] not in old["products"]["discovery"]:
                raise ValueError("product outside discovery pool")
            for s in SIDES:
                group=pair[s]["group_id"]
                if group in seen:
                    raise ValueError("reused historical group")
                seen.add(group)
            prior[pair["product"]].append(pair)
        earlier, exclusions = previous_attempts(root,spec)
        entry = dict(folder=str(root),manifest=expected,pairs=len(pairs))
        if earlier:
            old["excluded_views"].update(exclusions)
            entry.update(previous_attempts=earlier, extra_excluded_views=sorted(exclusions))
        specs.append(entry)
    return specs


def historical_views(history):
    result={}
    for entry in history:
        data=Path(entry["folder"])/"data"
        require_hash(data/"MANIFEST.sha256",entry["manifest"])
        for item in read_lines(data/"items.jsonl"):
            if item["view_id"] in result:
                raise ValueError("overlap between historical queries")
            result[item["view_id"]]=data
    return result


def available(views, frozen, excluded, config):
    """Exclude whole groups before reducing eligible views to one per group/camera/area bin."""
    forbidden = set(excluded) | set(frozen["rejected_groups"])
    for groups in frozen["reserved"].values():
        forbidden.update(groups)
    forbidden.update(ref["group_id"] for ref in frozen["support"].values())
    pool = [row for row in views if row["group_id"] not in forbidden]
    if any(row["role"] != "train" for row in pool):
        raise ValueError("non-training view in discovery pool")
    found = {side: split.candidates(pool, side, config["data"]["tiny_fraction_lt"], config["seed"], set())
             for side in SIDES}
    if any((r["object_defect_code"] == "OK") != (side == "normal") for side in SIDES for r in found[side]):
        raise ValueError("group label mismatch")
    return found


def capacity(found):
    # Complete normal camera sets make every visible group compatible with every normal group.
    # Otherwise use the original group matching, including for the remaining-capacity checks.
    normal = defaultdict(set)
    for row in found["normal"]:
        normal[row["group_id"]].add(row["camera"])
    count = min(len(normal), len({row["group_id"] for row in found["visible"]}))
    if all(cameras == split.CAMERAS for cameras in normal.values()):
        return count, True
    edges = [(v["group_id"], g) for v in found["visible"] for g, cameras in normal.items() if v["camera"] in cameras]
    return split.capacity(edges, count), False


def choose(found, refs, batches, seed):
    """Same capacities and lexical priorities as split.select. Restart balancing at each batch."""
    total, complete = capacity(found)
    normals = defaultdict(list)
    for row in found["normal"]:
        normals[row["camera"]].append(row)
    buckets = defaultdict(list)
    for visible in found["visible"]:
        cam = visible["camera"]
        options = [(visible, normal) for normal in normals[cam]]
        buckets[visible["area_bin"], cam].extend(zip(split.pair_ids(seed, options), options))
    for entries in buckets.values():
        heapq.heapify(entries)
    used, selected = set(), []
    target = min(sum(batches), total)
    for batch, size in enumerate(batches, 1):
        areas, cameras = Counter(), Counter()
        for _ in range(min(size, target - len(selected))):
            def priority(index):
                area, camera = index
                return areas[area], cameras[camera], buckets[index][0][0]

            skipped = []
            while True:
                key = min((k for k in buckets if buckets[k]), key=priority)
                pair_id, (v, n) = heapq.heappop(buckets[key])
                groups = {v["group_id"], n["group_id"]}
                if groups & used:
                    continue
                if not complete:
                    rest = {s: [r for r in found[s] if r["group_id"] not in used | groups] for s in SIDES}
                    if capacity(rest)[0] < target - len(selected) - 1:
                        skipped.append((key, (pair_id, (v, n))))
                        continue
                break
            for index, item in skipped:
                heapq.heappush(buckets[index], item)
            used.update(groups)
            area, camera = key
            areas[area] += 1
            cameras[camera] += 1
            selected.append(dict(pair_id=pair_id.hex(), product=v["category"], camera=camera, order=len(selected),
                                 visible=split.summary(v), normal=split.summary(n), support=refs[camera],
                                 batch=f"expand_{batch}", small_batch=False))
    return selected


def batch_summary(pairs, exposed, conflicts):
    sides = [p[s] for p in pairs for s in SIDES]
    ids = [p["pair_id"] for p in pairs]
    return dict(pairs=len(pairs), pair_ids=ids, pair_ids_sha256=hashed(ids), rows_sha256=hashed(pairs),
                cameras=prepare.tally(pairs, lambda p: p["camera"]),
                area_bins=prepare.tally(pairs, lambda p: p["visible"]["area_bin"]),
                s0_exposed_views=sum(s["s0_exposed"] for s in sides),
                s0_exposed_groups=sum(s["group_id"] in exposed for s in sides),
                type_conflict_groups=sum(p["visible"]["group_id"] in conflicts for p in pairs))


def plan_pairs(old, prior, book, config, batches, estimate=False):
    if not batches or any(type(b) != int or b <= 0 for b in batches):
        raise ValueError("batch sizes must be positive pair counts per product")
    rows = book["rows"]
    lookup = catalog.index(rows)
    excluded = {lookup[key]["group_id"] for key in old["excluded_views"]}
    historical = {p[s]["group_id"] for pairs in prior.values() for p in pairs for s in SIDES}
    exposed = {row["group_id"] for row in rows if row["s0_exposed"]}
    products = old["products"]
    by_category = defaultdict(list)
    for row in rows:
        if row["category"] in products["discovery"]:
            by_category[row["category"]].append(row)
    plan = dict(products=products, per_product={}, small_batch=[])
    capacities = {}
    for name in products["discovery"]:
        frozen = old["per_product"][name]
        found = available(by_category[name], frozen, historical | excluded, config)
        total, complete = capacity(found)
        stats = dict(capacity=total, complete_normal_cameras=complete,
                     eligible_groups={k: len({r["group_id"] for r in v}) for k, v in found.items()},
                     candidates={k: len(v) for k, v in found.items()}, shortfall=max(0, sum(batches) - total))
        capacities[name] = stats
        if estimate:
            continue
        refs = defaultdict(dict)
        for row in by_category[name]:
            for label, info in frozen["support"].items():
                if (row["group_id"] == info["group_id"] and row["object_id"] == info["object_id"]
                        and row["visibility"] == "normal" and row["object_defect_code"] == "OK"):
                    refs[row["camera"]][label] = row["view_id"]
        if set(refs) != split.CAMERAS or any(set(r) != set(split.LABELS) for r in refs.values()):
            raise ValueError(f"incomplete frozen support for {name}")
        if any(p["support"] != refs[p["camera"]] for p in prior[name]):
            raise ValueError(f"unexpected support change for {name}")
        choices = choose(found, refs, batches, config["seed"])
        entry = {k: v for k, v in frozen.items() if k not in ("pairs", "deep_requested_area")}
        plan["per_product"][name] = dict(entry, **stats, pairs=choices)
    if estimate:
        return capacities
    isolation = deep_data.verify_seals(plan, book, config)
    pairs = split.pairs_of(plan)
    conflicts = questions.code_conflicts(rows)
    cohorts, checks = {}, {}
    for i, requested in enumerate(batches, 1):
        label = f"expand_{i}"
        part = [p for p in pairs if p["batch"] == label]
        cohorts[label] = batch_summary(part, exposed, conflicts)
        counts = Counter(p["product"] for p in part)
        cohorts[label]["deficits"] = {c: requested - counts[c] for c in products["discovery"] if counts[c] < requested}
        checks[label] = {p[s]["group_id"] for p in part for s in SIDES}
    seals = split.roles(plan)
    seals.pop("query")
    seals.update(previous_queries=historical, cross_product_reserve={
        r["group_id"] for r in rows if r["category"] in products["reserved"]}, **checks)
    isolation["between_batches"] = split.check_isolation(rows, seals)
    return plan, dict(capacities=capacities, isolation=isolation, cohorts=cohorts, pairs_sha256=hashed(pairs),
                      support_reuse="Frozen parent R1 and R2, one per request on the same camera",
                      exposure="S0 train view and group flags only. AD-Copilot training exposure unknown.")


def source_hashes():
    names = ("inc_expand", "deep_data", "prepare", "split", "catalog", "config", "questions", "cohort", "materialize")
    return {name: digest(Path(__file__).with_name(name + ".py")) for name in names} | {
        "realiad/" + name: digest(materialize.LEGACY / "realiad" / (name + ".py"))
        for name in ("freeze", "materialize")}


def require_hash(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError(f"missing or mismatched SHA-256 for {path}")


def verify_destination(run, parent):
    if run == parent or parent in run.parents or run in parent.parents or not run.is_dir():
        raise ValueError("supply a separate existing run directory")
    if (run / "data").exists() or (run / ".expand-staging").exists():
        raise FileExistsError("data or prior staging directory already present")


def retry_exclusions(args):
    """Import only failed near-duplicate checks. Never silently change a batch after locking it."""
    path = getattr(args, "retry_qc", None)
    expected = getattr(args, "retry_qc_sha256", None)
    if not path and not expected:
        return {}
    if not path or not expected:
        raise ValueError("supply both retry QC path and SHA-256")
    path = path.resolve()
    require_hash(path, expected)
    qc = json.loads(path.read_bytes())
    failed_lock = path.parents[2] / "expansion.json"
    require_hash(failed_lock, qc["lock_sha256"])
    failed = json.loads(failed_lock.read_bytes())
    allowed = {s["view_id"] for s in split.query_views(failed["plan"])}
    if (failed["parent_sha256"] != PARENT or failed["candidate_sha256"] != args.candidate_sha256
            or failed["batches"] != args.batches or not qc["quarantine"] or not qc["quarantine"].keys() <= allowed
            or qc["thresholds"] != materialize.QC):
        raise ValueError("retry must keep parent, candidates, batch sizes and exclude only failed new queries")
    return dict(qc=str(path), qc_sha256=expected, prior_lock_sha256=qc["lock_sha256"],
                excluded_views=failed["retry"].get("excluded_views", {}) | qc["quarantine"])


def with_exclusions(old, retry):
    return dict(old, excluded_views=old["excluded_views"] | retry.get("excluded_views", {}))


def lock(args, old, prior, book, config):
    require_hash(args.candidate_file, args.candidate_sha256)
    if not args.candidate_file.stat().st_size:
        raise ValueError("empty candidate specification")
    retry = retry_exclusions(args)
    plan, meta = plan_pairs(with_exclusions(old, retry), prior, book, config, args.batches)
    dest = args.run / "expansion.json"
    snapshot = args.run / "expansion-candidates.lock"
    with snapshot.open("xb") as out:
        out.write(args.candidate_file.read_bytes())
    require_hash(snapshot, args.candidate_sha256)
    record = dict(schema="lt-e002/expansion-v1", created=now(), retry=retry, history=getattr(args,"history",[]), parent=str(args.parent), parent_sha256=PARENT,
                  candidate_file=str(args.candidate_file.resolve()), candidate_sha256=args.candidate_sha256,
                  inputs=old["inputs"], source_sha256=source_hashes(), batches=args.batches,
                  command=[sys.executable, "-B", "-m", "e002.inc_expand", *sys.argv[1:]], plan=plan, **meta)
    with dest.open("x") as out:
        out.write(prepare.line(record))
    return dict(lock_sha256=digest(dest), candidate_sha256=args.candidate_sha256,
                cohorts={k: {n: v for n, v in c.items() if n != "pair_ids"} for k, c in meta["cohorts"].items()})


def build_category(job):
    """Bound memory by inspecting a single product and its historical query set at once."""
    from types import SimpleNamespace

    name, entry, old_pairs, lookup, output, parent, config, *extra = job
    roots, = extra or [{}]
    new = entry["pairs"]
    if not new:
        return [], [], [], [], [], [], {}
    local = dict(products=dict(discovery=[name]), per_product={name: entry}, small_batch=[])
    joint = dict(local, per_product={name: dict(entry, pairs=old_pairs + new)})
    fresh = {s["view_id"] for s in split.query_views(local)} | set(split.support_views(local))
    wanted = {s["view_id"] for s in split.query_views(joint)} | set(split.support_views(joint))
    checked = {}
    for view_id in sorted(wanted):
        base = output if view_id in fresh else roots.get(view_id, parent / "data")
        record, rgb, foreground = materialize.inspect(lookup[view_id], base, config["model"]["edge"])
        checked[view_id] = record | dict(rgb=rgb, foreground=foreground)
    report = prepare.screen(joint, lookup, checked)
    if report["quarantine"]:
        return [], [], [], [], [], report["comparisons"], report["quarantine"]
    # No historical query rows in this sample. The exact support files have been copied from the parent.
    empty = SimpleNamespace(pairs=[], support_rows={})
    records = deep_data.assemble(local, empty, lookup, checked, questions.code_conflicts(lookup.values()), report, config)
    return (*records, report["comparisons"], {})


def read_lock(args, old, prior, book, config):
    dest = args.run / "expansion.json"
    require_hash(dest, args.lock_sha256)
    record = json.loads(dest.read_bytes())
    require_hash(args.run / "expansion-candidates.lock", record["candidate_sha256"])
    if record.get("history",[]) != getattr(args,"history",[]):
        raise ValueError("previous expansion list changed")
    if (record["parent"] != str(args.parent) or record["parent_sha256"] != PARENT
            or record["source_sha256"] != source_hashes() or record["inputs"] != old["inputs"]):
        raise ValueError("parent, source or catalog changed after lock")
    plan, meta = plan_pairs(with_exclusions(old, record["retry"]), prior, book, config, record["batches"])
    if record["plan"] != plan or any(record[k] != v for k, v in meta.items()):
        raise ValueError("recomputed pair plan or batch fingerprints disagree with the lock")
    return record


def freeze(args, old, prior, book, config):
    from concurrent.futures import ProcessPoolExecutor

    started = time.perf_counter()
    record = read_lock(args, old, prior, book, config)
    plan = record["plan"]
    staging = args.run / ".expand-staging"
    staging.mkdir()
    output = staging / "data"
    output.mkdir()
    # Support views are the 180 previously audited originals. Never extract queries outside the lock.
    support_rows = {s["view_id"]: s for s in read_lines(args.parent / "data/supports.jsonl")}
    for view_id in sorted(split.support_views(plan)):
        image = support_rows[view_id]["image"]
        destination = output / image
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.parent / "data" / image, destination)
    wanted = {s["view_id"] for s in split.query_views(plan)}
    if not wanted:
        raise ValueError("no new pairs")
    materialize.extract(wanted, output / "originals", book["hashes"]["lock.json"], "train")
    by_category = defaultdict(dict)
    for row in book["rows"]:
        if row["category"] in plan["per_product"]:
            by_category[row["category"]][row["view_id"]] = row
    roots = historical_views(record.get("history",[]))
    jobs = [(c, plan["per_product"][c], prior[c], by_category[c], output, args.parent, config, roots)
            for c in plan["products"]["discovery"]]
    pairs, items, asks, gaps, supports, comparisons = [], [], [], [], [], []
    quarantine = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for name, results in zip(plan["products"]["discovery"], workers.map(build_category, jobs)):
            for collection, part in zip((pairs, items, asks, gaps, supports, comparisons), results[:-1]):
                collection.extend(part)
            quarantine.update(results[-1])
            print(f"screened {name}, {len(results[-2])} comparisons", file=sys.stderr, flush=True)
    write_json(output / "qc.json", dict(thresholds=materialize.QC, lock_sha256=args.lock_sha256,
                                        quarantine=quarantine, comparisons=comparisons))
    if quarantine:
        raise ValueError(f"near duplicates: see {output}/qc.json. Isolate affected groups and re-lock before replacement")
    if pairs != split.pairs_of(plan) or len(items) != len(wanted) or len(asks) + len(gaps) != 3 * len(items):
        raise ValueError("pair, item or question count changed during extraction")
    for s in supports:
        if any(s[k] != support_rows[s["view_id"]][k] for k in s if k != "pairs"):
            raise ValueError("support metadata changed")
    counts = dict(pairs=len(pairs), items=len(items), supports=len(supports), questions=len(asks), gaps=len(gaps),
                  products_with_pairs=len({p["product"] for p in pairs}),
                  s0_exposed_items=sum(s["s0_exposed"] for s in items))
    cohorts = record["cohorts"]
    manifest = dict(with_exclusions(old, record["retry"]), run_id=(args.run.parent.name if args.run.name=="dataset" else args.run.name), phase="incremental-discovery",
                    earlier_expansions=record.get("history",[]),
                    parent=dict(run_id=old["run_id"], manifest_sha256=PARENT),
                    expansion_lock_sha256=args.lock_sha256, candidate_sha256=record["candidate_sha256"],
                    limits=dict(old["limits"], per_product_pair_cap=sum(record["batches"]), nested_pair_cap=0),
                    cohorts={k: v["pair_ids"] for k, v in cohorts.items()},
                    cohort_area_bins={k: v["area_bins"] for k, v in cohorts.items()}, small_batch_pairs=[],
                    per_product={c: dict(entry, pairs=[p["pair_id"] for p in entry["pairs"]])
                                 for c, entry in plan["per_product"].items()},
                    per_product_pair_deficits={c: s["shortfall"] for c, s in record["capacities"].items()
                                               if s["shortfall"]},
                    isolation=record["isolation"], queries=record["isolation"]["selected_queries"], counts=counts,
                    coverage=prepare.coverage(pairs, items, asks, gaps, questions.KINDS))
    write_json(output / "manifest.json", manifest)
    for key, values in (("pairs", pairs), ("items", items), ("supports", supports), ("questions", asks), ("gaps", gaps)):
        prepare.write_lines(output / f"{key}.jsonl", values)
    write_json(output / "expansion_provenance.json",
               dict(lock_sha256=args.lock_sha256, source_sha256=source_hashes(), parent=str(args.parent),
                    command=[sys.executable, "-B", "-m", "e002.inc_expand", *sys.argv[1:]], frozen_utc=now(),
                    seconds=time.perf_counter() - started))
    files = (*prepare.FILES, "expansion_provenance.json")
    (output / "MANIFEST.sha256").write_text("".join(f"{digest(output / key)}  {key}\n" for key in sorted(files)))
    verified = Sample(staging)
    if hashed(verified.pairs) != record["pairs_sha256"]:
        raise ValueError("written pairs differ from locked rows")
    output.rename(args.run / "data")
    staging.rmdir()
    return dict(counts=counts, manifest_sha256=verified.manifest_sha256, seconds=time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("capacity", "lock", "materialize"):
        sub = commands.add_parser(mode)
        sub.add_argument("--parent", required=True, type=Path)
        sub.add_argument("--previous", action="append", nargs=2, metavar=("DATASET_ROOT","MANIFEST_SHA256"),
                         default=[],help="frozen prior expansion, excluded before selecting new groups")
        if mode != "capacity":
            sub.add_argument("--run", required=True, type=Path)
        if mode != "materialize":
            sub.add_argument("--batches", type=int, nargs="+", default=[10, 10], help="pairs per product in each batch")
        if mode == "lock":
            sub.add_argument("--candidate-file", type=Path, required=True)
            sub.add_argument("--candidate-sha256", required=True)
            sub.add_argument("--retry-qc", type=Path, help="failed attempt .expand-staging/data/qc.json")
            sub.add_argument("--retry-qc-sha256")
        if mode == "materialize":
            sub.add_argument("--lock-sha256", required=True)
            sub.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.parent = args.parent.resolve()
    if args.command != "capacity":
        args.run = args.run.resolve()
        verify_destination(args.run, args.parent)
    config = load_pilot()
    book = catalog.load(pilot=config)
    old, prior = load_parent(args.parent, config, book)
    args.history=extend_prior(prior,old,args.previous,args.parent)
    if args.command!="capacity":
        for spec in args.history:
            earlier=Path(spec["folder"])
            if args.run==earlier or earlier in args.run.parents or args.run in earlier.parents:
                raise ValueError("output overlaps an earlier expansion")
    if args.command == "capacity":
        result = plan_pairs(old, prior, book, config, args.batches, estimate=True)
    elif args.command == "lock":
        result = lock(args, old, prior, book, config)
    else:
        result = freeze(args, old, prior, book, config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
