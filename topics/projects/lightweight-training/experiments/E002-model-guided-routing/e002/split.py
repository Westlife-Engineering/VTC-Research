"""Frozen E002 pilot split: discovery products, normal supports, reserves and same-camera pairs."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import re

from .config import hkey, hhex

CAMERAS = frozenset(f"C{i}" for i in range(1, 6))
PLAIN = re.compile(r"[A-Za-z0-9_./-]+")
NATIVE_PIXELS = 1024 * 1024
LABELS = ("R1", "R2")


def area_bin(row, tiny_lt):
    """Tiny means the native foreground is below the configured fraction of the whole image."""
    pixels = row["mask_pixels"]
    if row["visibility"] != "visible" or type(pixels) is not int or not 0 < pixels <= NATIVE_PIXELS:
        raise ValueError(f"invalid visible mask area: {row['view_id']}")
    return "tiny" if pixels / NATIVE_PIXELS < tiny_lt else "larger"


def product_order(categories, seed):
    return sorted(categories, key=lambda name: hkey(seed, "e002-product", name))


def classify(groups):
    """Per group: all-OK, all-NG or mixed; camera/timestamp problems; its lexicographically first object."""
    info = {}
    for group, views in groups.items():
        objects = defaultdict(list)
        for view in views:
            objects[view["object_id"]].append(view)
        problems = []
        for name, members in objects.items():
            if len(members) != 5 or {view["camera"] for view in members} != CAMERAS:
                problems.append(f"cameras:{name}")
            if len({view["capture_timestamp"] for view in members}) != 1:
                problems.append(f"timestamp:{name}")
        states = {view["object_defect_code"] == "OK" for view in views}
        kind = "mixed" if len(states) > 1 else "normal" if states.pop() else "abnormal"
        info[group] = dict(kind=kind, problems=problems, object_id=min(objects), objects=objects)
    return info


def supportable(entry):
    """A support group is all-OK, structurally sound, and its first object has five verified-normal views."""
    return (entry["kind"] == "normal" and not entry["problems"]
            and all(view["visibility"] == "normal" for view in entry["objects"][entry["object_id"]]))


def candidates(views, state, tiny_lt, seed, excluded):
    """One row per (group, camera, area bin): the first by the view hash among eligible rows."""
    best = {}
    for view in views:
        if view["view_id"] in excluded or view["visibility"] != state:
            continue
        kind = area_bin(view, tiny_lt) if state == "visible" else "normal"
        key = (view["group_id"], view["camera"], kind)
        rank = hkey(seed, "e002-view", view["view_id"])
        if key not in best or rank < best[key][0]:
            best[key] = (rank, dict(view, area_bin=kind))
    return [view for _, view in sorted(best.values(), key=lambda item: (item[1]["group_id"], item[1]["camera"], item[1]["view_id"]))]


def capacity(edges, limit):
    """Largest number of (visible group, normal group) edges that use each group at most once (legacy _capacity)."""
    if not limit:
        return 0
    adjacent = defaultdict(set)
    for visible, normal in edges:
        adjacent[visible].add(normal)
    assigned = {}

    def augment(positive, reached):
        for negative in sorted(adjacent[positive] - reached):
            if negative in reached:
                continue
            reached.add(negative)
            if negative not in assigned or augment(assigned[negative], reached):
                assigned[negative] = positive
                return True
        return False

    for positive in sorted(adjacent):
        if augment(positive, set()) and len(assigned) == limit:
            break
    return len(assigned)


def pair_ids(seed, pairs):
    """e002-pair digests for (visible view ID, normal view ID), equal to hkey(seed, 'e002-pair', [v, n])."""
    names = {view_id for pair in pairs for view_id in (pair[0]["view_id"], pair[1]["view_id"])}
    if all(PLAIN.fullmatch(name) for name in names):
        prefix = f"{seed}/e002-pair/".encode()
        return [hashlib.sha256(prefix + f'["{visible["view_id"]}","{normal["view_id"]}"]'.encode()).digest()
                for visible, normal in pairs]
    return [hkey(seed, "e002-pair", [visible["view_id"], normal["view_id"]]) for visible, normal in pairs]


def select(pairs, goal, seed):
    """Greedy in (selected area-bin count, selected camera count, pair_id) order, keeping the rest feasible."""
    edges = [(visible["group_id"], normal["group_id"]) for visible, normal in pairs]
    bins = [visible["area_bin"] for visible, _ in pairs]
    cams = [visible["camera"] for visible, _ in pairs]
    ids = pair_ids(seed, pairs)
    bins_used, cams_used = Counter(), Counter()
    remaining = list(range(len(pairs)))
    selected = []
    for _ in range(goal):
        order = sorted(remaining, key=lambda index: (bins_used[bins[index]], cams_used[cams[index]], ids[index]))
        for index in order:
            groups = set(edges[index])
            tail = [other for other in remaining if not groups.intersection(edges[other])]
            still_needed = goal - len(selected) - 1
            if capacity([edges[other] for other in tail], still_needed) == still_needed:
                selected.append(pairs[index])
                bins_used[bins[index]] += 1
                cams_used[cams[index]] += 1
                remaining = tail
                break
    return selected


def summary(row):
    return {key: row[key] for key in ("view_id", "object_id", "group_id", "camera", "visibility")} | dict(
        mask_pixels=row.get("mask_pixels"), area_bin=row.get("area_bin"), s0_exposed=row.get("s0_exposed", False))


def plan_category(views, data, seed, excluded=frozenset()):
    """Freeze one discovery product. Excluded view IDs are hard-filtered before any role is assigned."""
    excluded = frozenset(excluded)
    groups = defaultdict(list)
    for view in views:
        groups[view["group_id"]].append(view)
    info = classify(groups)
    usable = {group: entry for group, entry in info.items()
              if entry["kind"] != "mixed" and not entry["problems"]}
    rejected = {group: ["mixed"] * (entry["kind"] == "mixed") + entry["problems"] for group, entry in info.items()
                if group not in usable}
    ranked = sorted((group for group, entry in usable.items() if supportable(entry)),
                    key=lambda group: hkey(seed, "e002-support", group))
    support = dict.fromkeys(LABELS)
    for label, group in zip(LABELS, ranked[:len(LABELS)]):
        support[label] = dict(group_id=group, object_id=usable[group]["object_id"])
    taken = {item["group_id"] for item in support.values() if item}
    pools, reserved = {}, {}
    for kind, state in (("normal", "normal"), ("abnormal", "visible")):
        rest = sorted(group for group, entry in usable.items() if entry["kind"] == kind and group not in taken)
        order = sorted(rest, key=lambda group: hkey(seed, "e002-reserve", group))
        reserved[kind] = order[:len(rest) // data["same_product_reserve_divisor"]]
        pools[kind] = [group for group in rest if group not in reserved[kind]]
    found = {kind: candidates([view for group in pools[kind] for view in groups[group]], state,
                              data["tiny_fraction_lt"], seed, excluded)
             for kind, state in (("normal", "normal"), ("abnormal", "visible"))}
    options = [(visible, normal) for visible in found["abnormal"] for normal in found["normal"]
               if visible["camera"] == normal["camera"]]
    full = min(capacity([(visible["group_id"], normal["group_id"]) for visible, normal in options],
                        data["per_product_pair_cap"]), data["per_product_pair_cap"])
    pairs = select(options, full, seed)
    records = []
    for index, (visible, normal) in enumerate(pairs):
        behind = {}
        for label, item in support.items():
            behind[label] = None if item is None else next(
                (view["view_id"] for view in groups[item["group_id"]] if view["object_id"] == item["object_id"]
                 and view["camera"] == visible["camera"] and view["visibility"] == "normal"), None)
            if item is not None and behind[label] is None:
                raise ValueError(f"support {label} has no normal view at {visible['camera']}")
        records.append(dict(pair_id=hhex(seed, "e002-pair", [visible["view_id"], normal["view_id"]]),
                            product=visible["category"], camera=visible["camera"], order=index,
                            visible=summary(visible), normal=summary(normal), support=behind))
    return dict(
        category=views[0]["category"] if views else None, groups=len(groups),
        rejected_groups=rejected,
        normal_groups=sum(entry["kind"] == "normal" for entry in usable.values()),
        abnormal_groups=sum(entry["kind"] == "abnormal" for entry in usable.values()),
        support=support, reserved=reserved, reserved_count={kind: len(v) for kind, v in reserved.items()},
        pool_count={kind: len(v) for kind, v in pools.items()},
        candidates={kind: len(v) for kind, v in found.items()}, capacity=full,
        missing=None if support["R1"] else "no-normal-support", pairs=records)


def _plan(job):
    return plan_category(*job)


def build(rows, pilot, excluded=frozenset(), workers=1):
    """Plan every discovery product from role=train rows under one deterministic order."""
    seed, data = pilot["seed"], pilot["data"]
    order = product_order(sorted({row["category"] for row in rows}), seed)
    found = len(data["discovery_products"])
    if (order[:found] != data["discovery_products"] or order[found:] != data["reserved_products"]):
        raise ValueError("product order differs from pilot.json")
    by_product = defaultdict(list)
    for row in rows:
        by_product[row["category"]].append(row)
    jobs = [(by_product[category], data, seed, frozenset(excluded)) for category in data["discovery_products"]]
    if workers > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            plans = dict(zip(data["discovery_products"], pool.map(_plan, jobs)))
    else:
        plans = {category: plan_category(*job) for category, job in zip(data["discovery_products"], jobs)}
    small = []
    for category in data["discovery_products"]:
        if plans[category]["pairs"] and len(small) < data["nested_pair_cap"]:
            small.append(plans[category]["pairs"][0]["pair_id"])
    return dict(products=dict(discovery=list(data["discovery_products"]), reserved=list(data["reserved_products"])),
                per_product=plans, small_batch=small)


def pairs_of(plan):
    return [pair for category in plan["products"]["discovery"] for pair in plan["per_product"][category]["pairs"]]


def query_views(plan):
    return [side for pair in pairs_of(plan) for side in (pair["normal"], pair["visible"])]


def support_views(plan):
    """Every support view actually used, keyed by view ID."""
    used = {}
    for pair in pairs_of(plan):
        for label, view_id in pair["support"].items():
            if view_id is not None:
                used.setdefault(view_id, dict(view_id=view_id, label=label, product=pair["product"],
                                              camera=pair["camera"], pairs=[]))["pairs"].append(pair["pair_id"])
    return used


def roles(plan):
    per = plan["per_product"]
    return {
        "support": {item["group_id"] for info in per.values() for item in info["support"].values() if item},
        "reserve": {group for info in per.values() for kind in ("normal", "abnormal") for group in info["reserved"][kind]},
        "query": {side["group_id"] for pair in pairs_of(plan) for side in (pair["normal"], pair["visible"])},
    }


def check_isolation(rows, assignments):
    """Roles share neither a group nor a source-byte or decoded-RGB fingerprint; queries are mutually distinct."""
    views = defaultdict(list)
    for row in rows:
        views[row["group_id"]].append(row)
    prints = {}
    for role, groups in assignments.items():
        found = set()
        for group in groups:
            for row in views[group]:
                found.add(("source", row["source_sha256"]))
                if row.get("rgb_sha256"):
                    found.add(("rgb", row["rgb_sha256"]))
        prints[role] = found
    names = sorted(assignments)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if assignments[first] & assignments[second]:
                raise ValueError(f"{first} and {second} share a group")
            if prints[first] & prints[second]:
                raise ValueError(f"{first} and {second} share an image fingerprint")
    return {role: dict(groups=len(groups), fingerprints=len(prints[role])) for role, groups in assignments.items()}


def check_queries(plan, rows, seed):
    """At most one query per group, distinct fingerprints, and every pair on one camera across two groups."""
    catalog = {row["view_id"]: row for row in rows}
    seen, prints = Counter(), {}
    for pair in pairs_of(plan):
        visible, normal = pair["visible"], pair["normal"]
        if (visible["camera"] != pair["camera"] or normal["camera"] != pair["camera"]
                or visible["group_id"] == normal["group_id"] or visible["visibility"] != "visible"
                or normal["visibility"] != "normal"):
            raise ValueError(f"pair violates the same-camera, different-group rule: {pair['pair_id']}")
        if pair["pair_id"] != hhex(seed, "e002-pair", [visible["view_id"], normal["view_id"]]):
            raise ValueError(f"pair id is not the e002-pair hash: {pair['pair_id']}")
    for side in query_views(plan):
        seen[side["group_id"]] += 1
        row = catalog[side["view_id"]]
        for kind in ("source_sha256", "rgb_sha256"):
            key = (kind, row[kind])
            if key in prints:
                raise ValueError(f"two queries share a {kind}: {side['view_id']}, {prints[key]}")
            prints[key] = side["view_id"]
    if any(count > 1 for count in seen.values()):
        raise ValueError("a group yields more than one query")
    return dict(queries=sum(seen.values()), groups=len(seen))
