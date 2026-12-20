"""Build and summarize answer-blind, per-image Real-IAD visual row manifests."""
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import Case, Grid, defect_regions, indices, normal_regions
from .operators import Editor, SEEDS, budget


SCHEMA = "e002-editplan-v1"
DESIGN_SHA256 = "23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256"
SELECTORS = ("uniform", "visionselector", "s0")
DIVISORS = (3, 8)
GRID = Grid((1024, 1024), (672, 672), (24, 24))
FEATURE_SHAPE = (GRID.n, 3584)


def _read_locked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen file changed: {path}")
    return data


@lru_cache(maxsize=2)
def _design(root, expected):
    summary = json.loads(_read_locked(root / "summary.json", expected))
    role = "design" if expected == DESIGN_SHA256 else "sealed-review"
    if role == "sealed-review" and (summary.get("role") != role or not summary.get("prelock_sha256")):
        raise ValueError("Expected an independently locked review cohort")
    images = [json.loads(line) for line in _read_locked(
        root / "design_images.jsonl", summary["files"]["design_images.jsonl"]).splitlines()]
    pairs = [json.loads(line) for line in _read_locked(
        root / "design_pairs.jsonl", summary["files"]["design_pairs.jsonl"]).splitlines()]
    by_view = {row["view_id"]: row for row in images}
    if (summary["schema"] != "realiad-automatic-questions-v1"
            or len(images) != len(by_view) or len(pairs) * 2 != len(images)
            or len(pairs) != summary["design_pairs"]
            or len({p["pair_id"] for p in pairs}) != len(pairs)
            or len({row["group_id"] for row in images}) != len(images)):
        raise ValueError("Require the frozen one-to-one design pairing of distinct physical groups")
    by_pair_member = {}
    for pair in pairs:
        for visibility in ("visible", "normal"):
            view_id = pair[f"{visibility}_view_id"]
            row = by_view[view_id]
            if (view_id in by_pair_member or row["visibility"] != visibility or row["role"] != role
                    or row["dataset_revision"] != summary["dataset_revision"]
                    or (row["height"], row["width"]) != GRID.source_hw
                    or (row["category"], row["camera"], row["group_id"])
                    != (pair["category"], pair["camera"], pair[f"{visibility}_group_id"])):
                raise ValueError(f"Invalid frozen design member: {view_id}")
            by_pair_member[view_id] = pair
    return by_view, by_pair_member, summary["design_pairs"]


def _case(row, ref):
    return Case(row["view_id"], row["group_id"], row["category"], row["camera"], row["role"],
                row["dataset_revision"], ref, row["visibility"], "automatic-proxy", GRID)


def _visible_regions(root, visible):
    mask_path = Path(visible["native_mask"])
    if mask_path.parent != Path("native") or mask_path.suffix != ".png":
        raise ValueError("Require the frozen native PNG asset")
    payload = _read_locked(root / mask_path, visible["mask_sha256"])
    with Image.open(BytesIO(payload)) as image:
        if image.format != "PNG" or image.mode != visible["mask_mode"] or image.mode != "L":
            raise ValueError("Require the locked Real-IAD grayscale mask")
        mask = np.asarray(image) != 0
    if np.count_nonzero(mask) != visible["mask_pixels"]:
        raise ValueError("Decoded foreground differs from the locked native mask")
    ref = f"{mask_path}#sha256={visible['mask_sha256']}"
    return defect_regions(_case(visible, ref), mask, protected_questions=())


def _regions(root, image, mate, pair):
    visible = image if image["visibility"] == "visible" else mate
    geometry = _visible_regions(root, visible)
    if image is visible:
        return geometry, geometry
    if image["native_mask"] is not None or image["official_view_code"] != "OK":
        raise ValueError("Require the paired OK view with no defect mask")
    ref = f"design_pairs.jsonl#{pair['pair_id']}"
    sham = normal_regions(_case(image, ref), np.zeros(GRID.source_hw, dtype=bool),
                          sham_cells=geometry.target, geometry_ref=ref, protected_questions=())
    # The paired camera grid is an automatic proxy for physical correspondence.
    return sham, geometry


def _register(unique, keep):
    if keep is None or len(keep) == GRID.n:
        return "full"
    rows = list(keep)
    path = "r-" + sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    if unique.setdefault(path, rows) != rows:
        raise RuntimeError("Visual path hash collision")
    return path


def _trace(comparison, regions, unique, original_path):
    row = comparison.trace(regions)
    arms = []
    for arm in row["arms"]:
        arms.append({key: value for key, value in arm.items() if key != "keep"}
                    | {"path_id": _register(unique, arm["keep"])})
    # Repeated case and geometry fields live once in the manifest. Arm rows
    # are held in the shared path registry, and the trace keeps exact edits.
    row = {key: row[key] for key in ("selector", "divisor", "name", "seed", "reason", "stratum",
                                    "n", "k", "m", "matches", "actual_doses")}
    if row["reason"] is not None and comparison.name in {"context-dose-far", "factorial-far"}:
        row["reason"] = "missing-part-annotation"
    minimum = min((count for _, count in row["actual_doses"]), default=None)
    row.update(arms=arms, full_path_id="full", original_path_id=original_path,
               anchor_path_id=_register(unique, comparison.anchor), dose_offset=minimum,
               true_zero_dose=None if minimum is None else minimum == 0)
    if minimum is not None:
        pool = getattr(regions, comparison.name.removeprefix("context-dose-"))
        matched = {match.target for match in comparison.matches}
        row["locked_context"] = sorted((set(comparison.original) & pool) - regions.protected - matched)
        row["actual_dose_fractions"] = [(label, count / row["k"]) for label, count in row["actual_doses"]]
    if arms and comparison.name.startswith("factorial-"):
        family = comparison.name.removeprefix("factorial-")
        row["factor_rows"] = {
            "d": sum(match.target in regions.target for match in comparison.matches),
            "c": sum(match.target in getattr(regions, family) for match in comparison.matches),
        }
    return row


def build(root: Path, image: dict, mate: dict, rows: np.ndarray, selections: dict, *, review_sha=None) -> dict:
    """Compile the supplied frozen raster-order selector starts, without model I/O."""
    root = Path(root).resolve()
    expected = DESIGN_SHA256 if review_sha is None else review_sha
    by_view, by_pair_member, pair_count = _design(root, expected)
    view_id, mate_view_id = image["view_id"], mate["view_id"]
    pair = by_pair_member.get(view_id)
    if (by_view.get(view_id) != image or by_view.get(mate_view_id) != mate
            or pair is None or by_pair_member.get(mate_view_id) != pair or view_id == mate_view_id):
        raise ValueError("Image and mate must be the two exact locked design records of one pair")
    if not isinstance(rows, np.ndarray) or rows.shape != FEATURE_SHAPE or rows.dtype != np.float32:
        raise ValueError("Require the unchanged FP32 [576, 3584] raster-ordered merger rows")
    allowed = {(selector, divisor) for selector in SELECTORS for divisor in DIVISORS}
    if not selections or not set(selections) <= allowed:
        raise ValueError("Require one or more recognized short-set selectors and budgets")
    selectors = [selector for selector in SELECTORS if any((selector, d) in selections for d in DIVISORS)]
    if set(selections) != {(selector, divisor) for selector in selectors for divisor in DIVISORS}:
        raise ValueError("Require both locked budgets per supplied selector")

    regions, geometry = _regions(root, image, mate, pair)
    target_order = sorted(regions.target, key=lambda i: (-geometry.coverage[i], i))
    unique = {"full": None}
    starts, trace = [], []
    for selector in selectors:
        for divisor in DIVISORS:
            original = tuple(selections[selector, divisor])
            if original != indices(original, GRID.n) or len(original) != budget(GRID.n, divisor):
                raise ValueError("Require a strictly raster-ordered short set of the exact locked length")
            editor = Editor(regions, original, rows, divisor=divisor, selector=selector,
                            target_order=target_order)
            original_path = _register(unique, indices(original, GRID.n))
            state = editor.trace(())
            starts.append({"selector": selector, "divisor": divisor, "path_id": original_path,
                           "pool_counts": state["pool_counts"]})
            for seed in SEEDS:
                trace.extend(_trace(c, regions, unique, original_path) for c in editor.comparisons(seed))

    for key in ("comparisons", "pool_counts"):
        del state[key]
    state["background_scores"] = sorted(state["background_scores"].items())
    result = {
        "schema": SCHEMA, "cohort_sha256": expected, "design_pair_count": pair_count,
        "code_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("editplan.py", "geometry.py", "operators.py")},
        "denominators": {"view": 1, "design_views": pair_count * 2, "design_pairs": pair_count,
                         "design_views_per_visibility": pair_count},
        "view_id": view_id, "mate_view_id": mate_view_id, "pair_id": pair["pair_id"], "pair": pair,
        "case": asdict(regions.case), "image_sha256": image["rgb_sha256"],
        "feature_sha256": sha256(rows.astype("<f4", copy=False).tobytes(order="C")).hexdigest(),
        "seeds": SEEDS, "selectors": selectors, "starts": starts, "unique": unique, "trace": trace,
        "regions": {"target": sorted(regions.target), "target_order": target_order, "coverage": regions.coverage,
                    "near1": sorted(regions.near1), "near2": sorted(regions.near2), "far": sorted(regions.far),
                    "protected": sorted(regions.protected), "protected_by_question": {},
                    "geometry_source": regions.geometry_source, "geometry_ref": regions.geometry_ref,
                    "geometry_view_id": geometry.case.image, "geometry_mask_ref": geometry.case.eligibility_ref,
                    "geometry_coverage": geometry.coverage,
                    "geometry_sensitivity": "paired-view-grid-without-part-registration"
                    if regions.geometry_source else None},
        "pools": state,
        "annotation_gaps": {"far": "missing-part-annotation", "confirmed_background": "missing-normal-cell-annotation",
                            "joint": "missing-structure-ground-truth"},
    }
    return result


def expand(manifest: dict):
    """Yield every logical comparison arm with its executable deduplicated path."""
    for entry in manifest["trace"]:
        if entry["reason"] is not None:
            continue
        paths = {"full": entry["full_path_id"], "original": entry["original_path_id"]}
        paths.update((arm["name"], arm["path_id"]) for arm in entry["arms"])
        for arm, path in paths.items():
            yield {"view_id": manifest["view_id"], "pair_id": manifest["pair_id"],
                   "selector": entry["selector"], "divisor": entry["divisor"], "name": entry["name"],
                   "seed": entry["seed"], "arm": arm, "path_id": path, "keep": manifest["unique"][path]}


def _signature(entry):
    # Keep exact realized lengths, swap counts and context levels aligned.
    return json.dumps({"rows": entry["stratum"], "swaps": entry["m"], "factor_rows": entry.get("factor_rows"),
                       "dose_offset": entry["dose_offset"]}, sort_keys=True, separators=(",", ":"))


def aggregate(manifests, *, selectors=None) -> dict:
    """Count eligible views across all seeds, exact strata and physical pairs."""
    manifests = list(manifests)
    if not manifests:
        raise ValueError("Require a nonempty frozen image roster")
    cohort = {(m["cohort_sha256"], m["design_pair_count"], m["case"]["split"],
               tuple(sorted(m["code_sha256"].items()))) for m in manifests}
    ids = [m["view_id"] for m in manifests]
    if (len(cohort) != 1 or len(set(ids)) != len(ids) or any(m["schema"] != SCHEMA for m in manifests)):
        raise ValueError("Require unique images from the same locked manifest cohort")
    found = {selector for m in manifests for selector in m["selectors"]}
    selectors = list(selectors) if selectors is not None else [s for s in SELECTORS if s in found]
    if not selectors or len(set(selectors)) != len(selectors) or not set(selectors) <= set(SELECTORS):
        raise ValueError("Require a unique, recognized selector inventory")
    _, design_pairs, _, _ = cohort.pop()
    view_pairs, trace = {}, defaultdict(dict)
    view_selectors = {}
    rosters, comparisons = defaultdict(set), set()
    for plan in manifests:
        view = plan["view_id"]
        visibility = plan["case"]["visibility"]
        rosters[visibility].add(view)
        view_pairs[view] = plan["pair_id"]
        view_selectors[view] = set(plan["selectors"])
        for row in plan["trace"]:
            key = visibility, row["name"], row["divisor"], row["selector"], view
            if row["seed"] in trace[key] or row["seed"] not in SEEDS:
                raise ValueError("Duplicate or non-frozen comparison seed")
            trace[key][row["seed"]] = row
            comparisons.add((row["name"], row["divisor"]))

    out, paired = [], defaultdict(dict)
    for visibility, roster in sorted(rosters.items()):
        for name, divisor in sorted(comparisons):
            starts, scopes = {}, defaultdict(lambda: defaultdict(set))
            for selector in selectors:
                eligible, reasons, varying = set(), Counter(), []
                for view in sorted(roster):
                    seeds = trace.get((visibility, name, divisor, selector, view))
                    if not seeds:
                        if selector in view_selectors[view]:
                            raise ValueError("Missing comparison for a planned selector")
                        reasons["selector-not-planned"] += 1
                        continue
                    if set(seeds) != set(SEEDS):
                        raise ValueError("Incomplete preregistered comparison seeds")
                    errors = {row["reason"] for row in seeds.values()} - {None}
                    if errors:
                        reasons.update(errors)
                        continue
                    eligible.add(view)
                    signatures = {_signature(row) for row in seeds.values()}
                    if len(signatures) == 1:
                        scopes[signatures.pop()][selector].add(view)
                    else:
                        varying.append(view)
                starts[selector] = {"eligible": sorted(eligible), "eligible_count": len(eligible),
                                    "rate": len(eligible) / len(roster), "design_rate": len(eligible) / design_pairs,
                                    "excluded_count": len(roster) - len(eligible),
                                    "excluded_counts": dict(sorted(reasons.items())), "varying_scope": varying}
                paired[name, divisor, selector][visibility] = {view_pairs[view] for view in eligible}
            shared = sorted(set.intersection(*(set(x["eligible"]) for x in starts.values())))
            strata = []
            for scope, scoped in sorted(scopes.items()):
                by_selector = {selector: sorted(scoped[selector]) for selector in selectors}
                strata.append({"scope": json.loads(scope), "selectors": by_selector,
                               "common": sorted(set.intersection(*(set(ids) for ids in by_selector.values())))})
            out.append({"visibility": visibility, "name": name, "divisor": divisor,
                        "total": len(roster), "design_total": design_pairs, "selectors": starts,
                        "common_eligible": shared, "common_count": len(shared),
                        "common_rate": len(shared) / len(roster), "common_design_rate": len(shared) / design_pairs,
                        "strata": strata})

    both_planned = set.intersection(*({view_pairs[v] for v in rosters[k]} for k in ("visible", "normal")))
    paired_rows = []
    for (name, divisor, selector), groups in sorted(paired.items()):
        both_eligible = sorted(groups.get("visible", set()) & groups.get("normal", set()))
        paired_rows.append({"name": name, "divisor": divisor, "selector": selector,
                            "eligible_pair_ids": both_eligible, "eligible_count": len(both_eligible),
                            "planned_pairs": len(both_planned), "design_pairs": design_pairs,
                            "rate": len(both_eligible) / len(both_planned) if both_planned else None,
                            "design_rate": len(both_eligible) / design_pairs})
    return {"schema": SCHEMA, "cohort_sha256": manifests[0]["cohort_sha256"],
            "view_count": len(ids), "design_view_count": design_pairs * 2, "selectors": selectors,
            "comparisons": out, "paired": paired_rows}
