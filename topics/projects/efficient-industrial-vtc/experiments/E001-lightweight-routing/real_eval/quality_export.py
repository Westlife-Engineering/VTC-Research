"""Export compact E001 automatic-quality aggregates from a verified score snapshot."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import re
import tempfile
from urllib.parse import quote


SCORE_SCHEMA = "E001.Real-IAD.auto-score.v1"
LOCK_SCHEMA = "E001.Real-IAD.auto-score-files.v1"
EXPORT_SCHEMA = "E001.Real-IAD.auto-quality-export.v1"
MAX_BYTES = 900_000
BANK_METHODS = ("AP192", "P61-160510", "merger-only")
BANK_ARMS = {f"{method}-{divisor}" for method in BANK_METHODS for divisor in (3, 8)}
COHORTS = ("quick", "rest", "design")
FULL = "full"
SCORE_PROVENANCE = "provenance.json"

CONFIG = "cohort edge arm projection"
SLICE = CONFIG + " kind slice"
RULE = SLICE + " rule"
COMPARISON = RULE + " ref ref_projection"
TRANSITIONS = (
    "n pieces clusters categories before after wrong_to_right right_to_wrong both_right both_wrong net "
    "retained delta_pp lo_pp hi_pp bootstrap_draws"
)
QUALITY = "n correct invalid accuracy no_visible_defect defect_concept"
BINARY = "n positives negatives tp fn fp tn invalid_positive invalid_negative tpr fpr tnr balanced_accuracy"
RANK = "n positives negatives min_s mean_s median_s max_s auroc ap"
AGREEMENT = (
    "n same_prefix max_option_logit_delta max_margin_delta option_winner_set_changes strict_changes "
    "selection_order_changes visual_hash_changes input_hash_changes pre_position_hash_changes "
    "position_hash_changes grid_changes n_changes k_changes selected_sha_changes selected_changes "
    "option_ids_changes first_hash_changes first_id_changes option_logits_changes generated_ids_changes "
    "stop_changes max_s_delta common_changes zero_changes common_changes_in_band"
)
SHAPE = "n_min n_max k_min k_max keep_min keep_max"

# Only these aggregate fields can be copied into the export.
COLUMNS = {
    "coverage": CONFIG + " variant status n expected paired_baseline",
    "manual-missing": "cohort kind scored status reason",
    "quality": RULE + " expected " + QUALITY + (
        " pieces ids_median ids_max limit_count mean_margin option_ties option_near_ties equal_zero "
        "near_zero equal_cut near_cut in_repeat_band categories macro_accuracy macro_accuracy_categories "
        "macro_semantic_accuracy macro_semantic_classes"
    ),
    "quality-by-category": RULE + " category expected " + QUALITY,
    "quality-by-semantics": RULE + " semantic " + QUALITY,
    "confusion": SLICE + " truth guess n",
    "binary": RULE + " expected " + BINARY + (
        " categories macro_tpr macro_tpr_categories macro_fpr macro_fpr_categories macro_tnr "
        "macro_tnr_categories macro_balanced_accuracy macro_balanced_accuracy_categories"
    ),
    "binary-by-category": RULE + " category expected " + BINARY,
    "binary-rank": SLICE + " " + RANK + " categories macro_auroc macro_auroc_categories macro_ap macro_ap_categories",
    "binary-rank-by-category": SLICE + " category " + RANK,
    "paired": COMPARISON + " expected ref_available candidate_available " + TRANSITIONS,
    "paired-by-category": COMPARISON + " category expected " + TRANSITIONS,
    "paired-alerts": COMPARISON + (
        " n pieces clusters categories before after new_yes removed_yes both_yes both_other net retained "
        "delta_pp lo_pp hi_pp bootstrap_draws changed_in_band changed_outside_band"
    ),
    "projections": SLICE + " " + AGREEMENT,
    "selector-agreement": SLICE + " ref " + AGREEMENT + " mean_selected_jaccard min_selected_jaccard",
    "controls": RULE + " variant expected " + TRANSITIONS + (
        " truth_follow_rate original_truth_correct original_truth_rate invalid changed_output same_valid_letter "
        "same_valid_concept follows_given_baseline_correct original_given_baseline_correct input_visible "
        "input_normal input_no_image mean_score_delta"
    ),
    "controls-by-category": RULE + " variant category original_truth_correct invalid " + TRANSITIONS,
}
FILE_NAME = re.compile(r"([a-z-]+)(?:\.([0-9]{3}))?\.csv")
FINGERPRINT = re.compile(r"[a-f0-9]{64}")
COARSE_DETAILS = {
    "paired-by-category": {"all"},
    "binary-by-category": {"all", "visible-tiny", "invisible"},
    "binary-rank-by-category": {"all", "tiny-and-matched-normals"},
    "controls-by-category": {"all"},
}
DETAILS = {*COARSE_DETAILS, "quality-by-category", "quality-by-semantics", "confusion"}
REQUIRED_COLUMNS = {
    "coverage": CONFIG + " variant status n expected",
    "manual-missing": "cohort kind scored status reason",
    "quality": RULE + " expected n correct invalid accuracy " + SHAPE,
    "quality-by-category": RULE + " category expected n correct invalid accuracy",
    "quality-by-semantics": RULE + " semantic n correct invalid accuracy",
    "confusion": SLICE + " truth guess n",
    "binary": RULE + " expected " + BINARY,
    "binary-by-category": RULE + " category expected " + BINARY,
    "binary-rank": SLICE + " " + RANK,
    "binary-rank-by-category": SLICE + " category " + RANK,
    "paired": RULE + " ref expected ref_available candidate_available " + TRANSITIONS,
    "paired-by-category": RULE + " ref category expected " + TRANSITIONS,
    "paired-alerts": RULE + " ref n before after new_yes removed_yes delta_pp lo_pp hi_pp",
    "projections": SLICE + " n same_prefix first_hash_changes first_id_changes strict_changes",
    "selector-agreement": SLICE + " ref n same_prefix strict_changes mean_selected_jaccard min_selected_jaccard",
    "controls": RULE + " variant expected original_truth_correct " + TRANSITIONS,
    "controls-by-category": RULE + " variant category original_truth_correct " + TRANSITIONS,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def receipt(raw):
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def data_file(path):
    require(not path.is_symlink() and path.is_file(), f"Missing or nonregular score input: {path}")
    return path.read_bytes()


def score_index(raw):
    meta = json.loads(raw)
    require(meta["schema"] == SCORE_SCHEMA, "Unsupported E001 quality score format")
    for key in ("cohort_sha256", "calibration_sha256", "scorer_sha256", "aggregate_code_sha256"):
        require(isinstance(meta[key], str) and FINGERPRINT.fullmatch(meta[key]), f"Invalid {key}")
    for key in ("threshold", "noise_band"):
        require(type(meta[key]) in (int, float) and math.isfinite(meta[key]), f"Invalid {key}")
    require(meta["noise_band"] >= 0, "Invalid noise band")
    require(isinstance(meta["source_runs"], list) and meta["source_runs"], "No score source run receipts")
    names = meta["tables"]
    require(isinstance(names, list) and len(names) == len(set(names)), "Duplicate or invalid score table names")
    by_table = {}
    for name in names:
        match = FILE_NAME.fullmatch(name)
        require(match and match[1] in COLUMNS, f"Unrecognized score table: {name}")
        by_table.setdefault(match[1], []).append(name)
    require({"coverage", "manual-missing"} <= by_table.keys(), "Missing score coverage or manual-task ledger")
    for name, files in by_table.items():
        files.sort()
        shards = [f"{name}.{index:03d}.csv" for index in range(1, len(files) + 1)]
        require(files == [f"{name}.csv"] or (len(files) > 1 and files == shards),
                f"Incomplete or mixed score CSV shards: {name}")
    return meta, by_table


def dump_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def lock_scores(source, output, host="gpu41"):
    source = source.resolve()
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host), "Invalid source host")
    raw = data_file(source / SCORE_PROVENANCE)
    _, tables = score_index(raw)
    files = {SCORE_PROVENANCE: receipt(raw)}
    for names in tables.values():
        for name in names:
            files[name] = receipt(data_file(source / name))
    dump_json(output, dict(schema=LOCK_SCHEMA, host=host, score_directory=str(source), files=files))


def verified_file(source, files, name):
    raw = data_file(source / name)
    require(receipt(raw) == files[name], f"Score SHA-256 or size differs from lock: {name}")
    return raw


def score_rows(raw, name, table):
    reader = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    header = reader.fieldnames
    require(header and len(header) == len(set(header)) and set(REQUIRED_COLUMNS[table].split()) <= set(header),
            f"Missing or invalid score CSV header: {name}")
    for row in reader:
        require(None not in row and None not in row.values() and row["cohort"] in COHORTS,
                f"Malformed or unknown cohort in {name}, row {reader.line_num}")
        yield row


def check_coverage(coverage):
    keys = set()
    for row in coverage:
        key = tuple(row[field] for field in (*CONFIG.split(), "variant"))
        n, expected = int(row["n"]), int(row["expected"])
        status = "complete" if n == expected else "partial" if n else "missing"
        require(key not in keys and 0 <= n <= expected and row["status"] == status,
                f"Inconsistent score coverage: {key}")
        if row.get("paired_baseline"):
            require(0 <= int(row["paired_baseline"]) <= n, f"Inconsistent paired baseline coverage: {key}")
        keys.add(key)
    require(keys, "The score coverage ledger is empty")


def details_cohort(coverage, scored_cohorts):
    for cohort in ("design", "quick", "rest"):
        if cohort in scored_cohorts and any(
            row["cohort"] == cohort and row["variant"] == "original" and row["arm"] == FULL
            and row["edge"] == "672" and row["projection"] == "last" and row["status"] == "complete"
            and int(row["n"]) > 0 for row in coverage
        ):
            return cohort
    return next((cohort for cohort in ("design", "quick", "rest") if cohort in scored_cohorts), None)


def keep_detail(table, row, primary):
    if row["cohort"] != primary:
        return False
    if table == "quality-by-category":
        return row["rule"] == "generated"
    if table == "paired-by-category" and row["rule"] != "generated":
        return False
    return table not in COARSE_DETAILS or row["slice"] in COARSE_DETAILS[table]


def bank_coverage(coverage):
    rows = [row for row in coverage if row["cohort"] == "design" and row["edge"] == "672"
            and row["variant"] == "original" and row["arm"] in BANK_ARMS]
    expected_configs = {(arm, projection) for arm in BANK_ARMS for projection in ("last", "all")}
    seen = {(row["arm"], row["projection"]) for row in rows}
    require(len(seen) == len(rows) and seen <= expected_configs, "Invalid design bank coverage grid")
    present = sum(int(row["n"]) > 0 for row in rows)
    complete = sum(row["status"] == "complete" and int(row["n"]) == int(row["expected"]) > 0 for row in rows)
    status = "complete" if complete == len(expected_configs) else "partial" if present else "missing"
    return dict(status=status, expected_configurations=len(expected_configs), observed_configurations=present,
                complete_configurations=complete, methods=list(BANK_METHODS))


def shape_rows(rows):
    shapes = {}
    keys = CONFIG.split()
    for row in rows:
        if row["slice"] != "all" or row["rule"] != "generated":
            continue
        key = tuple(row[field] for field in keys)
        values = tuple(row[field] for field in SHAPE.split())
        require(shapes.setdefault(key, values) == values, f"Inconsistent visual budget: {key}")

    budgets = []
    for (cohort, edge, arm, projection), values in shapes.items():
        n_min, n_max, k_min, k_max = map(int, values[:4])
        side = math.isqrt(n_min)
        method, divisor, scale = arm, None, 1.0
        if arm.startswith("resize-"):
            method, scale = arm.split("-", 1)
            scale = float(scale)
        elif arm != FULL:
            method, divisor = arm.rsplit("-", 1)
            divisor = int(divisor)
        expected_side = math.floor(int(edge) * scale / 28 + .5)
        expected_k = n_min if divisor is None else (2 * n_min + divisor) // (2 * divisor)
        require(side == expected_side and n_min == n_max == side * side > 0 and k_min == k_max == expected_k,
                f"Inconsistent visual grid or K: {(cohort, edge, arm, projection)}")
        full = shapes.get((cohort, edge, FULL, projection))
        budgets.append(dict(cohort=cohort, edge=edge, arm=arm, projection=projection, method=method,
                            uses_bank=int(arm in BANK_ARMS), selection_divisor=divisor, requested_scale=scale,
                            processed_edge_px=side * 28, merger_grid_side=side, visual_n=n_min, visual_k=k_min,
                            retained_of_grid=values[4], retained_of_full=(
                                format(k_min / int(full[0]), ".9g") if full else None
                            )))
    return budgets


def projection_effects(rows):
    pairs = {}
    keys = "cohort edge arm kind slice rule".split()
    for row in rows:
        if row["ref"] != FULL or row.get("ref_projection") or int(row["n"]) != int(row["expected"]):
            continue
        key = tuple(row[field] for field in keys)
        group = pairs.setdefault(key, {})
        require(row["projection"] not in group, f"Duplicate quality comparison: {key}")
        group[row["projection"]] = row
    effects = []
    for key, group in pairs.items():
        if set(group) != {"last", "all"}:
            continue
        last, all_positions = group["last"], group["all"]
        n = int(last["n"])
        require(n > 0 and all_positions["n"] == last["n"], f"Mismatched projection comparison: {key}")
        net = int(last["net"]) - int(all_positions["net"])
        effects.append(dict(zip(keys, key), ref=FULL, n=n, candidate_minus_full_last_pp=last["delta_pp"],
                            candidate_minus_full_all_pp=all_positions["delta_pp"],
                            last_minus_all_pp=format(100 * net / n, ".9g")))
    return effects


def csv_files(folder, name, rows, fields):
    if not rows:
        return []
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")

    def encode(values):
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(values)
        return buffer.getvalue().encode("utf-8")

    header = encode(fields)
    block, count, entries = bytearray(header), 0, []

    def flush():
        filename = f"{name}.csv" if not entries else f"{name}.{len(entries) + 1:03d}.csv"
        (folder / filename).write_bytes(block)
        entries.append(dict(file=filename, rows=count, **receipt(block)))

    for row in rows:
        line = encode(row.get(key) for key in fields)
        require(len(header) + len(line) <= MAX_BYTES, f"One publication row exceeds size limit: {name}")
        if len(block) + len(line) > MAX_BYTES:
            flush()
            block, count = bytearray(header), 0
        block.extend(line)
        count += 1
    flush()
    if len(entries) > 1:
        first = f"{name}.001.csv"
        (folder / entries[0]["file"]).rename(folder / first)
        entries[0]["file"] = first
    return entries


def export(lock, output):
    require(not output.exists(), "Use a new quality output directory")
    raw_lock = lock.read_bytes()
    locked = json.loads(raw_lock)
    require(locked["schema"] == LOCK_SCHEMA, "Unsupported E001 score lock")
    source = Path(locked["score_directory"])
    files, host = locked["files"], locked["host"]
    require(source.is_absolute() and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host), "Invalid score location")
    raw_meta = verified_file(source, files, SCORE_PROVENANCE)
    meta, tables = score_index(raw_meta)
    expected = {SCORE_PROVENANCE, *(name for names in tables.values() for name in names)}
    require(set(files) == expected, "Score files differ from the locked manifest")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".quality-export-", dir=output.parent) as scratch:
        folder = Path(scratch) / "report"
        folder.mkdir()
        products = {}
        primary = None
        # Coverage and quality are read first to select the cohort of detailed tables.
        order = ["coverage", "quality", *(table for table in tables if table not in {"coverage", "quality"})]
        for table in order:
            rows = []
            for name in tables.get(table, ()):
                raw = verified_file(source, files, name)
                rows.extend(row for row in score_rows(raw, name, table)
                            if table not in DETAILS or keep_detail(table, row, primary))
            if table == "coverage":
                check_coverage(rows)
                coverage = rows
            if table == "quality":
                primary = details_cohort(coverage, {row["cohort"] for row in rows})
                budgets = shape_rows(rows)
                if budgets:
                    products["visual-budget"] = csv_files(folder, "visual-budget", budgets, list(budgets[0]))
            if table == "paired":
                effects = projection_effects(rows)
                if effects:
                    products["projection-effects"] = csv_files(folder, "projection-effects", effects, list(effects[0]))
            if rows:
                products[table] = csv_files(folder, table, rows, COLUMNS[table].split())

        private_files = {name: dict(info, uri=f"ssh://{host}{quote(str(source / name), safe='/')}")
                         for name, info in sorted(files.items())}
        context = {key: meta[key] for key in (
            "cohort_sha256", "scorer_sha256", "aggregate_code_sha256", "calibration_sha256", "bootstrap_draws",
            "bootstrap_seed", "threshold", "noise_band", "cohort_outputs", "joint_status"
        )}
        dump_json(folder / SCORE_PROVENANCE, dict(context, schema=EXPORT_SCHEMA, provenance="local-measurement",
            evaluation_scope="development-automatic", source_run_count=len(meta["source_runs"]),
            score_lock_sha256=receipt(raw_lock)["sha256"], source_files=private_files,
            exporter_sha256=receipt(Path(__file__).read_bytes())["sha256"],
            detail_cohort=primary, design_bank_coverage=bank_coverage(coverage), tables=products))
        require(not output.exists(), "Use a new quality output directory")
        folder.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    snapshot = sub.add_parser("lock", help="Snapshot the scorer manifest and each declared CSV")
    snapshot.add_argument("--source", type=Path, required=True)
    snapshot.add_argument("--host", default="gpu41")
    snapshot.add_argument("--output", type=Path, required=True)
    release = sub.add_parser("export", help="Verify a locked snapshot and export aggregate tables")
    release.add_argument("--lock", type=Path, required=True)
    release.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "lock":
            lock_scores(args.source, args.output, host=args.host)
        else:
            export(args.lock, args.output)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
