"""Reduce published E003 main-condition product strata for the locked directed pairs."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
import os
from pathlib import Path

from publish import table


SPLITS = {"dev1": "fitted_dev1", "dev2": "locked_dev1"}
N_PRODUCTS = 24
PANEL_N = (96, 48, 48)  # Visible, normal, invisible.
J_COUNTS = ("n", "rescued", "lost", "retained", "before", "net")
PAIR_COUNTS = (*J_COUNTS, "normal_fpr", "invisible_fpr")
PRODUCT_COUNTS = ("n", "rescued", "lost", "retained", "base_count", "net",
                  "normal", "delta_normal", "invisible", "delta_invisible")
ENDPOINTS = ("base", "other")


def require(test, message):
    if not test:
        raise ValueError(message)


def file_record(path, data, reference):
    return dict(path=os.path.relpath(path, reference), sha256=sha256(data).hexdigest())


def directed_pair(row, context):
    key = tuple(row.get(name) for name in ENDPOINTS)
    require(all(isinstance(name, str) and name and name == name.strip() for name in key)
            and key[0] != key[1], f"{context}: invalid directed pair {key}")
    return key


def deployment_pairs(selection):
    rows = selection.get("deployment_pairs") if isinstance(selection, dict) else None
    require(isinstance(rows, list) and rows, "expected a nonempty deployment_pairs list")
    pairs = {}
    for row in rows:
        require(isinstance(row, dict), "invalid deployment pair")
        key = directed_pair(row, "selection")
        family = row.get("family")
        require(isinstance(family, str) and family.strip() == family and family,
                f"selection: missing or invalid family for {key}")
        require(key not in pairs, f"selection: duplicate directed pair {key}")
        require(key[0].partition(".")[0] == key[1].partition(".")[0],
                f"selection: different deployment budgets for {key}")
        pairs[key] = family
    return pairs


def csv_rows(data, columns, path):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    fields = reader.fieldnames or []
    require(len(fields) == len(set(fields)) and set(columns) <= set(fields),
            f"{path}: missing or duplicate CSV columns")
    for row in reader:
        require(None not in row and None not in row.values(), f"{path}:{reader.line_num}: malformed CSV row")
        yield row


def counts(row, columns, context):
    try:
        return {name: int(row[name]) for name in columns}
    except ValueError as exc:
        raise ValueError(f"{context}: invalid integer counts") from exc


def check_joint(row, before, context):
    rescued, lost, retained = (row[name] for name in ("rescued", "lost", "retained"))
    require(min(rescued, lost, retained) >= 0 and rescued + lost + retained <= row["n"]
            and before == retained + lost and row["net"] == rescued - lost,
            f"{context}: inconsistent visible-joint transitions")


def joined_counts(total, strata, context):
    check_joint(total, total["before"], context)
    expected = dict(total, normal=PANEL_N[1], invisible=PANEL_N[2])
    columns = dict(before="base_count", normal_fpr="delta_normal", invisible_fpr="delta_invisible")
    for name, expected_count in expected.items():
        column = columns.get(name, name)
        require(sum(row[column] for row in strata.values()) == expected_count,
                f"{context}: product sums disagree with {name}")
    require(total["n"] == PANEL_N[0], f"{context}: expected {PANEL_N[0]} visible workpieces")


def read_publication(directory, split, pairs, reference):
    source_path = directory / "source.json"
    source_data = source_path.read_bytes()
    source = json.loads(source_data)
    require(source.get("split") == split and source.get("support_seed") == 42
            and source.get("option_permutation") is False and source.get("batch") == 3
            and source.get("n") == sum(PANEL_N) and source.get("thresholds") == SPLITS[split]
            and ("model_seed" not in source or source["model_seed"] == 42),
            f"{source_path}: wrong split or main condition")
    inputs = {"source.json": file_record(source_path, source_data, reference)}
    files = {}
    for name in ("pairs.csv", "strata.csv"):
        path = directory / name
        files[name] = path.read_bytes()
        inputs[name] = file_record(path, files[name], reference)
        require(inputs[name]["sha256"] == source.get("outputs", {}).get(name),
                f"{path}: SHA-256 mismatch")

    totals = {}
    path = directory / "pairs.csv"
    for row in csv_rows(files[path.name], (*ENDPOINTS, *PAIR_COUNTS), path):
        key = directed_pair(row, path)
        require(key not in totals, f"{path}: duplicate directed pair {key}")
        totals[key] = counts(row, PAIR_COUNTS, f"{path} {key}") if key in pairs else None
    require(source.get("pairs") == len(totals), f"{path}: pair count differs from source.json")
    require(pairs.keys() <= totals.keys(), f"{path}: missing deployment pairs {sorted(pairs.keys() - totals.keys())}")

    strata = {key: {} for key in pairs}
    path = directory / "strata.csv"
    for row in csv_rows(files[path.name], (*ENDPOINTS, "group", "value", *PRODUCT_COUNTS), path):
        key = (row["base"], row["other"])
        if row["group"] != "by_product" or key not in pairs:
            continue
        product = row["value"]
        context = f"{path} {key} {product!r}"
        require(product and product == product.strip() and product not in strata[key],
                f"{context}: invalid or duplicate product")
        data = counts(row, PRODUCT_COUNTS, context)
        check_joint(data, data["base_count"], context)
        require(data["n"] > 0 and data["normal"] >= abs(data["delta_normal"])
                and data["invisible"] >= abs(data["delta_invisible"]),
                f"{context}: invalid metric denominators or false-positive counts")
        strata[key][product] = data

    panel = None
    joint_counts = {}
    for key, products in strata.items():
        context = f"{directory} {key}"
        require(len(products) == N_PRODUCTS, f"{context}: expected {N_PRODUCTS} products")
        joined_counts(totals[key], products, context)
        denominators = {name: (row["n"], row["normal"], row["invisible"]) for name, row in products.items()}
        if panel is None:
            panel = denominators
        require(panel == denominators, f"{context}: product roster or denominators differ across pairs")
        for name, row in products.items():
            before = row["base_count"]
            for arm, count in zip(key, (before, before + row["net"])):
                require(joint_counts.setdefault((arm, name), count) == count,
                        f"{context}: inconsistent visible-joint counts for {arm} on {name}")
    return totals, strata, panel, inputs


def sign_flip_p(deltas):
    """Exact inclusive right tail of the independent product sign-flip distribution."""
    distribution = Counter({0: 1})
    for delta in deltas:
        next_distribution = Counter()
        for score, count in distribution.items():
            next_distribution[score + delta] += count
            next_distribution[score - delta] += count
        distribution = next_distribution
    observed = sum(deltas)
    return Fraction(sum(count for score, count in distribution.items() if score >= observed),
                    2 ** len(deltas))


def holm_adjust(p_values):
    adjusted = [None] * len(p_values)
    running = Fraction(0)
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = max(running, min(Fraction(1), (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def summarize(split, family, key, total, products):
    net, normal, invisible = (total[column] for column in ("net", "normal_fpr", "invisible_fpr"))
    deltas = [row["net"] for row in products.values()]
    excluded = [(net - row["net"], normal - row["delta_normal"], invisible - row["delta_invisible"])
                for row in products.values()]
    return dict(split=split, family=family, base=key[0], other=key[1], net=net, normal_fpr=normal,
                invisible_fpr=invisible, j_positive_products=sum(delta > 0 for delta in deltas),
                j_negative_products=sum(delta < 0 for delta in deltas),
                j_zero_products=deltas.count(0), loo_net_min=min(row[0] for row in excluded),
                loo_net_max=max(row[0] for row in excluded), loo_normal_fpr_max=max(row[1] for row in excluded),
                loo_invisible_fpr_max=max(row[2] for row in excluded),
                loo_pass_count=sum(j > 0 and n <= 0 and i <= 0 for j, n, i in excluded),
                loo_total=len(excluded), sign_flip_p=sign_flip_p(deltas))


def report(selection_path, dev1, dev2, out):
    selection_data = selection_path.read_bytes()
    pairs = deployment_pairs(json.loads(selection_data))
    inputs = {"selection": file_record(selection_path, selection_data, out)}
    rows = []
    panels = {}
    for split, directory in zip(SPLITS, (dev1, dev2)):
        totals, strata, panels[split], inputs[split] = read_publication(directory, split, pairs, out)
        current = [summarize(split, family, key, totals[key], strata[key]) for key, family in pairs.items()]
        for row, adjusted in zip(current, holm_adjust([row["sign_flip_p"] for row in current])):
            row["sign_flip_p"] = float(row["sign_flip_p"])
            row["sign_flip_holm_p"] = float(adjusted)
        rows.extend(current)
    require(panels["dev1"].keys() == panels["dev2"].keys(), "product roster differs across splits")

    code = Path(__file__).resolve()
    manifest = dict(
        path_base="directory containing source.json",
        inputs=inputs,
        implementation=file_record(code, code.read_bytes(), out),
        products=sorted(panels["dev1"]),
        definitions=dict(
            scope="One main-condition row per directed deployment pair and split. Model initialization "
                  "must be checked in the upstream confirmation receipts when absent from publication metadata.",
            differences="Other minus base. J counts visible pieces with all three raw first-token answers "
                        "correct. The two FPR columns count raw visibility false-positive differences.",
            leave_one_out="Drop one product at a time from the paired workpieces. A deletion passes when "
                          "the remaining J difference is positive and both FP differences are nonpositive.",
            sign_flip_p="Sensitivity diagnostic. Under independent, sign-exchangeable product deltas "
                        "under the null, the integer dynamic program computes the probability that the "
                        "signed J sum is at least the observed sum, including equality and zero deltas.",
            sign_flip_holm_p="Holm step-down adjustment across all locked directed deployment pairs within "
                             "each split. Dev1 selection and both splits' historical exposure limit "
                             "interpretation to a sensitivity diagnostic.",
        ),
    )
    csv_path, source_path = out / "products.csv", out / "source.json"
    out.mkdir(parents=True, exist_ok=False)
    try:
        table(csv_path, rows)
        manifest["outputs"] = {csv_path.name: sha256(csv_path.read_bytes()).hexdigest()}
        with source_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    except OSError:
        source_path.unlink(missing_ok=True)
        csv_path.unlink(missing_ok=True)
        out.rmdir()
        raise
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("dev1", type=Path)
    parser.add_argument("dev2", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        rows = report(args.selection, args.dev1, args.dev2, args.out)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(len(rows), "split-by-pair rows verified", args.out)
