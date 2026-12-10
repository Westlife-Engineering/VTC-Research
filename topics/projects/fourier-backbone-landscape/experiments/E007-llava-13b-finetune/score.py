"""CPU validation and paired image-cluster analysis of E007 native lmms-eval logs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E002-llava-fourier-budget-sweep"))
import quality
from protocol import TASKS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_name("." + uuid4().hex)
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def verify(folder, count=None):
    meta = read(folder / "e007.json")
    task, arm = meta["task"], meta["arm"]
    recipe = read(HERE / "recipe.json")
    require(task in recipe["benchmark"]["primary"], "Unexpected task")
    allowed = set(recipe["benchmark"]["arms"])
    if task == "ocrbench":
        allowed.update(recipe["benchmark"]["initial_ocr_arms"])
    require(arm in allowed and folder.name == task and folder.parent.name == arm, "Wrong attempt")
    require(meta["recipe"] == recipe and meta["assets_sha256"] == sha(HERE / recipe["assets"])
            and meta["train_sha256"] == sha(HERE / "train.py")
            and meta["bench_sha256"] == sha(HERE / "bench.py"), "Protocol changed")
    n = TASKS[task] if count is None else count
    audit = {}
    native = quality.validate(folder, task, n, audit)
    samples, trace = quality.load(folder, task, n)
    budget = 576 if arm == "vanilla-576" else int(arm.split("-")[0][1:])
    require(meta["budget"] == budget, "Wrong budget")
    for i, record in trace.items():
        require(record["projected"] == budget and record["vit"] == 576
                and record["prefill"] == record["prompt_length"] - 1 + budget
                and record["feature_dtype"] == record["projected_dtype"] == "torch.float16"
                and np.isfinite(record["feature_rms"]), f"Invalid visual path at {i}")
        require(correct(task, samples[i]) in (0, 1), f"Invalid score at {i}")
    paths = [folder / "e007.json", folder / "trace.jsonl", *quality.files(folder, task)]
    receipt = dict(task=task, arm=arm, count=n, native=native, **audit,
                   files={str(p.relative_to(folder)): sha(p) for p in paths}, scorer=sha(Path(__file__)))
    dest = folder / "acceptance.json"
    if dest.exists():
        require(read(dest) == receipt, "Previously accepted evidence changed")
    else:
        save(dest, receipt)
    return samples, trace


def correct(task, sample):
    return sample["ocrbench_accuracy"]["score"] if task == "ocrbench" else sample["exact_match"]


def summarize(rows):
    if not rows:
        return {"n": 0}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row["scores"])
    arrays = [np.asarray(grouped[key], dtype=float) for key in sorted(grouped)]
    counts = np.array([len(a) for a in arrays])
    totals = np.stack([a.sum(axis=0) for a in arrays])
    scores = np.concatenate(arrays)
    means = scores.mean(axis=0)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(100):
        ids = rng.integers(len(arrays), size=(100, len(arrays)))
        draws.append(totals[ids].sum(axis=1) / counts[ids].sum(axis=1, keepdims=True))
    boot = np.concatenate(draws)

    def interval(values):
        return np.percentile(values, [2.5, 97.5], axis=0).tolist()

    def difference(i, j):
        return dict(pp=float(100 * (means[i] - means[j])), ci95=interval(100 * (boot[:, i] - boot[:, j])))

    flips = scores[:, -1] - scores[:, -2]
    result = dict(n=len(rows), clusters=len(arrays), correct=totals.sum(axis=0).astype(int).tolist(),
                  accuracy=means.tolist(), ci95=interval(boot), gain=difference(-1, -2),
                  wrong_to_right=int((flips == 1).sum()), right_to_wrong=int((flips == -1).sum()),
                  empty=[sum(not r["answers"][i].strip() for r in rows) for i in range(len(means))])
    if len(means) == 3:
        patterns = Counter("".join(map(str, map(int, row))) for row in scores)
        gap = boot[:, 0] - boot[:, 1]
        invalid = int((gap <= 0).sum())
        observed = means[0] - means[1]
        stable = observed > 0 and interval(gap)[0] > 0
        result.update(initial_loss=difference(0, 1), residual=difference(0, 2),
                      patterns={f"{i:03b}": patterns[f"{i:03b}"] for i in range(8)},
                      recovered=[patterns["101"], patterns["100"] + patterns["101"]],
                      regressed=[patterns["110"], patterns["110"] + patterns["111"]],
                      nonpositive_draws=invalid, nonpositive_fraction=invalid / len(gap),
                      recovery=float((means[2] - means[1]) / observed) if stable else None,
                      recovery_ci95=interval((boot[:, 2] - boot[:, 1]) / gap) if stable and not invalid else None)
    return result


def compare(args):
    task = args.task
    paths = [args.reference, args.candidate]
    recovery = args.command == "recovery"
    if recovery:
        paths.insert(0, args.dense_reference)
    require(all(p.name == task and (p / "acceptance.json").is_file() for p in paths), "Unverified inputs")
    arms = [p.parent.name for p in paths]
    valid = []
    for b in (64, 256):
        direct = f"f{b}-direct"
        valid.extend([["vanilla-576", direct], [direct, direct + "-scaled"],
                      ["vanilla-576", direct, f"f{b}-adapted"]])
    require(arms in valid, "Wrong matched comparison")
    runs = [verify(path) for path in paths]
    summary = dict(task=task, arms=arms, receipts=[sha(p / "acceptance.json") for p in paths])
    if recovery:
        coverage = read(args.subset_manifest)
        bundle = read(args.candidate / "e007.json")["bundle"]
        require(coverage["dataset_sha256"] == bundle["dataset_sha256"], "Wrong coverage manifest")
        groups = quality.indexed(coverage[task], TASKS[task])
        summary["coverage_sha256"] = sha(args.subset_manifest)
    rows = []
    for i in range(TASKS[task]):
        for run in runs[1:]:
            quality.pair(runs[0], run, i)
        sample, trace = runs[0][0][i], runs[0][1][i]
        group = str(trace["size"]) + trace["source_rgb"]
        clean = None
        if recovery:
            entry = groups[i]
            require(entry["source_rgb"] == trace["source_rgb"] and type(entry["clean"]) is bool
                    and isinstance(entry["group"], str) and entry["group"], f"Invalid coverage at {i}")
            group, clean = entry["group"], entry["clean"]
            if task == "gqa":
                require(group == trace["image_id"], f"Wrong GQA image at {i}")
        if arms[-1].endswith("-scaled"):
            multiplier = int(arms[-1].split("-")[0][1:]) ** 0.5 / 24
            require(np.isclose(runs[-1][1][i]["feature_rms"], trace["feature_rms"] * multiplier,
                               rtol=0.002, atol=1e-6), f"Wrong amplitude at {i}")
        rows.append(dict(doc_id=i, group=group, clean=clean, source_rgb=trace["source_rgb"],
                         category=sample.get("ocrbench_accuracy", {}).get("question_type"),
                         prompt=sample["input"], target=sample["target"],
                         answers=[quality.answer(samples[i]) for samples, _ in runs],
                         scores=[int(correct(task, samples[i])) for samples, _ in runs]))
    summary["full"] = summarize(rows)
    if recovery:
        summary["clean"] = summarize([r for r in rows if r["clean"]])
    if task == "ocrbench":
        summary["categories"] = {name: summarize([r for r in rows if r["category"] == name])
                                 for name in sorted({r["category"] for r in rows})}
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "paired.jsonl").open("x") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    save(args.output / "summary.json", summary)


def main():
    require(__debug__, "E002 validation needs assertions enabled")
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify")
    check.add_argument("--attempt", required=True, type=Path)
    check.add_argument("--expected-count", type=int, choices=[3])
    for name in ("pair", "recovery"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--task", required=True, choices=["ocrbench"] if name == "pair" else ["ocrbench", "gqa"])
        for key in ("reference", "candidate", "output"):
            cmd.add_argument("--" + key, required=True, type=Path)
        if name == "recovery":
            cmd.add_argument("--dense-reference", required=True, type=Path)
            cmd.add_argument("--subset-manifest", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.attempt, args.expected_count)
    else:
        compare(args)


if __name__ == "__main__":
    main()
