"""Pair native E001-style Chat logs, verify budget and bootstrap per-image score gaps."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


COUNTS = {"ocrbench": 1000, "docvqa_val": 5349, "textvqa_val": 5000, "mme": 2374}


def load(directory, task, dense):
    def lines(path):
        return [json.loads(line) for line in path.open()]

    path, = directory.rglob("*samples*.jsonl")
    rows = sorted(lines(path), key=lambda row: row["doc_id"])
    assert [row["doc_id"] for row in rows] == list(range(COUNTS[task]))
    config_path, = directory.rglob("*results*.json")
    native = json.loads(config_path.read_text())
    assert native["n-samples"][task] == {"original": COUNTS[task], "effective": COUNTS[task]}
    assert str(native["config"]["batch_size"]) == "1" and not native["config"]["gen_kwargs"]
    config = native["configs"][task]
    assert config["num_fewshot"] == 0 and config["repeats"] == 1
    groups = json.loads((directory / "source-groups.json").read_text())
    for row, group in zip(rows, groups, strict=True):
        row["source_group"] = json.dumps(group, sort_keys=True)
    events = lines(directory / "trace.jsonl")
    assert events[0]["dtype"] == "torch.bfloat16" and events[0]["attention"] == "sdpa"
    assert events[0]["pixels"] == [200704, 1806336]
    assert events[0]["generate_module"] == "lmms_eval.models.chat.qwen2_5_vl"
    assert events[0]["generation_config"]["repetition_penalty"] == 1.05
    gen, = [e["generate_args"] for e in events if "generate_args" in e]
    assert gen["do_sample"] is False and gen["num_beams"] == 1 and gen["eos_token_id"] == 151645
    assert gen["max_new_tokens"] == {"ocrbench":128, "docvqa_val":32, "textvqa_val":128, "mme":16}[task]
    images = [e for e in events if "original" in e]
    for row, event in zip(sorted(rows, key=lambda row: row["input"]), images, strict=True):
        t, h, w = event["grid"]
        h, w = h // 2, w // 2
        expected = t * h * w if dense else t * max(1, h * 2 // 3) * max(1, w * 2 // 3)
        assert event["actual"] == expected and event["original"] == t * h * w
        row["processed_image"] = event["image"]
        row["task_protocol"] = (native["task_hashes"][task], config["generation_kwargs"], gen)
    return rows


def metrics(row, task):
    if task == "mme":
        score, = [v for k, v in row.items() if k.startswith("mme_") and isinstance(v, dict)]
        return score["category"], score["question_id"], score["score"]
    if task == "ocrbench":
        value = row["ocrbench_accuracy"]["score"]
    elif task == "docvqa_val":
        value = row["anls"]
    else:
        value = row["exact_match"]
    return "", row["source_group"], value


def compare(a, b, task):
    groups = defaultdict(lambda: defaultdict(list))
    corrected = regressed = 0
    for x, y in zip(a, b, strict=True):
        assert all(x[k] == y[k] for k in ("doc_id", "input", "target", "doc_hash", "processed_image", "source_group"))
        assert x.get("task_protocol") == y.get("task_protocol")
        cat, img, xscore = metrics(x, task)
        other_cat, other_img, yscore = metrics(y, task)
        assert (cat, img) == (other_cat, other_img)
        groups[cat][img].append((xscore, yscore))
        corrected += int(xscore == 0 and yscore == 1)
        regressed += int(xscore == 1 and yscore == 0)
    rng = np.random.default_rng(42)
    estimates = np.zeros(10000)
    point = 0
    for category in groups.values():
        diffs, counts = [], []
        for pairs in category.values():
            scores = np.asarray(pairs, dtype=float)
            if task == "mme":
                assert len(scores) == 2
                component = scores.mean(axis=0) + (scores.sum(axis=0) == 2)
                diffs.append(component[1] - component[0])
                counts.append(1)
            else:
                diffs.append((scores[:, 1] - scores[:, 0]).sum())
                counts.append(len(scores))
        diffs, counts = np.asarray(diffs), np.asarray(counts)
        point += 100 * diffs.sum() / counts.sum()
        for start in range(0, 10000, 100):
            idx = rng.integers(len(diffs), size=(100, len(diffs)))
            estimates[start:start+100] += 100 * diffs[idx].sum(1) / counts[idx].sum(1)
    return dict(delta=point, lower95=float(np.quantile(estimates, 0.05)),
                zero_to_one=corrected, one_to_zero=regressed, paired_questions=len(a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--manifest", type=Path, required=True, help="Accepted training manifest used by local 2/3")
    parser.add_argument("--overlap", type=Path, required=True, help="Pre-evaluation exact RGB audit receipt")
    args = parser.parse_args()
    overlap = json.loads(args.overlap.read_text())
    if overlap["calibration_rows"] != COUNTS or overlap["exact_rgb_matches"]:
        raise ValueError("Resolve training/evaluation overlap before releasing the other budgets")
    rows = {}
    passed = True
    for task in COUNTS:
        vanilla, official, local = [load(args.logs / arm / task, task, arm == "vanilla")
                                    for arm in ("vanilla", "official", "r067")]
        calibration = compare(official, local, task)
        ok = calibration["lower95"] >= (-40 if task == "mme" else -1)
        rows[task] = dict(local_minus_official=calibration, passed=bool(ok),
                          local_minus_vanilla=compare(vanilla, local, task))
        print(json.dumps(dict(task=task, **rows[task])))
        passed &= ok
    digest = hashlib.sha256()
    with args.manifest.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != overlap["manifest_sha256"]:
        raise ValueError("The overlap receipt belongs to another training manifest")
    receipt = dict(overlap_sha256=hashlib.sha256(args.overlap.read_bytes()).hexdigest(), experiment="E008", reference_ratio="2/3", manifest_sha256=digest.hexdigest(),
                   passed=bool(passed), tasks=rows)
    with (args.logs / "calibration.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
