"""The original methods under the local protocol, for the main table of the report (CPU only).

Usage: diag_original_methods.py -> writes records/original-methods.json

Nothing is generated here. The four benchmarks are read from the acceptance records of the earlier
campaign. RefCOCO is re-scored from the archived predictions with the benchmark audit's own script
(``replay_refcoco_audit.py`` in the parent directory, imported, not copied): of the 25,080 expressions
of the lmms-lab val split, the 10,834 that are members of the standard UNC val (checked against the
SHA-256 of that annotation set), once as packed and once with each predicted box mapped from the padded
square back to the original image (the same mapping as ``diag_common.restore``). That script stops if a
recomputed score differs from the acceptance record. The frozen 955-expression subset is not read here:
its scores are in records/diagnostics-analysis.json.
"""

import importlib.util
import json
import math
import sys
import time

import diag_common as common

EXP = common.RECORDS.parent.parent
ARMS = ("vanilla", "f144", "mqt", "tokenpacker", "visionzip", "cdpruner")
# (acceptance file, task name in that record, metric)
BENCHMARKS = (("gqa", "gqa", "exact_match"), ("scienceqa", "scienceqa_img", "exact_match"),
              ("ocrbench", "ocrbench", "ocrbench_accuracy"), ("docvqa", "docvqa_val", "anls"))
TOKENS = dict(vanilla=576, f144=144, mqt=144, tokenpacker=144, visionzip=144, cdpruner=144)
REFCOCO = common.RUNS / "acceptance/refcoco/refcoco.json"
SCORINGS = ("all_native", "unc_native", "unc_unpadded")
COUNT_METRICS = ("ACC@0.1", "ACC@0.3", "ACC@0.5", "ACC@0.7", "ACC@0.9", "Center_ACC")  # everything but the mean IoU


def load_replay():
    path = EXP / "replay_refcoco_audit.py"
    spec = importlib.util.spec_from_file_location("replay_refcoco_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def benchmark(stem, task, metric):
    """The six arms of one benchmark as its acceptance record left them, after the checks that record makes."""
    path = common.RUNS / "acceptance" / f"{stem}.json"
    record = json.loads(path.read_text())
    if record["task"] != task or record["metric"] != metric or not record.get("paired"):
        raise SystemExit(f"{path}: not the accepted six-arm comparison of {task}")
    out = {}
    for arm in ARMS:
        a = record["arms"][arm]
        same = all(math.isclose(a["score"], a[k], abs_tol=1e-12) for k in ("reported", "logged"))
        if not (a["complete"] and a["n"] == record["expected_n"] and same and not a["per_item_mismatches"]
                and a["empty_answers"] == 0):
            raise SystemExit(f"{path}: {arm} is not a complete, re-scored run")
        out[arm] = dict(n=a["n"], correct=a["correct"], score=a["score"], cards=a["cards"])
    return dict(path=str(path), sha256=common.digest(path), metric=metric, arms=out)


def refcoco(replay):
    """Every arm on the standard UNC val: as packed, and with the predicted boxes mapped back to the original image."""
    arms = json.loads(REFCOCO.read_text())["arms"]
    if set(arms) != set(ARMS):
        raise SystemExit(f"{REFCOCO}: arms {sorted(arms)}")
    out = {}
    for arm in ARMS:
        scores = replay.replay(arms[arm])  # stops unless the packed scores equal the acceptance record
        count = dict(all_native=arms[arm]["n"], unc_native=10834, unc_unpadded=10834)
        out[arm] = dict(packed_expressions=arms[arm]["n"], unc_expressions=10834,
                        scores={name: scores[name] for name in SCORINGS},
                        correct={name: {metric: scores[name][metric] * count[name] / 100 for metric in COUNT_METRICS}
                                 for name in SCORINGS},
                        cards_used=arms[arm].get("cards_used"), zero_boxes=arms[arm]["zero_boxes"])
        for name in SCORINGS:
            for metric, value in out[arm]["correct"][name].items():
                if abs(value - round(value)) > 0.02:  # the script rounds a percentage to four decimals
                    raise SystemExit(f"{arm}/{name}/{metric}: {value} hits is not a whole number")
    return dict(path=str(REFCOCO), sha256=common.digest(REFCOCO), unc_members_sha256=replay.UNC_SHA, arms=out)


def main():
    replay, script = load_replay()
    out = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        sources=dict(replay_script=dict(path=str(script), sha256=common.digest(script), unc_members_sha256=replay.UNC_SHA),
                     benchmark_audit="BENCHMARK-AUDIT-GPU39.md section 3", run_report="RUN-REPORT-GPU39.md section 2",
                     frozen_subset="records/diagnostics-analysis.json"),
        tokens=TOKENS,
        benchmarks={stem: benchmark(stem, task, metric) for stem, task, metric in BENCHMARKS},
        refcoco=refcoco(replay))
    (common.RECORDS / "original-methods.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("replay script", out["sources"]["replay_script"]["sha256"][:8], "UNC members", replay.UNC_SHA[:8])
    for task, b in out["benchmarks"].items():
        print(f"{task:10s}", {arm: (v["correct"], round(100 * v["score"], 4)) for arm, v in b["arms"].items()})
    for arm, r in out["refcoco"]["arms"].items():
        s = r["scores"]
        print(f"{arm:11s} packed {s['all_native']['ACC@0.5']:.4f} | UNC as packed {s['unc_native']['ACC@0.5']:.4f} | "
              f"UNC restored {s['unc_unpadded']['ACC@0.5']:.4f} ({round(r['correct']['unc_unpadded']['ACC@0.5'])}/{r['unc_expressions']}), "
              f"IoU {s['unc_unpadded']['IoU']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
