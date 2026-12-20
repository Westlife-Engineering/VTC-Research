"""Execute Full text, swapped-image and option-order controls on a locked review cohort."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path

from ivt.spec import put, sha, stable
from real_eval.quality import align, generate, text_only
from real_eval.scoring import check_result, read_calibration, require
from real_eval.stimuli import Cohort, DESIGN, DESIGN_SHA, Stimulus, unique
from s0.e001 import host_components

from .panel import Panel
from .review import PRELOCK_SCHEMA, _canonical, _locked_bytes, _prerequisites, _protocol, _spec
from .runner import CALIBRATION, HOST_SHA, S0


SCHEMA = "e002-review-full-controls-v1"
MODULE = "diagnostics.controls"
VARIANTS = ("text-only", "swapped-image", "reordered-options")


def review_inputs(root, panel_sha, prelock_sha, calibration_sha):
    """Validate the independently registered seal before loading review questions."""
    require(panel_sha != DESIGN_SHA, "Full review controls require a sealed cohort")
    root = Path(root).resolve()
    prelock_path = root / "prelock.json"
    payload = _locked_bytes(prelock_path, prelock_sha)
    prelock = json.loads(payload)
    require(prelock["schema"] == PRELOCK_SCHEMA and prelock["protocol"] == _protocol()
            and payload == _canonical(prelock), "Review prelock schema or source changed")
    spec = _spec(prelock["spec"], root)
    require(spec == prelock["spec"], "Review prelock evidence paths must already be resolved")
    evidence = spec["artifacts"]
    require(evidence["design"] == {"path": str((DESIGN / "summary.json").resolve()), "sha256": DESIGN_SHA}
            and evidence["calibration"] == {"path": str(CALIBRATION.resolve()), "sha256": calibration_sha}
            and ("s0" not in spec["selectors"]
                 or Path(evidence["training"]["path"]) == (S0 / "formal/final.json").resolve()),
            "Review prelock does not identify the fixed design, calibration or S0 training")
    _prerequisites(spec)
    panel = Panel(root, panel_sha)
    source_inputs = {ref["path"]: ref["sha256"] for ref in (spec["data_lock"], *evidence.values())}
    require(panel.sealed and panel.lock["prelock_sha256"] == prelock_sha
            and panel.lock["files"]["prelock.json"] == prelock_sha
            and panel.lock["selectors"] == spec["selectors"]
            and panel.lock["hypothesis_ids"] == [h["id"] for h in spec["hypotheses"]]
            and panel.lock["source_role"] == prelock["protocol"]["source_role"]
            and all(panel.lock["inputs"][path] == fingerprint for path, fingerprint in source_inputs.items())
            and panel.lock["code_sha256"] == prelock["protocol"]["code_sha256"],
            "Review cohort does not match the independently registered prelock")
    threshold, band = read_calibration(CALIBRATION, Cohort())
    return panel, spec, threshold, band


def requests(panel):
    """Use the model-side field whitelist and keep gold controls out of inference."""
    by_view = defaultdict(list)
    view_by_native = {row["native_image"]: view for view, row in panel.images.items()}
    rows = panel.rows("control_requests")
    require(all(set(row) == {"question_id", "kind", "prompt", "native_image", "variant"} for row in rows),
            "Invalid fields in a control inference request")
    controls = unique((Stimulus(**row) for row in rows), lambda s: (s.question_id, s.variant))
    for (qid, variant), stim in controls.items():
        original = panel.questions[qid]
        view = view_by_native[original.native_image]
        input_view = view_by_native[stim.native_image] if stim.native_image else None
        require(stim.kind == original.kind, "Control changed the original question kind")
        if variant == "reordered-options":
            require(input_view == view and stim.prompt != original.prompt and stim.kind != "binary",
                    "Reorder must change only the option menu")
        else:
            require(stim.prompt == original.prompt and (
                variant == "swapped-image" and input_view == panel.mate(view)["view_id"]
                or variant == "text-only" and input_view is None),
                "Control must retain the prompt and use the locked mate or no image")
        by_view[view].append((stim, input_view))
    require(all((qid, "text-only") in controls for qid in panel.questions)
            and all((qid, "reordered-options") in controls for qid, stim in panel.questions.items()
                    if stim.kind != "binary")
            and Counter(f"{s.variant}:{s.kind}" for s in controls.values()) == panel.lock["control_counts"],
            "Missing control requests or mismatched frozen control denominators")
    return by_view


def protocol(panel, spec, names, index, total, prelock_sha, cal_sha, threshold, band):
    return dict(schema=SCHEMA, cohort_sha256=panel.sha, prelock_sha256=prelock_sha,
                host_sha256=HOST_SHA, calibration_sha256=cal_sha, threshold=threshold, band=band,
                scope="all", index=index, total=total, names=names, selectors=spec["selectors"],
                controls_sha256=panel.lock["files"]["control_requests.jsonl"],
                controls_code_sha256=sha(Path(__file__)), arm="full",
                edge=672, projection="last")


def execute(host, panel, names, by_view, output):
    count = 0
    with gzip.open(output, "xt", encoding="utf-8", compresslevel=3) as stream:
        for view in names:
            for stim, input_view in by_view[view]:
                if input_view is None:
                    prompt = text_only(host, stim.prompt)
                else:
                    with panel.load(input_view) as rgb:
                        prompt = host.prepare(rgb, stim.prompt, edge=672, check=True)
                original = panel.questions[stim.question_id]
                raw = generate(host, prompt, stim, None, "last")
                record = dict(**align(original.native_image, stim), **raw, arm="full", edge=672)
                check_result(record, stim, original.native_image, "full", "last", 672)
                require(record["nt"] <= stim.limit, "Control generation exceeded its frozen limit")
                stream.write(stable(record) + "\n")
                count += 1
            stream.flush()
            print("control-view", count, flush=True)
    return count


def add_panel_args(parser):
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--prelock-sha256", required=True)
    parser.add_argument("--calibration-sha256", required=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_panel_args(parser)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    args = parser.parse_args(argv)
    require(__debug__, "Frozen review controls require Python assertions")
    panel, spec, threshold, band = review_inputs(args.panel, args.panel_sha256, args.prelock_sha256,
                                                  args.calibration_sha256)
    by_view = requests(panel)
    names = panel.selected("all", args.index, args.total)
    Host, observed = host_components()
    require(observed == HOST_SHA, "Review controls did not load the fixed E001 host")
    folder = Path(os.environ["REAL_OUTPUT"])
    lock = protocol(panel, spec, names, args.index, args.total, args.prelock_sha256,
                    args.calibration_sha256, threshold, band)
    put(folder / "protocol.json", lock)
    output = folder / "answers.jsonl.gz"
    count = execute(Host(), panel, names, by_view, output)
    require(count == sum(len(by_view[view]) for view in names) > 0, "Incomplete control shard")
    put(folder / "summary.json", dict(protocol_sha256=sha(folder / "protocol.json"),
                                      outputs_sha256=sha(output), requests=count))


if __name__ == "__main__":
    main()
