"""Bind the dev wrong-image control to the input actually consumed and its dense trace."""

from __future__ import annotations
from shared.evidence import *
from shared.statistics_utils import write
from analysis_core import verified_file
import sys


def main():
    dest = Path(sys.argv[1])
    geo, *runs = parentruns()
    checks = []
    links = []
    for d in IND:
        controls_by_id = {
            r["id"]: r for r in raw_rows(verified_file(geo, d + ".dev_views.jsonl.gz")) if r["wrong_id"]
        }
        assert len(controls_by_id) == 64
        for run in runs:
            data = {s["id"]: (s, p["D"], p["Wrong"]) for s, p in groups(run, d)}
            assert data.keys() == controls_by_id.keys()
            replies = []
            for sid, (s, base, wrong) in data.items():
                r = controls_by_id[sid]
                ref = r["wrong_id"]
                alternative, control, _ = data[ref]
                assert ref == s["wrong_id"] == wrong["mapping"]["wrong_id"]
                assert (
                    r["sha256"] == s["sha256"] == wrong["image"]
                    and s["group_id"] != alternative["group_id"]
                )
                assert wrong["mapping"]["input_ids"] == base["mapping"]["input_ids"]
                for k in ("input_hash", "visual_hash", "original", "canvas", "grid"):
                    assert wrong["mapping"][k] == control["mapping"][k]
                assert base["mapping"]["input_hash"] != control["mapping"]["input_hash"]
                assert base["mapping"]["visual_hash"] != control["mapping"]["visual_hash"]
                assert (
                    wrong["generated_ids"] == control["generated_ids"]
                    and wrong["raw"] == control["raw"]
                )
                if d in DEF:
                    assert wrong["s"] == control["s"]
                scale = wrong["scale"]
                replies.append(
                    dict(
                        source=d,
                        scale=scale,
                        sample_id=sid,
                        sample_sha256=wrong["image"],
                        consumed_id=ref,
                        consumed_sha256=control["image"],
                        visual_hash=wrong["mapping"]["visual_hash"],
                        consumed_tensor=wrong["mapping"]["input_hash"],
                        label_differs=int(s["gold"] != alternative["gold"]),
                        same_output_as_original=int(base["generated_ids"] == wrong["generated_ids"]),
                    )
                )
            links.extend(replies)
            checks.append(
                dict(
                    source=d,
                    scale=scale,
                    inputs=len(replies),
                    supplied_tensor_verified=len(replies),
                    mismatch=sum(x["label_differs"] for x in replies),
                    answer_changed=sum(not x["same_output_as_original"] for x in replies),
                )
            )
    write(dest / "links.csv", links)
    write(dest / "controls.csv", checks)
    print(checks, flush=True)


if __name__ == "__main__":
    main()
