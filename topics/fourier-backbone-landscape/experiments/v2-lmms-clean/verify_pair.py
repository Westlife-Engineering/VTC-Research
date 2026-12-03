"""Check native prompt/target alignment and visual traces for a completed arm pair."""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
from summarize import read_run


def check(tags):
    runs = [read_run(tag) for tag in tags]
    items = []
    for run, _ in runs:
        rows = [json.loads(line) for line in Path(run["raw_samples"]).open()]
        items.append({s["doc_id"]:(s["input"],s["target"]) for s in rows})
        assert len(items[-1]) == len(rows)
    assert items[0] == items[1]
    def fingerprint(rows):
        return Counter((r["image"],tuple(r["grid"]),r["original"]) for r in rows)
    assert fingerprint(runs[0][1]) == fingerprint(runs[1][1])
    for run, trace in runs:
        assert run["dtype"]=="torch.bfloat16" and run["attention"]=="sdpa"
        assert run["generate_module"] == ("lmms_eval.models.simple.qwen2_5_vl" if "simple" in run["tag"] else "lmms_eval.models.chat.qwen2_5_vl")
        assert run["checkpoint_gen"]["repetition_penalty"] == 1.05
        for r in trace:
            t,h,w=r["grid"]
            expected=t*(h//2)*(w//2)
            assert expected == r["original"]
            assert (r["actual"] == expected if "w0" in run["tag"] else 0 < r["actual"] < expected)
    assert runs[0][0]["gen_args"] == runs[1][0]["gen_args"]
    return dict(tags=tags,paired_doc_ids=len(items[0]),identical_prompt_target=True,
                paired_map_sha256=hashlib.sha256(json.dumps(sorted(items[0].items()),sort_keys=True).encode()).hexdigest(),
                identical_image_hash_grid_counts=True,unique_pixel_tensors=len(set(r["image"] for r in runs[0][1])),
                reduction_percent=100*(1-runs[1][0]["avg_actual"]/runs[0][0]["avg_actual"]))

if __name__=="__main__":
    print(json.dumps(check(sys.argv[1:]),indent=2))
