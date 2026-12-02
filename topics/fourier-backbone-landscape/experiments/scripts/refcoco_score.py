"""Scoring wrapper for the pinned RefCOCO normalized-xyxy prompt."""
import re
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

NUMBER = r"-?\d+(?:\.\d+)?"
BOX = re.compile(r"\[\s*" + r"\s*,\s*".join([NUMBER]*4) + r"\s*\]")

def score(raw, gt, scorer):
    assert 0 <= gt[0] < gt[2] <= 1 and 0 <= gt[1] < gt[3] <= 1
    box = scorer.parse_float_sequence_within(raw)
    if not BOX.search(raw):
        reason = "parse_failure"
    elif any(v<0 or v>1 for v in box):
        reason = "out_of_bounds"
    elif box[2]<=box[0] or box[3]<=box[1]:
        reason = "degenerate"
    else:
        reason = "valid"
    iou = scorer.compute_iou(gt,box) if reason=="valid" else 0.0
    return dict(status=reason,pred_box=box,iou=iou,acc05=int(iou>=0.5))

if __name__ == "__main__":
    path, = Path("src").glob("lmms-eval-*/lmms_eval/tasks/refcoco/utils_rec.py")
    spec = spec_from_file_location("refcoco",path)
    scorer = module_from_spec(spec)
    spec.loader.exec_module(scorer)
    gt = [0.,0.,1.,1.]
    cases = [("no box","parse_failure",0),("[0,0,0,0]","degenerate",0),
             ("[1,0,0,1]","degenerate",0),("[386,0,532,97]","out_of_bounds",0),
             ('{"bbox":[0,0,1,1]}',"valid",1),("[0,0,0.5,1]","valid",0.5)]
    for raw,status,iou in cases:
        result = score(raw,gt,scorer)
        assert (result["status"],result["iou"],result["acc05"]) == (status,iou,int(iou>=0.5))
    results = json.loads(Path("logs/smoke-20261203-005730/summary.json").read_text())
    for r in results:
        result = score(r["raw"],r["gt"],scorer)
        assert result["iou"] == r["iou"] and result["pred_box"] == r["pred_box"]
        print(r["arm"],result)
    print("passed", len(cases), "fixtures and", len(results), "saved predictions")
