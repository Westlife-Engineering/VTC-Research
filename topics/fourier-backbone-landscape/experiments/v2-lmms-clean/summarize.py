"""Summarize native artifacts and observed visual outputs; no inference or rescoring."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

logs = Path("/root/autodl-tmp/vtc-lmms-clean/logs")
def read_run(tag):
    folder = logs / tag
    result_file, = (folder / "results").rglob("*_results.json")
    sample_file, = (folder / "results").rglob("*_samples_*.jsonl")
    result = json.loads(result_file.read_text())
    task, = result["results"]
    trace = [json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()]
    rows = [s for s in trace if "image" in s]
    unique = {s["image"]: s for s in rows}
    samples = [json.loads(s) for s in sample_file.open()]
    assert len(rows) == len(samples) and len({s["doc_id"] for s in samples}) == len(rows)
    official = {k:v for k,v in result["results"][task].items() if isinstance(v,(float,int))}
    scores = {k:v for k,v in official.items() if "stderr" not in k}
    a = trace[0]
    cfg = result.get("configs",{}).get(task,{})
    return dict(tag=tag,task=task,questions=len(rows),unique_input_tensors=len(unique),
                official_raw=scores,
                avg_original=mean(s["original"] for s in unique.values()),
                avg_actual=mean(s["actual"] for s in unique.values()),
                question_weighted_actual=mean(s["actual"] for s in rows),
                peak_allocated_bytes=trace[-1]["peak_bytes"],
                cli_seconds=int((folder/"end").read_text())-int((folder/"start").read_text()),
                command=(folder/"command.txt").read_text(),raw_results=str(result_file),
                raw_samples=str(sample_file),trace=str(folder/"trace.jsonl"),
                adapter=a["adapter"],generate_module=a["generate_module"],dtype=a["dtype"],
                attention=a["attention"],image_processor=a["processor"],gen_args=trace[1]["generate_args"],
                checkpoint_gen=a["generation_config"],task_gen=cfg.get("generation_kwargs"),
                split=cfg.get("test_split"),task_prompt=cfg.get("lmms_eval_specific_kwargs")), rows

if __name__ == "__main__":
    table=[]
    for tag in sys.argv[1:]:
        row,images=read_run(tag)
        if len(table)%2==0: previous=images
        else:
            def keys(items): return Counter((s["image"],tuple(s["grid"]),s["original"]) for s in items)
            assert keys(previous)==keys(images), "W0/W1 inputs differ"
        table.append(row)
    print(json.dumps(table,ensure_ascii=False,indent=2))
