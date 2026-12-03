"""Join actual visual outputs to dataset image IDs using the pinned Chat request order."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
import pyarrow.parquet as pq
from summarize import read_run

def by_source(tag):
    run,trace=read_run(tag)
    assert run["generate_module"]=="lmms_eval.models.chat.qwen2_5_vl"
    docs=[json.loads(line) for line in Path(run["raw_samples"]).open()]
    docs.sort(key=lambda s:s["doc_id"])
    assert [x["doc_id"] for x in docs]==list(range(len(docs)))
    if run["task"]=="mme":
        def get_id(s):
            m=next(v for k,v in s.items() if k.startswith("mme_") and isinstance(v,dict))
            return (m["category"],m["question_id"])
    else:
        files=sorted(Path("/root/autodl-tmp/vtc-lmms-clean/datasets/lmms-lab/textvqa/data").glob("validation-*.parquet"))
        data=[row for f in files for row in pq.read_table(f,columns=["image_id","question_id"]).to_pylist()]
        assert len(data)==len(docs)
        def get_id(s):
            row=data[s["doc_id"]]
            assert row["question_id"]==s["submission"]["question_id"]
            return row["image_id"]
    # Native tracker saves arguments[0] as 'input'. For one gen-kwargs group the
    # Chat Collator stable-sorts by (arguments[0], arguments[0]), batch size 1.
    by_id=defaultdict(set)
    for doc,image in zip(sorted(docs,key=lambda s:s["input"]),trace,strict=True):
        by_id[get_id(doc)].add((image["image"],image["original"],image["actual"]))
    bad=sum(len(v)!=1 for v in by_id.values())
    if bad:
        raise ValueError(f"{tag}: {bad} image IDs mapped to inconsistent visual traces")
    measurements=[next(iter(v)) for v in by_id.values()]
    return dict(tag=tag,source_images=len(by_id),unique_processed_images=run["unique_input_tensors"],
                mean_original=mean(x[1] for x in measurements),mean_actual=mean(x[2] for x in measurements))

if __name__=="__main__":
    print(json.dumps([by_source(t) for t in sys.argv[1:]],indent=2))
