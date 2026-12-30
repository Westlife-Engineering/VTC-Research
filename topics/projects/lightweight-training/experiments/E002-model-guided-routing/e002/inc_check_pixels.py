"""Independent CPU preprocessing agreement and input trace for an additional cohort."""
import argparse
import json
from pathlib import Path
from collections import Counter
import torch
from transformers import AutoImageProcessor
from .cohort import Sample,read_lines,view_key
from .config import AD_DIR, QWEN_DIR, digest,run_dir
from .images import image_processor,rgb,resized_digest,load
from .runlog import tensor_digest,now,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--cache",type=Path)
    p.add_argument("--support",default="R1",choices=("R1","R2"))
    args=p.parse_args()
    root=run_dir()
    sample=Sample(args.source)
    local=image_processor()
    other=AutoImageProcessor.from_pretrained(AD_DIR,use_fast=True,local_files_only=True)
    rows=[]
    trusted={}
    if args.cache:
        saved=root/"acceptance/inputs.json"
        evidence=json.loads(saved.read_bytes())
        assert evidence["manifest"]==sample.manifest_sha256
        trusted={rec["view"]:rec["pixels"] for rec in evidence["inputs"]}
    for filename in ["items.jsonl","supports.jsonl"]:
        for v in read_lines(sample.data/filename):
            path=sample.data/v["image"]
            name=v["view_id"]
            if args.cache:
                if filename=="supports.jsonl":
                    continue
                src=args.cache/("features" if args.support=="R1" else "features-r2")/"qwen"/(view_key(name)+".pt")
                d=torch.load(src,weights_only=True,map_location="cpu")
                assert trusted[name]==d["pixels_sha256"] and d["image"]==v["image_sha256"]
                assert d["manifest"]==sample.manifest_sha256 and d["support"]==args.support
                assert d["support_view_id"] in trusted
                rows.append(dict(view=name,support=d["support_view_id"],ref_z=d["ref_z"],file=digest(src),pixels=trusted[name]))
                continue
            im=rgb(path)
            assert resized_digest(im)==v["resized_sha256"]
            z1=local(images=[im],return_tensors="pt")
            z2=other(images=[im],return_tensors="pt")
            assert z1.image_grid_thw.tolist()==z2.image_grid_thw.tolist()==[[1,48,48]]
            assert z1.pixel_values.shape==z2.pixel_values.shape==(2304,1176)
            shared,grid=load(path)
            assert torch.equal(shared,z1.pixel_values.bfloat16()) and torch.equal(shared,z2.pixel_values.bfloat16())
            rows.append(dict(view=name,pixels=tensor_digest(shared),max_error=float((z1.pixel_values-z2.pixel_values).abs().max())))
    name="inputs" if not args.cache else f"cache-{args.support}"
    if args.cache:
        assert len(rows)==2*len(sample.pairs)
        assert len({(x["support"],x["ref_z"]) for x in rows})==len({x["support"] for x in rows})
    else:
        assert len(rows)==2*len(sample.pairs)+len(read_lines(sample.data/"supports.jsonl"))
    trace=dict(inputs=rows,manifest=sample.manifest_sha256,time=now(),scorer=digest(__file__),
               processors=[local.__class__.__name__,other.__class__.__name__],
               assets={str(src):digest(src) for src in [AD_DIR/"chat_template.jinja",AD_DIR/"preprocessor_config.json",QWEN_DIR/"preprocessor_config.json"]})
    write_json(root/f"acceptance/{name}.json",trace)
    print(name,len(rows),trace["processors"],max(x.get("max_error",0.) for x in rows))


if __name__=="__main__":
    main()
