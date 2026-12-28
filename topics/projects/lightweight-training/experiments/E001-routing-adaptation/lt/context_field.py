"""Z7. Lock the original first training reference for each product and camera."""
from hashlib import sha256
import json

from .score_io import check

SHA="237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281"
PANEL="tune_plus_1536"
CAMERAS=("C1","C2","C3","C4","C5")


def wire_hash(rows):
    h=sha256()
    for row in rows:
        h.update(json.dumps(row,separators=(",",":")).encode()+b"\n")
    return h.hexdigest()


def support_rows(rows):
    """Return 120 actual row objects. The worker must pass the entire ordered training manifest."""
    check(len(rows)==1536 and wire_hash(rows)==SHA,"Z7 requires the exact tune_plus_1536 train panel")
    first={}
    refs={}
    groups={}
    for r in rows:
        product,cam=r["category"],r["camera"]
        cell=product,cam
        check(r["role"]==r["support_role"]=="train" and r["scope"]=="per-camera" and r["seed"]==42
              and cam in CAMERAS and r["group_id"]==r["object_id"] and r["group_id"].startswith(product+"/")
              and r["view_id"].startswith(r["group_id"]+"/") and "_"+cam+"_" in r["view_id"]
              and r["image"].endswith("!"+r["view_id"]+"#"+r["image_sha256"]),"query identity")
        fields=[r[k] for k in ("support_group_ids","support_view_ids","support_sha256s","supports")]
        check(all(len(v)==2 for v in fields),"missing reference")
        check(groups.setdefault(product,tuple(fields[0]))==tuple(fields[0]),"support order by camera")
        for slot,(group,vid,digest,uri) in enumerate(zip(*fields,strict=True)):
            check(group.startswith(product+"/OK/") and vid.startswith(group+"/") and
                  "_OK_"+cam+"_" in vid and len(bytes.fromhex(digest))==32 and
                  uri.endswith("!"+vid+"#"+digest),"reference identity")
            check(refs.setdefault((cell,slot),(group,vid,digest,uri))==(group,vid,digest,uri),
                  "inconsistent support")
        first.setdefault(cell,r)
    check(len(groups)==24 and set(first)=={(p,c) for p in groups for c in CAMERAS},"coverage")
    for i,key in enumerate(("group_id","view_id","image_sha256","image")):
        queries={r[key] for r in rows}
        values={r[i] for r in refs.values()}
        check(len(queries)==1536 and len(values)==(48 if i==0 else 240) and queries.isdisjoint(values),
              "Z7 identity overlap")
    return [first[cell] for cell in sorted(first)]


SELECTED_SHA="3d561d3b9ca16c0d40cf57230d78e3af681929fc3c302a7912b9a1d05d5f3de6"
WHOLE_LOCK="08a452b85b4e9f54bbeb9cdca7003ff1ecfefae65dbee061ae51746e44a4e142"
PLAN="744949e9e26a1c8fb68571e6a9b3459391b977ff4f9aa9563c0299f34eaec035"


def signature(z):
    import torch
    return sha256(z.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def unit(z):
    import torch
    scale=z.double().norm(dim=1,keepdim=True)
    check(z.dtype==torch.bfloat16 and bool((scale>0).all() and scale.isfinite().all()),"invalid z")
    return z.double()/scale


def halves(products,omit):
    labels=sorted(p for p in products if p!=omit)
    check(len(products)==24 and len(set(labels))==len(labels)==23,"need 23 other products")
    return labels[::2],labels[1::2]


def combine(sums,omit):
    """Each input is a five-camera sum. Never form or subtract a grand total."""
    even,odd=halves(sums,omit)
    def side(labels):
        x=sums[labels[0]].clone()
        for p in labels[1:]:
            x+=sums[p]
        return x
    a,b=side(even),side(odd)
    return (a+b)/115.,a/60.,b/55.


def similarity(a,b):
    import torch
    check(a.shape==b.shape and a.ndim==2 and len(a)==256,"expected 16x16 grid")
    def norm(x):
        scale=x.norm(dim=1,keepdim=True)
        check(bool((scale>0).all() and scale.isfinite().all()),"degenerate grid")
        return x/scale
    a,b=norm(a),norm(b)
    idx=torch.arange(256)
    vals={name:(a*b[idx^shift]).sum(1).mean().item()
          for name,shift in (("same",0),("quadrant",136),("within",68))}
    vals["passes"]=vals["same"]>max(0.,vals["quadrant"],vals["within"])
    return vals


def aggregate(sums):
    template,report={},[]
    for p in sorted(sums):
        x,a,b=combine(sums,p)
        template[p]=x.float().contiguous()
        for name,u,v in (("halves",a,b),("excluded",template[p].double(),sums[p]/5.)):
            for center in (False,True):
                features=[z-z.mean(0,keepdim=True) if center else z for z in (u,v)]
                report.append(dict(product=p,comparison=name,centered=center,**similarity(*features)))
    return template,report


def prepare_evidence(d,root,rows):
    from pathlib import Path
    from types import SimpleNamespace
    from .locks import REVISION,REAL,digest
    from .tile_views import TileHost
    def read(path):
        return json.loads(path.read_bytes())
    entry=Path(__file__).resolve().parents[1]/"results/runs"/(d.name+".json")
    r=read(entry)
    check(d.resolve()==(root/"runs"/d.name).resolve() and r["label"]=="Z7-cache" and
          r["status"]=="passed" and r["evidence"][0]["sha256"]==digest(d/"evidence.json"),"unregistered cache job")
    ledger=read(d/"evidence.json")
    for name in ("config.json","preprocess.json","images.jsonl","exit.json","result.json"):
        check(digest(d/name)==ledger[name]["sha256"],"cache evidence drift")
    c,result=read(d/"config.json"),read(d/"result.json")
    check(c["label"]==r["label"] and c["action"]=="prepare" and c["taps"]==[16]
          and c["slots"]==[0] and c["side"]==448 and c["panels"]==[PANEL]
          and c["manifests"]=={str(root/"manifests"/(PANEL+".jsonl")):SHA} and
          c["model_revision"]==REVISION and c["dataset_revision"]==REAL and
          r["config_hash"]==digest(d/"config.json") and r["working_tree_hash"]==c["source_hash"]
          and read(d/"exit.json")["status"]=="passed" and result["complete"] and result["processed"]==120,
          "unexpected preparation job")
    host=TileHost(SimpleNamespace(taps=(16,),side=448,n=256),"WT")
    check(read(d/"preprocess.json")==[host.trace(r) for r in rows],"preprocess or order mismatch")
    records=[json.loads(s) for s in (d/"images.jsonl").read_text().splitlines()]
    for row,item in zip(rows,records,strict=True):
        check(row["view_id"]==item["view_id"] and row["support_view_ids"][:1]==item["support_view_ids"]
              and len(item["supports"])==1,"support record")
    return records,dict(run=d.name,registration=digest(entry),evidence=digest(d/"evidence.json"))


def inputs(root,rows,records=None):
    """Streaming 120 first supports. Preflight reads only whole-cache entries."""
    from . import tile_views as tv
    from .data import load_image
    sums,trace={},[]
    for i,row in enumerate(rows):
        sid,sha=row["support_view_ids"][0],row["support_sha256s"][0]
        image=load_image(row["supports"][0])
        rgb=sha256(tv.LOW.rgb(image).tobytes()).hexdigest()
        p=row["category"]
        entry=dict(product=p,camera=row["camera"],group=row["support_group_ids"][0],
                   query=row["view_id"],support=sid,sha256=sha,rgb=rgb)
        for mode in ("whole","tile") if records is not None else ("whole",):
            key=tv.cache_key(sid,sha,mode)
            ident=tv._ident(key)
            base=root/"cache/vision-448"
            path=(base if mode=="whole" else base/tv.VERSION)/(ident+".pt")
            data=tv._read(path,key,ident)
            z=data["data"]["z"]
            entry[mode+"_key"]=ident
            entry[mode+"_z"]=signature(z)
            if mode=="whole":
                a=unit(z)
            else:
                check(data["native_rgb_sha256"]==data["rgb_sha256"]==rgb and
                      records[i]["supports"]==[entry["tile_z"]],"RGB or registered feature drift")
                d=a-unit(z)
                if p in sums:
                    sums[p]+=d
                else:
                    sums[p]=d
        trace.append(entry)
    check(len({row["rgb"] for row in trace})==len(trace)==120,"RGB uniqueness")
    check(wire_hash({k:v for k,v in t.items() if not k.startswith("tile_")} for t in trace)==WHOLE_LOCK,
          "training support signature drift")
    return sums,trace


def main():
    import argparse
    import os
    import sys
    from pathlib import Path
    import torch
    from .data import load_rows
    from .locks import ROOT,digest
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--run",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and out.resolve().parent==ROOT/"scores"
          and out.name.startswith("context-field-") and not out.exists(),"CPU and new directory required")
    manifest=ROOT/"manifests"/(PANEL+".jsonl")
    check(digest(manifest)==SHA,"training manifest")
    rows=support_rows(load_rows(manifest))
    check(wire_hash(rows)==SELECTED_SHA,"first support rows")
    records,run=(None,None) if args.preflight else prepare_evidence(args.run,ROOT,rows)
    sums,trace=inputs(ROOT,rows,records)
    meta=dict(command=sys.argv,plan=PLAN,manifest=SHA,selected=SELECTED_SHA,source=digest(Path(__file__)),
              inputs=trace,run=run,outputs={})
    out.mkdir()
    if records is not None:
        template,report=aggregate(sums)
        meta.update(stability=report,halves={p:halves(sums,p) for p in template},
                    tensors={p:signature(z) for p,z in template.items()})
        with (out/"x.pt").open("xb") as stream:
            torch.save(dict(template=template,manifest=SHA,selected=SELECTED_SHA),stream)
        meta["outputs"]["x.pt"]=digest(out/"x.pt")
    with (out/"summary.json").open("x") as stream:
        json.dump(meta,stream,indent=2,allow_nan=False)
    print(out,digest(out/"summary.json"),meta["outputs"])


if __name__=="__main__":
    main()
