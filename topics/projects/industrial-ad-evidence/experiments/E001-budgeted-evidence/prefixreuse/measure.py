"""MI01. Pilot panel, native MF01 batch controls, independent and shared B1."""
import json
import sys
import time
import torch
from PIL import Image
from common import OUT,parent_file,read_jsonl,save,expired
from engine import Engine,tensor_hash
from multitask.panel import panel,rgb
from multitask.vqa import Answer,template
from multitask.read import prepare,variants,SIDE
from multitask.precision import recover
from scorecard import parents,read
from prefixreuse.kvcore import confirm,prefill,footprint,fingerprint,serial,timed

ARMS=("full","local","global")


def query(e,row):
    im=rgb(row).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
    p=e.prepare(im,SIDE)
    if not torch.isfinite(p["visual"]).all():
        p=e.prepare(im,SIDE,taps=(16,))
        p["repair"]=recover(e,p)
    return p["visual"]


def short(p,n,val):
    return {a:(v,ix) for a,v,ix in variants(p["visual"],n["visual"],val) if a in ARMS}


def delta(u,v,ids):
    x=(u-v).abs()
    return dict(identical=torch.equal(u,v),peak=float(x.max()),mean=float(x.mean()),
                letter=float(x[ids].max()),top=int(u.argmax())==int(v.argmax()))


def run_serial(reader,ts,stub,name,v,ix,rev,reuse,check):
    setup=0.
    layers=None
    stats=None
    e=reader.e
    if reuse:
        torch.cuda.reset_peak_memory_stats()
        floor=torch.cuda.memory_allocated()
        layers,setup=timed(prefill,e,stub,v,ix)
        stats=footprint(layers)
        assert stats["layers"]==len(e.lm.layers)==36
        assert stats["shape"][0]==1 and stats["shape"][2]==stub["prefix"]+len(ix)
        stats.update(floor=floor,allocated=torch.cuda.memory_allocated()-floor,peak=torch.cuda.max_memory_allocated(),
                     digest=fingerprint(layers))
    result=[None]*len(ts)
    for i in (reversed(range(len(ts))) if rev else range(len(ts))):
        out,z,clock=serial(reader,ts[i],v,ix,layers)
        if check and not reuse:
            baseline=reader.run(None,[ts[i]],v,ix,name)[0]
            assert baseline==out
        result[i]=dict(answer=out,digest=tensor_hash(z),clock=clock,z=z)
    if reuse:
        assert fingerprint(layers)==stats["digest"]
    return dict(prefix_ms=setup,kv=stats,requests=result)


def perform(reader,row,old,rev,idx,check):
    expired()
    e=reader.e
    assert row["id"]==old["id"] and old["questions"]==[q["id"] for q in row["questions"]]
    assert old["image"]==row["sha256"] and old["normal"]==row["reference_sha256"]
    if (idx+rev)%2==0:
        quick,qms=timed(query,e,row)
    (im,p,n,val),prep=timed(prepare,e,row)
    if (idx+rev)%2:
        quick,qms=timed(query,e,row)
    assert torch.equal(quick,p["visual"])
    del quick
    assert tensor_hash(p["visual"])==old["visual"] and tensor_hash(n["visual"])==old["refvis"]
    assert val.tolist()==old["values"]
    selected,sel=timed(short,p,n,val)
    stub,init=timed(template,e,p,im,"")
    templates=[timed(template,e,p,im,q["prompt"]) for q in row["questions"]]
    ts,build=map(list,zip(*templates,strict=True))
    assert [t["template"] for t in ts]==old["template"] and [t["text"] for t in ts]==old["text"]
    if check:
        for q,t in zip(row["questions"],ts,strict=True):
            fresh=template(e,p,im,q["prompt"],True)
            assert torch.equal(t["ids"],fresh["ids"])
    record=dict(id=old["id"],image=old["image"],qids=old["questions"],arm={},rev=rev,
                query_ms=qms,prepare_ms=prep,selector_ms=sel,stub_ms=init,template_ms=build,
                query_repair=p["repair"],normal_repair=n["repair"])
    for a in (reversed(ARMS) if rev else ARMS):
        v,ix=selected[a]
        prior=old["arms"][a]
        assert ix.tolist()==prior["selected"] and tensor_hash(v)==prior["content"]
        info=[confirm(e,stub,t,v,ix) for t in ts]
        outputs={}
        modes=("batch","standalone","reuse")
        for mode in (reversed(modes) if (idx+rev)%2 else modes):
            if mode=="batch":
                torch.cuda.reset_peak_memory_stats()
                base,clock=timed(reader.run,p,ts,v,ix,a)
                assert base==prior["answers"]
                outputs["batch"]=dict(ms=clock,peak=torch.cuda.max_memory_allocated())
            else:
                outputs[mode]=run_serial(reader,ts,stub,a,v,ix,rev,mode=="reuse",check)
        diffs=[]
        for left,right in zip(outputs["standalone"]["requests"],outputs["reuse"]["requests"],strict=True):
            diffs.append(delta(left.pop("z"),right.pop("z"),reader.ids))
        record["arm"][a]=dict(**outputs,diff=diffs,info=info)
    return record


def same(x,y):
    for a in ARMS:
        l,r=x["arm"][a],y["arm"][a]
        assert l["info"]==r["info"] and l["diff"]==r["diff"]
        assert l["reuse"]["kv"]["digest"]==r["reuse"]["kv"]["digest"]
        for key in ("standalone","reuse"):
            for b,c in zip(l[key]["requests"],r[key]["requests"],strict=True):
                assert b["answer"]==c["answer"] and b["digest"]==c["digest"]


@torch.inference_mode()
def main():
    job,base=parents()[:2]
    cfg=read(base)
    probe="probe" in sys.argv
    assert cfg["model"]=="3B" and cfg["panel"]==job and cfg["part"]=="pilot"
    cohort=panel(job,"pilot")
    gold=read_jsonl(parent_file(base,"answers.jsonl"))
    assert len(gold)==len(cohort)==24 and sum(len(r["questions"]) for r in cohort)==119
    start=time.monotonic()
    reader=Answer(Engine())
    torch.cuda.synchronize()
    load=time.monotonic()-start
    assert cfg["lock"]==reader.e.lock and cfg["tokens"]==reader.ids
    warm=perform(reader,cohort[0],gold[0],0,0,True)
    warm_s=time.monotonic()-start-load
    index=list(range(1 if probe else 24))
    plans=[]
    first={}
    with (OUT/"events.jsonl").open("x") as f:
        for rev in (0,1):
            for i in index[::1-2*rev]:
                item=perform(reader,cohort[i],gold[i],rev,i,False)
                if i==0:
                    same(warm,item)
                if rev:
                    same(first[i],item)
                else:
                    first[i]=item
                print(json.dumps(item,allow_nan=False),file=f,flush=True)
                plans.append([rev,i])
                print(rev,i,round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(panel=job,base=base,arms=ARMS,probe=probe,items=len(index),tokens=reader.ids,
            questions=sum(len(cohort[i]["questions"]) for i in index),plans=plans,passes=2,
            load_s=load,warm_s=warm_s,cap=8,model="3B"))


if __name__=="__main__":
    main()
