"""Paired B1 automatic visual questions, their controls and an independent calibration."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import time

import torch

from ivt.route import Arm, Selector
from ivt.model import Host, Prompt
from ivt.spec import BANKS, FREE, SIZES, digest, put, sha, stable
from ivt.timing import Watch

from .stimuli import Cohort

DEFAULTS = ("full",*FREE,"balanced")
ARMS = (Arm("full"), *(Arm(m,d) for m in (*FREE,"balanced","vs_fast","vs_mean",*BANKS)
                       for d in (3,8)), *(Arm("resize",scale=x) for x in SIZES[:-1]))
ARMS = {arm.name:arm for arm in ARMS}


@torch.inference_mode()
def text_only(host,prompt):
    messages = [dict(role="user",content=[dict(type="text",text=prompt)])]
    template = host.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    ins = host.processor(text=[template],return_tensors="pt")
    ids,mask = [ins[k].to(host.device) for k in ("input_ids","attention_mask")]
    assert not torch.any(ids==host.vtoken) and torch.all(mask==1)
    hidden = host.model.get_input_embeddings()(ids)
    pos = torch.arange(ids.size(1),device=host.device)[None,None,:].expand(3,1,-1)
    assert torch.equal(pos,host.model.get_rope_index(ids,attention_mask=mask)[0])
    return Prompt(ids,mask,pos,hidden,hidden[0,:0],(0,0),ids.new_empty(0),0,{},None,[],template)


def selector(methods, device, products, bank_root):
    free = Selector(methods-set(BANKS),device)
    if methods.intersection(BANKS):
        from realbank import RealBankSelector
        assert bank_root is not None
        return RealBankSelector(bank_root,methods.intersection(BANKS),products,delegate=free)
    return free


def pick(router, arm, prompt, key):
    if arm.method in BANKS:
        return router.pick(arm,prompt,("Real-IAD",key.category),camera=key.camera,trace=True)
    return router.pick(arm,prompt,trace=True)


def generate(host,prompt,stim,keep,projection):
    idx = host.options(prompt,stim.labels)
    if stim.kind=="binary":
        assert idx==[9454,2753]
    assert not prompt.ref_n
    generated = host.answer(prompt,keep,projection,limit=stim.limit,check=True)
    result = host.result(prompt,keep,generated,idx,detail=True)
    result["projection"] = projection
    return result


def align(source,request):
    return dict(source=source,native_image=request.native_image,question_id=request.question_id,
                kind=request.kind,variant=request.variant,prompt_hash=digest(request.prompt),
                repeat=request.repeat)


@torch.inference_mode()
def run(args,folder):
    cohort = Cohort()
    names = cohort.select(args.scope,args.index,args.total,categories=args.category)
    group = "calibration" if args.scope=="calibration" else ("control" if args.controls else "original")
    projs = ("last","all") if args.proj=="both" else (args.proj,)
    arms = [ARMS[label] for label in args.arms]
    assert len(set(arms))==len(arms)
    if group!="original":
        assert arms==[Arm("full")] and args.edge==672 and projs==("last",)
    methods = {arm.method for arm in arms}
    assert not args.controls or group=="control"
    assert args.edge==672 or not methods.intersection({"balanced",*BANKS})
    products = sorted({("Real-IAD",cohort.images[key].category) for key in names})
    host = Host()
    router = selector(methods,host.device,products,args.bank)
    watch = Watch()
    initial = watch.read()
    seen = set()
    signatures = {}
    then = time.perf_counter()
    with gzip.open(folder/"answers.jsonl.gz","xt",compresslevel=3) as out:
        for j,name in enumerate(names):
            for stim in cohort.batches[group][name]:
                pic = stim.native_image
                rgb = cohort.load(pic) if pic else None
                key = cohort.images[pic] if pic else None
                for arm in arms:
                    # Re-encode each question and each arm. Only the two projection
                    # implementations share the identical prepared prefix here.
                    p = (host.prepare(rgb,stim.prompt,arm,edge=args.edge,check=True) if pic
                         else text_only(host,stim.prompt))
                    keep,detail = pick(router,arm,p,key)
                    meta = dict(align(name,stim),arm=arm.name,edge=args.edge,trace=detail)
                    for proj in projs:
                        result = generate(host,p,stim,keep,proj)
                        assert result["k"]==arm.count(result["n"])
                        if pic is not None:
                            link = pic,arm.name
                            identity = (result["visual_hash"],result["k"],result["selected_sha"])
                            assert signatures.setdefault(link,identity)==identity
                        ident = (stim.question_id,stim.variant,arm.name,proj)
                        assert ident not in seen
                        seen.add(ident)
                        out.write(stable({**meta,**result})+"\n")
                    del p,keep
            out.flush()
            stat = watch.read()
            print("image",j+1,len(names),"n",len(seen),round(time.perf_counter()-then,2),
                  stat["temp"],stat["power"],flush=True)
    expected = sum(len(cohort.batches[group][k]) for k in names)*len(arms)*len(projs)
    assert len(seen)==expected>0
    put(folder/"summary.json",dict(group=group,scope=args.scope,cohort_sha256=cohort.sha,names=names,
        projections=projs,index=args.index,total=args.total,edge=args.edge,arms=args.arms,
        requests=len(seen),begin=initial,end=watch.read(),seconds=time.perf_counter()-then,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        outputs_sha256=sha(folder/"answers.jsonl.gz")))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope",choices=("quick","rest","design","calibration"),required=True)
    p.add_argument("--controls",action="store_true")
    p.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=["full"])
    p.add_argument("--proj",choices=("both","all","last"),default="both")
    p.add_argument("--edge",type=int,choices=(672,1024),default=672)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--total",type=int,default=1)
    p.add_argument("--category",action="append")
    p.add_argument("--bank",type=Path)
    run(p.parse_args(),Path(os.environ["REAL_OUTPUT"]))
