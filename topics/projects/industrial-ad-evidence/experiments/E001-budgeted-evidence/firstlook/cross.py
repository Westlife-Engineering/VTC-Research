"""OD03. Cross writer and receiver instructions at a fixed span with identical surface tokens."""
import json
import sys
import time

import torch

from attentionqa.mass import representation
from common import OUT,expired,save,parent_file,read_jsonl
from dialogue.cache import contexts,decode,write
from dialogue.parts import patch
from firstlook.read import MODES,METHODS,scenario,prompts,make_chat,setup,images,panel,load_rgb,recover,check_native
from prefixreuse.kvcore import fingerprint
from scorecard import parents,read

STATES = ("blind","evict")


def verify(old,h,model,domain,shard,reverse,base):
    assert old["model"]==model and old["domain"]==domain and old["shard"]==shard
    assert old.get("reversed",False)==reverse and old["base"]==base
    assert old["methods"]==list(METHODS) and old["cues"]==h


@torch.inference_mode()
def main():
    model,domain,shard = sys.argv[1:]
    ids = parents()
    pos = 2 if model=="7B" else 1
    base = ids[pos]
    refs = ids[pos+1:pos+3]
    idx,stride = (0,1) if shard=="all" else (int(shard),2)
    jobs = (images(ids[0]) if domain=="fruit" else panel(ids[0]))[idx::stride]
    prev = read_jsonl(parent_file(base,"read.jsonl"))[idx::stride]
    anchors = [read_jsonl(parent_file(ref,"questions.jsonl")) for ref in refs]
    qs,words = scenario(domain)
    e,rd = setup(model,ids,words)
    definitions = [prompts(e.tokenizer,domain,j) for j in (False,True)]
    for j,(k,cue) in enumerate(zip(refs,definitions,strict=True)):
        verify(read(k),cue,model,domain,shard,bool(j),base)
    controls = {}
    prefix = None
    locations = {}
    count = 0
    begin = time.monotonic()
    with (OUT/"cross.jsonl").open("x") as file:
        for i,(r,b,first,last) in enumerate(zip(jobs,prev,*anchors,strict=True)):
            expired()
            assert r["ticket"]==b["ticket"]==first["ticket"]==last["ticket"]
            p = e.prepare(load_rgb(r),392,taps=(16,),prompt=definitions[0]["attend"]["text"])
            recover(e,p)
            vis = check_native(domain,p,b)
            assert vis==first["visual"]==last["visual"]
            if not i:
                plans = [{k:make_chat(e,p,pr,qs) for k,pr in d.items()} for d in definitions]
            ctx = contexts(e,plans[0]["attend"][0],*representation(p["visual"],"full"))
            head = plans[0]["attend"][0]["prefix"]
            # Causality guard. Within a batch schedule, image bytes must not alter pre-image KV.
            hashes = tuple(fingerprint(tuple(tuple(x[:,:,:head] for x in layer) for layer in mem)) for mem in ctx)
            if prefix is None:
                prefix = hashes
            assert prefix==hashes
            x = []
            for j,(chats,parent) in enumerate(zip(plans,(first,last),strict=True)):
                h = {k:write(e,ctx,c) for k,(t,c,loc) in chats.items()}
                t,c,loc = chats["attend"]
                u,d,other = chats["ignore"]
                assert c["tail"]==d["tail"] and c["start"]==d["start"] and loc==other
                at = loc["target"]
                assert len(at)==8 and locations.setdefault(str(j),at)==at
                cue = definitions[j]
                a,b_ = (v["ids"] for v in cue.values())
                assert all(a[k]==b_[k] for k in cue["attend"]["loc"]["target"])
                by = {}
                for receiver in MODES:
                    record = {}
                    for sender in MODES:
                        for tag in STATES:
                            key = sender+"."+tag
                            old = "blind" if tag=="blind" else "target"
                            z = patch(h[receiver]["blind"],h[sender][tag],at)
                            if receiver==sender:
                                ref = parent["answers"][receiver][old]
                                if not i:
                                    assert decode(rd,chats[receiver][1],z)==ref
                                    count += 1
                                record[key] = ref
                            else:
                                control = f"{j}.{receiver}.{key}"
                                if tag=="blind" and control in controls:
                                    rec = controls[control]
                                else:
                                    rec = decode(rd,chats[receiver][1],z)
                                    count += 1
                                    if tag=="blind":
                                        controls[control] = rec
                                record[key] = rec
                            del z
                    by[receiver] = record
                x.append(by)
                del h
            row = dict(ticket=r["ticket"],image=r["sha256"],orders=x)
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=file,flush=True)
            if not i%3:
                print(i+1,len(jobs),count,round(time.monotonic()-begin,2))
    assert count==8+4+4*len(jobs)
    save("summary.json",dict(inputs=ids,model=model,n=len(jobs),domain=domain,shard=shard,ids=refs,
         locations=locations,prefixes=prefix,header=head,calls=count,cap=10,tokens=rd.ids,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
