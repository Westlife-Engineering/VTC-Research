"""PZ01. The receiver must use its own text, direction and labels, seeing only four scalars."""
import json
import sys
import time
from claimkey.native import build,source,endpoint,last,loadaxis,checked
import torch
from claimkey.axis import inject,opposite
from common import OUT,expired,save,sha
from latejoin.core import distance
from scorecard import parents,read


CONFIGS=(("local","full","pc","pc",False),("local","full","cue","cue",False),
         ("local","full","cue","cue",True),("local","full","random","random",False),
         ("local","full","logit","cue",False),("local","mean","cue","cue",False),
         ("other","full","pc","pc",False),("other","full","cue","cue",False),
         ("other","full","cue","cue",True),("other","full","logit","cue",False),
         ("other","mean","cue","cue",False))
def key(which,width,signal,decoder,swap):
    assert decoder==("cue" if signal=="logit" else signal)
    return ".".join((which,width,signal))+(".swap" if swap else "")


@torch.inference_mode()
def main():
    model=sys.argv[1]
    ids=parents()
    local,remote=ids[7:9]
    assert read(local)["inputs"][:7]==ids[:7]
    assert read(remote)["inputs"][0]==ids[0] and read(remote)["part"]=="rest"
    assert read(local)["model"]==model and {model,read(remote)["model"]}=={"7B","LLaVA7"}
    sent={"local":checked(local,"keys.jsonl"),"other":checked(remote,"keys.jsonl")}
    assert len(sent["local"])==len(sent["other"])==105
    axes=loadaxis(ids[6])
    path=OUT/"claims.jsonl"
    tic=time.monotonic()
    with path.open("x") as f:
        for i,(e,rd,run,d,rs,raw,slots,baseline) in enumerate(source(ids,"rest")):
            expired()
            assert all(sent[k][i]["uid"]==d["uid"] for k in sent)
            # A single prefix/blank suffix is shared across the two images. Validate against PS03
            # using the first photograph. It is never in the readout context for these patches.
            pre,w,tail,pos,banks,geo=build(e,rd,d,rs[0],raw["cases"][0],slots,i<2)
            no,blind=endpoint(tail,pos,banks,pre,w,"none",run)
            control=last(run,banks,tail,pos,pre,blind)
            payload=[]
            for j in range(2):
                arms={"none":no,"last":control}
                checks={t:distance(v,baseline["cases"][j]["arms"]["none"]) for t,v in arms.items()}
                assert all(x["max_error"]<.25 for x in checks.values())
                for params in CONFIGS:
                    which,width,signal,decoder,swap=params
                    record=sent[which][i]["cases"][j]
                    assert record["image"]==d["digests"][j]
                    code=torch.tensor(record["records"][width][signal],dtype=torch.float32)
                    assert code.shape==(2,4) and torch.equal(code.half().float(),code)
                    if swap:
                        code=opposite(code,d["views"])
                    delta=code[:,:,None]*axes[decoder]
                    output=last(run,banks,tail,pos,pre,inject(blind,delta,geo))
                    arms[key(*params)]=output
                payload.append(dict(image=d["digests"][j],arms=arms,checks=checks))
            print(json.dumps(dict(uid=d["uid"],cases=payload),separators=(",",":"),allow_nan=False),file=f,flush=True)
            del blind,banks
            if i%10==0:
                print(i+1,d["task"],round(time.monotonic()-tic,2),checks,flush=True)
    save("summary.json",dict(inputs=ids,model=model,n=i+1,tokens=read(ids[1])["tokens"],
        digest=sha(path.read_bytes()),arms=list(arms),peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))


if __name__=="__main__":
    main()
