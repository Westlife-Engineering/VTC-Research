"""OV00. Replay the OS01 score bank, including the seven unrelated candidate pairs, before seeing answers."""
from semanticbudget.assets import Clip,digest,ENV
from collections import Counter
import numpy as np
import torch

from common import expired,save,parent_file,read_jsonl,sha
from handbook.panel import CHAPTERS,retrieve
from leanlayout.rules import MODES,select
from locofields.freeze import dump
from scorecard import parents,read,table
from semanticbudget.layout import TRIALS,MASKS,N


@torch.inference_mode()
def main():
    ids = parents()
    q,_,_ = retrieve(ids[0])
    h = read(ids[2])
    e = Clip(ids[1])
    assert h["inputs"][:2]==ids[:2] and h["text"]==e.text_hash and h["freeze"]==e.freeze
    records = read_jsonl(parent_file(ids[2],"routes.jsonl"))
    details = []
    errors = []
    for r,d in zip(q,records,strict=True):
        expired()
        assert r["ticket"]==d["ticket"] and r["sha256"]==d["digest"]
        j = list(CHAPTERS).index(r["category"])
        _,pix,x,_ = e.picture(r)
        assert digest(pix)==d["pixels"] and digest(x[1:])==d["features"]
        out = e.last.mix(TRIALS)
        score = (out@e.delta.flatten(0,1).T).view(len(out),3,8).cpu().numpy()
        err = abs(score[:,:,j]-np.array(d["trials"])).max()
        errors.append(float(err))
        assert err<1e-6
        details.append(dict(ticket=d["ticket"],digest=d["digest"],category=d["category"],split=d["split"],
                 features=d["features"],pixels=d["pixels"],image=d["image"],full=d["gap"][0],
                 candidate=score[75:,2,j].tolist(),title=score[75:,0,j].tolist(),
                 wrong=score[75:,2,(j+1)%8].tolist()))
    plans = select(details)
    table_rows = []
    for split in ("pilot","rest","all"):
        for m in MODES:
            rows = [(a,b) for a,b in zip(details,plans) if split in ("all",a["split"])]
            ii = np.array([r["layouts"][m] for _,r in rows])
            fav,opp = np.stack([np.array(d["candidate"])[p["layouts"][m]] for d,p in rows]).T
            delta = fav-opp
            a,b = MASKS[ii[:,0]],MASKS[ii[:,1]]
            table_rows.append(dict(split=split,policy=m,n=len(rows),same_sign=(fav*opp>0).sum(),
                    positive=(fav>opp).sum(),shift=delta.mean(),abs_shift=np.abs(delta).mean(),
                    crossing=((fav>0)&(opp<0)).sum(),change=(a!=b).sum(1).mean(),
                    fine_shared=((a==2)&(b==2)).sum(1).mean(),strict_controls=sum(u["strict"] for _,u in rows)))
    table("summary.csv",table_rows)
    save("summary.json",dict(inputs=ids,n=len(plans),replay_error=max(errors),masks=sha(MASKS.tobytes()),
            text=e.text_hash,env=ENV,modes=MODES,plans=dump("plans",plans),details=dump("details",details)))


if __name__=="__main__":
    main()
