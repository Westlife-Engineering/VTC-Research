"""F01L. Freeze both visual baselines on C12 windows. No type codes or masks."""
import numpy as np
from common import OUT, expired, parent_file, read_jsonl, save
from contrast.score import P,NAMES,load
from evidence.verify import load_map
from semanticpair.choice import candidates,gaps
from scorecard import parents,read


def top(d):
    return np.sort(d.astype(float),axis=-1)[...,-2:].mean(-1)


def main():
    c12,m02=parents()[:2]
    prior=read(c12)
    index={v["id"]:v for v in read_jsonl(parent_file(c12,"predictions.jsonl"))}
    assert len(index)==506
    count=n=0
    for p,source in zip(P,prior["sources"],strict=True):
        expired()
        name,side,rows,h,g,names,maps=load_map(source)
        alt=read(m02)["index"][p]["392"]["7B"]
        assert source in parents() and alt in parents()
        key,r,tower,rows7,h7,_,other,_=load(alt)
        assert (key,r,tower)==(p,392,"7B") and key==name and side==r
        assert [v["id"] for v in rows+h]==[v["id"] for v in rows7+h7]
        d={b:maps[:,names.index(f"{b}.raw.eight")] for b in (16,20)}
        d[720]=other[:,NAMES.index("b20")]
        win=np.stack([candidates(z) for z in d[16]])
        ix=np.arange(len(win))[:,None,None]
        entries={"win":win,"ids":np.array([v["id"] for v in rows+h])}
        for b,z in d.items():
            entries[f"b{b}"]=top(z[ix,win])
            entries[f"full{b}"]=top(z)
        for i,u in enumerate(rows+h):
            if u["role"]=="dev":
                v=index.pop(u["id"])
                assert win[i].tolist()==v["win"]
                for b in (16,20):
                    assert gaps(d[b][i],win[i])==v["direct"][str(b)]
                count+=1
            n+=1
        np.savez_compressed(OUT/f"{p}.npz",**entries)
    assert not index and count==506 and n==774
    save("summary.json",dict(inputs=parents(),dev=count,n=n,products=P,definition="top2 mean over 4 cells"))


if __name__=="__main__":
    main()
