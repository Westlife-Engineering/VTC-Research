"""C14a. Check image and bank identity, freeze coordinates, score and output separately."""
import json
import numpy as np
from common import OUT,save,expired,parent_file,read_jsonl,sha
from scorecard import parents,read
from peakspace.peaks import select
from smalltower.score import load,TAPS
from phasegrid.score import split
from evidence.verify import groups,load_map
from semanticpair.dino_box import SIDES,NAMES,SIZE,solve,points,common_menu,paired
from semanticpair.score_box import P


def maps(curve,h01,p):
    name,side,rows,h,g,channels,features=load_map(h01)
    assert (name,side)==(p,392)
    ids=[r["id"] for r in rows+h]
    refs=groups(p)[3]
    assert g["nfit"]==16
    result={"Q392":features[:,channels.index("20.raw.eight")].reshape(len(ids),14,14)}
    for name in NAMES[1:]:
        side=int(name[1:])
        run=curve["index"][p][str(side)]
        cfg=read(run,"design.json")
        assert cfg["ids"]==ids and cfg["refs"]==[q["id"] for q in refs]
        d=load(run,"half",side)[:,TAPS.index(12),cfg["support"].index("global")]
        x=split(d,side)
        result[name]=x.reshape(len(ids),side//14,side//14)
    return rows,result


def main():
    ds,source,area=parents()[:3]
    curve=read(ds)
    reference={(v["id"],v["s"]):v["coords"] for v in read_jsonl(parent_file(area,"predictions.jsonl"))
               if v["s"] in SIDES}
    n=0
    limits={}
    with (OUT/"predictions.jsonl").open("x") as f:
        for p,h01 in zip(P,read(source)["sources"],strict=True):
            expired()
            rows,data=maps(curve,h01,p)
            peaks={name:select(x.reshape(len(x),-1),len(x[0]),"far32") for name,x in data.items()}
            limits[p]={name:float(r.score[:16].max()) for name,r in peaks.items()}
            for i,row in enumerate(rows[16:],16):
                assert row["role"]=="dev"
                uid=row["id"]
                pt={}
                scores={}
                record={}
                for name,x in data.items():
                    pair=peaks[name]
                    assert np.array_equal(paired(x[i]),pair.positions[i])
                    pt[name]=points(pair.positions[i],len(x[i]))
                    scores[name]=dict(positions=pair.positions[i].tolist(),score=float(pair.score[i]),
                        threshold=limits[p][name],alert=int(pair.score[i]>limits[p][name]),
                        shape=len(x[i]),points=pt[name].tolist(),sha=sha(x[i].tobytes()))
                for s in SIDES:
                    menu=common_menu(pt,s)
                    assert menu.shape==(18,4)
                    result={name:solve(x[i],pt[name],s,menu) for name,x in data.items()}
                    if s!=46:
                        old=reference.pop((uid,s))
                        for k in ("AD","AT","AS","QS"):
                            assert result["Q392"]["rect"][k]==old[k]
                    for v in result.values():
                        b=np.array(list(v["rect"].values()))
                        assert b.min()>=0 and b.max()<=SIZE and np.all(np.prod(b[:,2:]-b[:,:2],1)==s*s)
                    record[s]=result
                print(json.dumps(dict(product=p,id=uid,maps=scores,arms=record),allow_nan=False),file=f)
                n+=1
            print(p,n,flush=True)
    assert n==506 and not reference
    save("summary.json",dict(parents=parents(),n=n,sides=SIDES,names=NAMES,cuts=limits,
        score="far32; alert iff strictly above maximum of 16 trainfit normals",arms=list(result["Q392"]["rect"]),
        note="Complete query maps only. No suffix reconstructed from a truncated bank."))
if __name__=="__main__":
    main()
