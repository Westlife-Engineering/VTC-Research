"""D107. Matched two-peak topology, early continuation, and threshold-only changes."""
from __future__ import annotations
from collections import defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np

import action_matrix as am
import compact_fields as cf
import detector_score as ds
import paired as p
import rank_exit as rx
import spatial_peaks as sp
import study as st
from tables import output, render

AP = "AP192"
FIRST = ("d16","adjacent","nonadjacent")
JOINT = tuple(x+"_AP192_and" for x in FIRST)
PRIOR = ("d16",AP,am.P,am.M,JOINT[0])
METHODS = FIRST+(AP,am.P,am.M)+JOINT
NEW = (FIRST[1], FIRST[2], JOINT[1], JOINT[2])
PAIRS = [(a,b) for a in NEW for b in PRIOR]+[(FIRST[1],FIRST[2]),(JOINT[1],JOINT[2]),
          (JOINT[1],FIRST[1]),(JOINT[2],FIRST[2])]
OUT = ("quality","pairs","bounds","products","omitted","cuts","random","draws")
REPS = 199


def config(name="D107"):
    return dict(name=name,kind="analysis",program="spatial_review.py",decision="records/D107.md",
            parents=["D95","D96","D102a","D101f"],samples=["A","calibration","support","latency_A"],
            pred=[],code=["spatial_peaks.py","test_spatial_peaks.py","test_spatial_review.py",
                "action_matrix.py","compact_fields.py","paired.py","tables.py","detector_score.py",
                "rank_exit.py","handoff_band.py","SPATIAL_PEAKS.md"],
            outputs=[t+".csv" for t in OUT]+["summary.json","alarms.npz"],
            methods=list(METHODS),primary=JOINT[1],seed=p.SEED,resamples=p.REPS,
            pairs=[list(q) for q in PAIRS],controls=REPS,reserve_bytes=150_000_000)


def boundary(x,y,n,both):
    """Simple raw thresholds for all topology replicates including the original graph.

    x is [sample, replicate]. y is the AP192 reading. Calibration rows first.
    """
    assert x.ndim==2 and x.shape[1]>0 and y.shape==(len(x),) and 0<n<len(x)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    a,b=np.sort(x[:n],axis=0),np.sort(y[:n])
    k=n-1-n//20
    if both:
        # Compute ranks independently of the weighted bootstrap implementation.
        yr=b.searchsorted(y[:n],side="left")
        xr=np.column_stack([a[:,j].searchsorted(v,side="left") for j,v in enumerate(x[:n].T)])
        q=np.sort(np.minimum(xr,yr[:,None]),axis=0)[k]
    else:
        q=np.full(x.shape[1],k,int)
    assert ((q>=0)&(q<n)).all()
    tx,ty=a[q,np.arange(len(q))],b[q]
    for fixed in (False,True):
        first=tx[:1] if fixed else tx
        other=ty[:1] if fixed else ty
        call=x>first
        alarm=call & (y[:,None]>other) if both else call
        assert (alarm[:n].sum(0)<=n//20).all()
        if fixed:
            assert (alarm<=alarm[:,:1]).all() and (call<=call[:,:1]).all()
        yield fixed,q,tx,ty,alarm,call if both else np.zeros_like(call)


def tally(alarms,calls,tiny,y,timed):
    assert alarms.shape==calls.shape and alarms.dtype==calls.dtype==bool
    assert y.shape==tiny.shape==timed.shape==(len(alarms),)
    assert (tiny<=y).all()
    return np.stack([alarms[tiny].sum(0),alarms[y].sum(0),alarms[~y].sum(0),
                     calls.sum(0),calls[timed].sum(0)],axis=-1)


def detail(meta,mask,x,top,own,fixed,ref,call,prev,kept):
    assert (fixed<=ref).all() and (x<=prev).all()
    result=dict(meta,n=int(mask.sum()))
    for k,v in dict(original=ref,changed=x<prev,top=top,changeable=ref&(x<prev),
                    protected=ref&top,removed=ref&~fixed,fixed=fixed,own=own,
                    cal_down=fixed&~own,cal_up=own&~fixed,restored=ref&~fixed&own,
                    new_alarm=~ref&own,dropped=ref&~own,calls=call,original_calls=kept).items():
        result[k]=int((v&mask).sum())
    assert result["changeable"]+result["protected"]<=result["original"]
    assert result["removed"]<=result["changeable"]
    assert result["original"]-result["removed"]==result["fixed"]
    assert result["fixed"]-result["cal_down"]+result["cal_up"]==result["own"]
    assert result["original"]+result["new_alarm"]-result["dropped"]==result["own"]
    return result


def ablation(d,b,field,v,peaks,n,tiny,y,timed,checks,tables):
    mats=np.column_stack([peaks[x] for x in FIRST]+[peaks["random"]])
    assert (mats<=mats[:,0:1]).all() and np.array_equal(field,mats[:,0])
    bydraw={}
    for both,names in ((False,FIRST),(True,JOINT)):
        experiments=list(boundary(mats,v,n,both))
        assert [s[0] for s in experiments]==[False,True]
        _,q,tx,ty,own,call=experiments[0]
        fixed=experiments[1][4]
        for is_fixed,_,_,_,z,r in experiments:
            bydraw[both,is_fixed]=tally(z[n:],r[n:],tiny,y,timed)
        for j,a in enumerate(names):
            assert np.array_equal(own[n:,j],checks[a][0])
            assert np.array_equal(call[n:,j],checks[a][1])
            meta=dict(dataset=d,product=b,arm=a)
            tables["cuts"].append(dict(**meta,n=n,q=int(q[j]),first_cut=tx[j],second_cut=ty[j] if both else None,
                first_ties=int((mats[:n,j]==tx[j]).sum()),
                second_ties=int((v[:n]==ty[j]).sum()) if both else None,
                over_cal=int(own[:n,j].sum()),fixed_cal=int(fixed[:n,j].sum())))
            if j==0:
                continue
            for key,m in (("tiny",tiny),("anomaly",y),("normal",~y),("all",np.ones_like(y)),("timed",timed)):
                tables["products"].append(detail(dict(**meta,size=key),m,mats[n:,j],
                    peaks["top_"+FIRST[j]][n:],own[n:,j],fixed[n:,j],own[n:,0],call[n:,j],field[n:],call[n:,0]))
    return bydraw


def bootstrap(query,cal,x,y,tiny,rng):
    """Independent query and calibration group draws shared across all arms."""
    w=p.weights(query,rng[0])[0][:p.BASE]
    wc=p.weights(cal,rng[1])[0][:p.BASE]
    masks=(tiny,y,~y)
    den=np.column_stack([w[:,m].sum(1) for m in masks])
    ok=(den[:,1]>0)&(den[:,2]>0)
    n=len(cal)
    anc={}
    def attach(a,z,auc,call):
        assert np.array_equal(np.isfinite(auc),ok) and z.shape==call.shape==w.shape
        num=np.column_stack([(z[:,m]*w[:,m]).sum(1) for m in masks])
        anc[a]=(z[0].copy(),call[0].copy(),np.column_stack([num,np.nan_to_num(auc)]),
                np.column_stack([den,ok]))
    ar=rx.ranks(x[AP][:n],x[AP][n:],wc)
    for a in (*FIRST,AP,am.P,am.M):
        v=x[a]
        line=p.thresholds(v[:n],wc)
        assert line[0]==am.cut(v[:n])
        z=v[n:]>line[:,None]
        auc,_=p.auc(v[n:],y,w)
        attach(a,z,auc,np.zeros_like(z))
        if a in FIRST:
            xr=rx.ranks(v[:n],v[n:],wc)
            t=rx.fit(xr,ar,wc,True)
            rx.verify_calibration(xr,ar,t,wc,True)
            h=rx.expose(xr.test,ar.test,t,True)
            assert np.array_equal(h.exposed[0],rx.lazy(xr.test[0],lambda ix:ar.test[0,ix],t[0],True))
            attach(JOINT[FIRST.index(a)],h.alarm,rx.rank_auc(h.exposed,y,w),h.call)
    assert set(anc)==set(METHODS)
    return anc

def random_summary(d,names,fixed,stats,den,tables):
    assert stats.shape==(REPS+3,5)
    assert (stats[:,:3]<=den).all()
    assert np.all(stats[:,0]<=stats[:,1]) and np.all(stats[:,4]<=stats[:,3])
    rates=100*stats[:,:3]/den
    # Compute the reported contrasts directly and keep all negative draws.
    delta=rates-rates[:1]
    target=delta[:,0]-delta[:,2]
    if fixed:
        assert (stats<=stats[:1]).all()
    meta=dict(dataset=d,arm=names[1],boundary="fixed" if fixed else "own")
    cols=dict(tiny=stats[:,0],anomaly=stats[:,1],normal=stats[:,2],calls=stats[:,3],timed=stats[:,4],
              diff_tiny=delta[:,0],diff_recall=delta[:,1],diff_fpr=delta[:,2],net=target)
    for k,v in cols.items():
        other=v[3:]
        lo,mid,hi=np.percentile(other,[5,50,95])
        tables["random"].append(dict(**meta,metric=k,original=v[0],adjacent=v[1],nonadjacent=v[2],
             p05=lo,p50=mid,p95=hi,ge=int((other>=v[1]).sum()),n=len(other)))
    for j in range(3,len(target)):
        tables["draws"].append(dict(**meta,index=j-3,**{k:v[j] for k,v in cols.items()}))


def merge(d,idx,y,tiny,parts,seen,draws,tables):
    totals=ds.amounts(parts,METHODS)
    den=np.array(am.COUNTS[d])[[2,1,0]]
    for name in METHODS:
        n,k,v=totals[name]
        assert np.array_equal(k[0,:3],den)
        assert tuple(n[0,[2,1,0]])==am.count(seen[name][idx]==1,y,tiny)
        for j,key in enumerate(ds.END):
            tables["quality"].append(dict(dataset=d,arm=name,metric=key,numerator=float(n[0,j]),
                                      denominator=int(k[0,j]),**p.interval(v[:,j])))
    for a,b in PAIRS:
        dv=totals[a][2]-totals[b][2]
        for j,key in enumerate((*ds.END,"tiny_minus_fpr")):
            values=dv[:,j] if j<4 else dv[:,0]-dv[:,2]
            r=dict(dataset=d,candidate=a,reference=b,metric=key,**p.interval(values))
            if j<3:
                r.update(ds.outcome((tiny,y,~y)[j],y,seen[a][idx]==1,seen[b][idx]==1))
                assert r["rescued"]-r["lost"]==(1 if j!=2 else -1)*(totals[a][0][0,j]-totals[b][0][0,j])
            tables["pairs"].append(r)
    tables["omitted"].extend(ds.omit_rows(parts,METHODS,d))
    for (both,fixed),stats in draws.items():
        names=JOINT if both else FIRST
        total=sum(stats)
        if not fixed:
            for j,name in enumerate(names):
                assert np.array_equal(total[j,:3],totals[name][0][0,:3])
        random_summary(d,names,fixed,total,den,tables)
    for (a,m),rows in p.bucket([r for r in tables["products"] if r["dataset"]==d],
                                lambda r:(r["arm"],r["size"])).items():
        assert len(rows)==len(parts)
        r=dict(dataset=d,arm=a,size=m,**{k:sum(z[k] for z in rows) for k in rows[0]
                                      if k not in ("dataset","product","arm","size")})
        if m in ("tiny","anomaly","normal"):
            j=("tiny","anomaly","normal").index(m)
            assert r["n"]==den[j] and r["own"]==totals[a][0][0,j]
            assert r["original"]==totals[JOINT[0] if a in JOINT else FIRST[0]][0][0,j]
        tables["bounds"].append(r)


def verify(tables,ids,seen):
    # Point, interval, validity, and every observed decision must agree with D102a.
    with np.load(st.path_for("D102a","out/alarms.npz"),allow_pickle=False) as h:
        assert np.array_equal(h["ids"],ids)
        keys=h["methods"].tolist()
        assert len(keys)==len(set(keys)) and h["alarms"].shape==(len(ids),len(keys))
        for a in PRIOR:
            assert np.array_equal(h["alarms"][:,keys.index(a)],seen[a]),a
    active={(r["dataset"],r["arm"],r["metric"]):r for r in tables["quality"] if r["arm"] in PRIOR}
    assert len(active)==len(am.DS)*len(PRIOR)*len(ds.END)
    with st.path_for("D102a","out/quality.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] not in PRIOR:
                continue
            k=(r["dataset"],r["arm"],r["metric"])
            row=active.pop(k)
            assert {field:str(render(v)) for field,v in row.items()}==r,k
    assert not active


def main(path):
    state=st.get(path)
    cfg=config(state["name"])
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and state["config"]==cfg
    assert state["samples"]=={k:st.sha(st.manifest(k)) for k in cfg["samples"]}
    for i,tag in enumerate(cfg["parents"]):
        root,src,status,_=st.info(tag)
        assert root.name==state["parents"][i] and state["receipts"][tag]==status["receipt"]
        assert all(src["samples"][k]==state["samples"][k] for k in ("A","calibration"))
        assert all(src["code"][k]==state["code"][k] for k in ("action_matrix.py","paired.py"))
        if tag=="D102a":
            assert src["receipts"]=={k:state["receipts"][k] for k in ("D95","D96")}
            assert all(src["code"][k]==state["code"][k] for k in ("rank_exit.py","detector_score.py","tables.py"))
    rows,data=am.reload()
    old=ds.early(data,("d16",))
    old[AP]=data["scores"][:,am.INDEX[AP]]
    images,_=cf.load(state,rows,data)
    assert cf.CHANNELS[2]=="layer16"
    samples={r["id"]:r for r in p.records([st.manifest("latency_A")])}
    timed=np.asarray([r["id"] in samples for r in rows])
    assert len(samples)==int(timed.sum())==200
    assert all(rows[i]["role"]=="A" and rows[i]["sha256"]==samples[rows[i]["id"]]["sha256"]
               for i in np.flatnonzero(timed))
    tiny=np.asarray([r["tiny"] for r in rows],bool)
    y=np.asarray([r["label"] for r in rows],bool)
    assert (tiny<=y).all()
    tables,parts,draws=defaultdict(list),defaultdict(dict),defaultdict(lambda:defaultdict(list))
    seen={a:np.zeros(len(y),np.int8) for a in METHODS}
    rng=[np.random.default_rng(seed) for seed in np.random.SeedSequence(p.SEED).spawn(2)]
    seeds=np.random.SeedSequence(p.SEED).spawn(28)[1:]
    hashes=[]
    for seed,(d,b,ai,ci) in zip(seeds,am.grouped(rows),strict=True):
        st.check_stop()
        ix=np.r_[ci,ai]
        n=len(ci)
        assert not y[ci].any()
        child=int(seed.generate_state(1,dtype=np.uint64)[0])
        permutations=sp.permutations(REPS,seed=child)
        hashes.append(dict(dataset=d,product=b,seed=child,sha256=cf._hash(permutations)))
        peaks=sp.evaluate(images[ix,2,:],permutations)
        assert np.array_equal(peaks["d16"],old["d16"][ix])
        fields={k:old[k][ix] for k in ("d16",AP,am.P,am.M)}
        fields.update({k:peaks[k] for k in FIRST[1:]})
        query,cal=([rows[i] for i in group] for group in (ai,ci))
        checks=bootstrap(query,cal,fields,y[ai],tiny[ai],rng)
        parts[d][b]={a:r[2:] for a,r in checks.items()}
        for a in METHODS:
            assert (seen[a][ai]==0).all()
            seen[a][ai]=np.where(checks[a][0],1,-1)
        for key,v in ablation(d,b,fields["d16"],fields[AP],peaks,n,tiny[ai],y[ai],timed[ai],checks,tables).items():
            draws[d][key].append(v)
        print(d,b,n,len(ai),flush=True)
    for d in am.DS:
        idx=np.flatnonzero([r["dataset"]==d and r["role"]=="A" for r in rows])
        merge(d,idx,y[idx],tiny[idx],parts[d],seen,draws[d],tables)
    assert all(np.array_equal(v!=0,[r["role"]=="A" for r in rows]) for v in seen.values())
    verify(tables,data["ids"],seen)
    st.check_stop()
    folder=path.parent/"out"
    folder.mkdir()
    assert set(tables)==set(OUT)
    for name in OUT:
        output(folder,name,tables[name])
    np.savez(folder/"alarms.npz",ids=data["ids"],methods=np.array(METHODS),
             alarms=np.column_stack([seen[k] for k in METHODS]))
    p.write(folder/"summary.json",dict(methods=METHODS,seed=p.SEED,controls=REPS,permutations=hashes,
        samples=state["samples"],receipts=state["receipts"],rows={k:len(v) for k,v in tables.items()},
        resamples=p.REPS,repeated=list(PRIOR),previous_alarms=2381*len(PRIOR),
        previous_estimates=len(am.DS)*len(PRIOR)*len(ds.END),d16_scores=len(rows)))
    print("verified D102a",len(PRIOR),"D96",len(rows))


if __name__=="__main__":
    main(Path(sys.argv[1]))
