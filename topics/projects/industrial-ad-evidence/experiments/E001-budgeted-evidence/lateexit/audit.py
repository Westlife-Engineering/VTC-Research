"""DINO69c. Independent dense calibration, actual execution and pixel audit."""
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,sha
from contrast.score import P
from lateexit.live import KEYS,DYN,STATIC,LATE,EARLY,archive
from mapfusion.subpixel import SUB
from reexpand.audit import complexity,fractions,output
from reexpand.blend_live import check
from reexpand.folds import data
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from reviewpath.live import style
from scorecard import parents,read,table


def controls(p,ref,meta,n):
    out={}
    for name in STATIC:
        raw=ref[name][0]
        np.testing.assert_array_equal(meta["samples"][name],np.r_[raw[:16],raw[-56:-26]])
        cut=float(np.partition(raw[-56:-26],28)[28])
        out[name]=(np.zeros(n,bool),raw[16:16+n]>cut,cut)
    x,y=[ref[k][0] for k in ("b11",LATE.name)]
    a,b=[(s-s[:16].max())/s[:16].std() for s in (x,y)]
    for i,name in enumerate(("neg","band","always")):
        full=np.minimum(a+1,b) if name=="neg" else np.clip(b,a-1,a+1) if name=="band" else b
        cut=float(np.partition(full[-56:-26],28)[28])
        assert meta["gates"][name]==dict(peak_x=x[:16].max(),sd_x=x[:16].std(),peak_y=y[:16].max(),
                                          sd_y=y[:16].std(),threshold=cut,mode=name,radius=1.)
        go=a+1>cut
        if name=="band":
            go&=a-1<=cut
        if name=="always":
            go[:]=True
        want=full>cut
        np.testing.assert_array_equal(want,np.where(go,b,a)>cut)
        out[name]=go[16:16+n],want[16:16+n],cut
        if name=="always":
            np.testing.assert_array_equal(out[name][1],out[LATE.name][1])
        else:
            mask=np.random.default_rng(69000+20*P.index(p)+i).permutation(go[16:16+n])
            assert mask.sum()==out[name][0].sum() and mask.tolist()==meta["forced"][name]
            out["random."+name]=mask,np.where(mask,b[16:16+n],a[16:16+n])>cut,cut
    return out


def work(event,key):
    if key in STATIC:
        assert event["first_score"] is None and event["first_ix"] is None and not event["called"]
        assert event["first_work"]==event["first_rounds"]==0
        return check(event,STATIC[key])
    go=event["go"]
    first=event["first_rounds"]
    final=event["rounds"]
    rows={1:64,2:320,3:3456}
    step=event["tile"]
    assert step==4 and event["side"]==784 and event["queries"]==3136
    assert event["size"]==8 and event["early"]==100352
    assert event["first_work"]==rows[first]
    assert event["work"]==rows[final]+18*int(event["flag"])
    assert event["full"]==bool(first==3 or final==3)
    assert go or (first==final and event["first_ix"]==event["ix"])
    r=LATE if go else EARLY
    assert r.depth_cost==event["layer_positions"] and r.attention_cost==event["attention_pairs"]
    local=(3 if go else 1)*4*step**2
    global_rows=(rows[first]+2*event["work"]) if go else event["work"]
    lookup=3136*8*(local+global_rows)
    assert lookup==event["lookup"] and event["dots"]==lookup+event["early"]
    return dict(patches=3136,full_queries=global_rows,dots=event["dots"],fp16_queries=0,recovered=0,
                fallback_full=int(event["full"]),full=int(event["full"]),rounds=final,
                local_dots=3136*8*local+event["early"])


def validate(v,key,i,expected,ref):
    go,alert,cut=expected[key]
    assert v["flag"]==alert[i] and v["go"]==go[i]==v["called"] and v["cut"]==cut
    j=i+16
    actual=key
    if key in DYN:
        assert v["first_score"]==ref["b11"][0][j] and v["first_ix"]==ref["b11"][1][j].tolist()
        actual=LATE.name if go[i] else "b11"
    raw,ix,point,near,t,_=ref[actual]
    assert v["score"]==raw[j] and v["ix"]==ix[j].tolist()
    if alert[i]:
        assert v["center"]==point[j].tolist() and v["style"]==style(v["center"],v["side"]//14*SUB,"inverse")
        assert v["tap"]==sha(t[j].tobytes()) and v["neighborhood"]==sha(near[j].tobytes()) and v["digest"]
    else:
        assert all(v[x] is None for x in ("center","digest","style","tap","neighborhood"))
    return work(v,key)


def compare(logs):
    actions=[];account=[]
    refs={k:[v for v in logs if v["arm"]==k] for k in KEYS}
    for k in DYN:
        d=refs[k]
        ref=refs[LATE.name]
        early=refs["b11"]
        def mask(a,key):
            return np.array([bool(v[key]) for v in a])
        def half(a):
            return np.array([v.get("cover2048",0)>=.5 for v in a])
        def timing(a):
            return np.array([[v["forward"],v["reverse"]] for v in a])
        called=mask(d,"called")
        y=mask(d,"positive")
        tiny=mask(d,"tiny")
        assert [v["id"] for v in d]==[v["id"] for v in ref]==[v["id"] for v in early]
        # A full dynamic replay must pay for the initial lookup on every item.
        if k=="always":
            for a,b in zip(d,ref,strict=True):
                for col in ("alert","first","second","c1","c2","cover2048","digest"):
                    assert a.get(col)==b.get(col)
        measured=timing(d)
        mix=np.where(called[:,None],timing(ref),timing(early))
        for name,sel in dict(all=np.ones(len(y),bool),normal=~y,positive=y,tiny=tiny).items():
            both=mask(d,"alert")&mask(ref,"alert")
            stops=(~called)&sel
            runs=called&sel
            def mean(x,who):
                return x[who].mean() if who.any() else None
            row=dict(arm=k,group=name,n=sel.sum(),calls=runs.sum(),high=(mask(d,"alert")&stops).sum(),
                  low=(~mask(d,"alert")&stops).sum(),alerts=(mask(d,"alert")&sel).sum(),half=half(d)[sel].sum(),
                  won=(half(d)&~half(ref)&sel).sum(),lost=(half(ref)&~half(d)&sel).sum(),
                  both_won=(both&half(d)&~half(ref)&sel).sum(),both_lost=(both&half(ref)&~half(d)&sel).sum(),
                  mean=mean(measured,sel),stop_ms=mean(measured,stops),go_ms=mean(measured,runs),
                  excess_stop=mean(measured-mix,stops),excess_go=mean(measured-mix,runs),
                  first_ms=mean(timing(early),sel),full_ms=mean(timing(ref),sel),
                  rounds=np.mean([v["all_rounds"] for v,ok in zip(d,sel) if ok]))
            actions.append(row)
        for p in P:
            z=[v for v in d if v["product"]==p]
            account.append(dict(product=p,arm=k,paid=sum(v["called"] for v in z),high=sum(v["alert"] and not v["called"] for v in z),
                actual=sum(v.get("cover2048",0)>=.5 for v in z),threshold=z[0]["cut"]))
    table("actions.csv",actions)
    table("actions_by.csv",account)


def main():
    run=parents()[0]
    info=read(run)
    assert not info["probe"] and info["batch"]==1 and info["warm"]==10 and tuple(info["keys"])==KEYS
    uuid,nobs=exclusive(run)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert info["events"]==len(events)==1072*len(KEYS)
    logs=[];items=[];hardware=[];measures={};off=0
    for p in P:
        expired()
        rows,h,rest,refs=data(info["pool"],p,0)
        dev=rows[16:]
        meta=read(run,p+".json")
        for key,a in (("ids",dev),("train",rows[:16]),("refs",refs),("donors",rest[:30])):
            assert meta[key]==[r["id"] for r in a]
        ref=archive(info["jobs"],p,rows,h,rest,refs)
        expected=controls(p,ref,meta,len(dev))
        outputs=reconstruct(p,run)
        cache={};seen=set()
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                  build_ms=1000*meta["build"]["seconds"],fit_ms=1000*meta["fit"]["seconds"]))
        def audit(k,v,i):
            return validate(v,k,i,expected,ref)
        off,batch=records(events,off,dev,KEYS,p,audit)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in KEYS:
                pair=batch[k,i]
                v=pair[-1]
                row=output(p,r,k,pair,mask,outputs,cache,seen)
                row.update(cut=v["cut"],digest=v["digest"],all_rounds=v["rounds"]+int(v["go"])*v["first_rounds"])
                logs.append(row)
        assert seen==set(outputs)
        items+=dev
        measures[p]={k:{} for k in KEYS}
        print(p,len(logs),off,flush=True)
    assert off==len(events)
    complexity(KEYS,logs)
    compare(logs)
    results("DINO69c",run,info,uuid,nobs,items,logs,hardware,measures,
       ("b11","map.11.12","map.10.11","add.11.12","s672.b11","neg","band","image.11.12"),
       delivery="Includes first lookup and second joint lookup. Counts on dynamic routes refer only to actual continuations. Every alert delivers 2048 ordered pixels.")


if __name__=="__main__":
    main()
