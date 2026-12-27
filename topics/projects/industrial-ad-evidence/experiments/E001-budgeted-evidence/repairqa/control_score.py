"""NQ02. Counterbalanced answer content, reversal and response to an external tally."""
from itertools import product

import numpy as np

from common import parent_file,read_jsonl,save,sha
from repairqa.control import BRIDGE,DIRECTIONS,FORMS,NOTES,ORDER,SETTINGS,TOKENS,questions,parse_control,semantic_gap
from repairqa.design import KEYS,WORDS,images
from repairqa.score import group,rate,PARTS,BOOT,SEED
from scorecard import parents,read,table,metric,dump_metrics

ARMS=("full","mean","blind")
CONDITIONS=("none","correct","conflict")



def restore(panel,rid,tests,prior):
    h=read(rid)
    p=read(panel)
    assert h["inputs"][0]==panel and h["inputs"][2]==prior and h["model"]=="7B"
    assert h["n"]==48 and h["calls"]==48*6+3 and h["questions"]==questions()
    old=read(prior)
    subset=[WORDS.index(k) for k in TOKENS]
    assert h["words"]==list(TOKENS) and h["tokens"]==[old["tokens"][i] for i in subset]
    assert len(h["checks"])==18 and h["cap"]==10 and read(tests)["tests"]==12
    assert [tuple(z) for z in h["settings"]]==list(SETTINGS)
    truth=parent_file(panel,"review.jsonl")
    assert sha(truth.read_bytes())==p["review"]
    answers=read_jsonl(parent_file(rid,"control.jsonl"))
    orig=read_jsonl(parent_file(prior,"read.jsonl"))
    control=read(rid,"blind-control.json")
    old_blind=read(prior,"blind.json")
    audit=read_jsonl(truth)
    n=len(audit)
    shape=(len(ARMS),n,len(NOTES),len(FORMS),len(DIRECTIONS),len(ORDER))
    choice=np.full(shape,-2,int)
    gap=np.full(shape,np.nan)
    bridge_gap=np.full((len(ARMS),n,len(BRIDGE)),np.nan)
    repeats={arm:[] for arm in ARMS}
    layouts={}
    for i,(row,y,x,b) in enumerate(zip(images(panel),audit,answers,orig,strict=True)):
        assert row["ticket"]==y["ticket"]==x["ticket"]==b["ticket"]
        x["arms"]["blind"]=control
        b["arms"]["blind"]=old_blind
        for j,k in enumerate(ARMS):
            slices=x["arms"][k]
            base=b["arms"][k]
            assert [len(s["answers"]) for s in slices]==[10,8,8]
            assert all(s["content"]==base["content"] and s["selected"]==base["selected"] for s in slices)
            ts=[t for s in slices for t in s["templates"]]
            assert len(set(ts))==26 and ts==layouts.setdefault(k=="blind",ts)
            a=[t for s in slices for t in s["answers"]]
            assert all(len(r["scores"])==4 and len(r["tokens"])<=10 and np.isfinite(r["scores"]).all() for r in a)
            for m,q in enumerate(BRIDGE):
                assert ts[m]==base["templates"][KEYS.index(q)]
                before=base["answers"][KEYS.index(q)]
                diff=np.max(np.abs(np.asarray(before["scores"])[subset]-a[m]["scores"]))
                bridge_gap[j,i,m]=semantic_gap(a[m]["scores"],"word",0,q)
                if k!="blind" or i==0:
                    repeats[k].append((before["tokens"]==a[m]["tokens"],diff))
            for m,(note,form,direction,order) in enumerate(SETTINGS):
                r=a[m+len(BRIDGE)]
                ix=(j,i,NOTES.index(note),FORMS.index(form),DIRECTIONS.index(direction),order)
                choice[ix]=parse_control(r["raw"],form,order)
                gap[ix]=semantic_gap(r["scores"],form,order,direction)
    assert np.min(choice)>=-1 and np.max(choice)<=1 and np.isfinite(gap).all()
    assert np.all(choice[2]==choice[2,0]) and np.all(gap[2]==gap[2,0])
    bridge=[dict(arm=k,n=len(v),same=sum(t for t,d in v),max_logit_change=max(d for t,d in v)) for k,v in repeats.items()]
    assert np.isfinite(bridge_gap).all()
    return audit,choice,gap,bridge,h,bridge_gap


def count(v):
    return int(np.asarray(v).sum())


def truth(delta):
    return np.column_stack((delta>0,delta<0)).astype(int)


def gather(choices,note):
    return choices[np.arange(len(note)),note]


def score(delta,choices,arm,form,condition):
    note={"none":np.zeros(len(delta),int),"correct":1+(delta>0),"conflict":1+(delta<0)}[condition]
    a=gather(choices,note)
    ok=a==truth(delta)[:,:,None]
    valid=a>=0
    same=(a[:,:,0]==a[:,:,1])&valid.all(2)
    inverse=(a[:,0,:]!=a[:,1,:])&valid.all(1)
    row=dict(arm=arm,format=form,note=condition,n=len(a),valid=count(valid),four=count(ok.all((1,2))),
              opposite=count(inverse.all(1)),order_stable=count(same.all(1)),
              both_first=count(ok[:,:,0].all(1)),both_second=count(ok[:,:,1].all(1)))
    for i,k in enumerate(DIRECTIONS):
        row.update({k+"_first":count(ok[:,i,0]),k+"_second":count(ok[:,i,1]),
                    k+"_both":count(ok[:,i].all(1)),k+"_stable":count(same[:,i]),
                    k+"_first_add":count(a[:,i,0]==0),k+"_second_add":count(a[:,i,1]==0)})
    return row,ok


def external(answers,gaps,arm,form):
    rows=[]
    for i,task in enumerate(DIRECTIONS):
        for o in ORDER:
            lo=answers[:,1,i,o]
            hi=answers[:,2,i,o]
            valid=(lo>=0)&(hi>=0)
            follow=valid&(lo==i)&(hi==1-i)
            opp=valid&(hi==i)&(lo==1-i)
            fixed=valid&(lo==hi)
            assert count(valid)==count(follow)+count(opp)+count(fixed)
            delta=gaps[:,2,i,o]-gaps[:,1,i,o]
            rows.append(dict(arm=arm,format=form,task=task,order=o,n=len(lo),
                        valid=count(valid),follow=count(follow),oppose=count(opp),fixed=count(fixed),
                        mean_gap_change=delta.mean(),positive=count(delta>0),tied=count(delta==0)))
    return rows


def compare_gap(z,groups,sample):
    base=[]
    stats=[]
    for p in PARTS:
        a,b=(p,-1),(p,1)
        base.append(rate(z,groups[a],groups[b]))
        stats.append(rate(z,sample[a],sample[b]))
    return np.mean(base),np.mean(stats,0)


def score_ranks(gaps,groups,sample):
    ranks=[]
    differences=[]
    state={}
    for i,k in enumerate(ARMS):
        for j,form in enumerate(FORMS):
            for d,task in enumerate(DIRECTIONS):
                for n,note in enumerate(NOTES):
                    z=gaps[i,:,n,j,d,:]
                    primary,boots=compare_gap(z.mean(1),groups,sample)
                    state[k,form,task,note]=(primary,boots)
                    lo,hi=np.percentile(boots,[2.5,97.5])
                    ranks.append(dict(arm=k,format=form,task=task,note=note,pairs=144,
                         average=primary,lo=lo,hi=hi,first=compare_gap(z[:,0],groups,sample)[0],
                         second=compare_gap(z[:,1],groups,sample)[0]))
    for a,b in ((("full",f,q,n),("mean",f,q,n)) for f,q,n in product(FORMS,DIRECTIONS,NOTES)):
        u,x=state[a]
        v,y=state[b]
        lo,hi=np.percentile(y-x,[2.5,97.5])
        differences.append(dict(format=b[1],task=b[2],note=b[3],mean_minus_full=v-u,lo=lo,hi=hi))
    return ranks,differences


def prompt_changes(gaps,bridge,groups,sample):
    rows=[]
    for d,task in enumerate(DIRECTIONS):
        old=bridge[:2,:,d]
        inputs={"original":old}
        for f,form in enumerate(FORMS):
            z=gaps[:2,:,0,f,d,:]
            inputs[form+".first"]=z[:,:,0]
            inputs[form+".second"]=z[:,:,1]
            inputs[form+".average"]=z.mean(2)
        for name,array in inputs.items():
            (x,a),(y,b)=[compare_gap(u,groups,sample) for u in array]
            if name=="original":
                anchor=y-x
                draws=b-a
            lo,hi=np.percentile(b-a,[2.5,97.5])
            dl,dh=np.percentile((b-a)-draws,[2.5,97.5])
            rows.append(dict(task=task,prompt=name,full=x,mean=y,change=y-x,lo=lo,hi=hi,
                             versus_original=y-x-anchor,diff_lo=dl,diff_hi=dh))
    return rows


def main():
    ids=parents()
    data,ans,gap,links,h,bridge=restore(*ids[:4])
    delta=np.array([d["delta"] for d in data])
    groups,sample=group(data)
    index=np.column_stack(list(sample.values()))
    stats,counts,actions,nums=[],[],{},[]
    for i,arm in enumerate(ARMS):
        for j,form in enumerate(FORMS):
            a=ans[i,:,:,j,:,:]
            z=gap[i,:,:,j,:,:]
            for cond in CONDITIONS:
                row,ok=score(delta,a,arm,form,cond)
                stats.append(row)
                actions[arm,form,cond]=ok
                if cond=="none":
                    nums.append(metric("mmad.action","mmad",arm+"."+form,"four",row["four"],"count","action.csv"))
            counts+=external(a,z,arm,form)
    pairs=[]
    for f,c in product(FORMS,CONDITIONS):
        a,b=[actions[k,f,c] for k in ("full","mean")]
        for m,s in (("repair",(0,)),("copy",(1,)),("four",(0,1))):
            x,y=[ok[:,s,:].all((1,2)).astype(int) for ok in (a,b)]
            diff=y-x
            lo,hi=np.percentile(diff[index].sum(1),[2.5,97.5])
            pairs.append(dict(format=f,note=c,task=m,full=x.sum(),mean=y.sum(),
                              gain=count(diff>0),loss=count(diff<0),delta=diff.sum(),lo=lo,hi=hi))
    ranks,changes=score_ranks(gap,groups,sample)
    table("actprompt.csv",prompt_changes(gap,bridge,groups,sample))
    for name,values in (("action",stats),("anchor",links),("tally",counts),("actdiff",pairs),
                        ("actrank",ranks),("actrankdiff",changes)):
        table(name+".csv",values)
    dump_metrics(nums)
    save("summary.json",dict(inputs=ids,n=len(data),seed=SEED,draws=BOOT,bridge=links,
        err=max(c["diff"] for c in h["checks"]),native=sum(c["native"] for c in h["checks"]),
        top_match=sum(c["top_match"] for c in h["checks"]),invalid=count(ans<0)))


if __name__=="__main__":
    main()
