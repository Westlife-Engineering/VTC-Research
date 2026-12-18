"""P22 follow-up: identify which products and which side of the cutoff break transfer."""
from collections import Counter
import argparse
import numpy as np
from post import rows,ORIENT,VM,job,OUT,REF,META,lib,write,chunks,TOL
from roster import require,install,run_dir,load,hashfile,sha256


def audit(d,lab,keys,master,stamp):
    directory=OUT/d
    detail=lib.csv_rows(directory/'focus_products.csv')
    named={(v['arm'],v['category']):v for v in detail}
    groups=sorted({v['category'] for v in detail})
    track=sorted({k for k,c in named if '__' in k})
    old=[k for k in track if master[keys.index(k)]['previous']=='1']
    use=[k for k in old if int(master[keys.index(k)]['first'])==keys.index(k)]
    require(len(old)==26 and len(use)==18,'previous winners')
    folder=run_dir(job.raw_name(d))
    receipt=load(folder/'accepted.json')
    for name in ('signature','cuts','alarms'):
        require(hashfile(folder/(name+'.npy'))==receipt['files'][name],'signed matrix')
    require(receipt['products']==groups and receipt['stamp']==stamp,'products')
    cuts=np.load(folder/'cuts.npy',allow_pickle=False)
    sig=np.load(folder/'signature.npy',allow_pickle=False)
    total=np.load(folder/'alarms.npy',allow_pickle=False)
    q,x,_=lib.assemble(d,'test',lab)
    cat=np.asarray([v['category'] for v in q])
    small=np.asarray([v.get('micro',False)==1 for v in q])
    normal=np.asarray([not v['gold'] for v in q])
    focus=track+list(REF)
    cols=[keys.index(a) for a in focus]
    require(np.array_equal(np.asarray(job.signature(x[:,cols]),dtype='S64'),sig[1,cols]),'score signature')
    byproduct=[]
    risks=[]
    omission=[]
    status={k:[] for k in track}
    cohort={}
    alerts={}
    for i,c in enumerate(groups):
        flag=(cat==c)
        selected=np.flatnonzero(flag)
        m=small[flag]
        n=normal[flag]
        u=x[np.ix_(selected,cols)]
        t=cuts[i,cols]
        pred=u>t
        require(np.array_equal(pred[n].sum(0),total[i,1,1,cols]) and
                np.array_equal(pred[m].sum(0),total[i,1,0,cols]),'previous totals')
        cohort[c]={}
        for j,a in enumerate(focus):
            mark=pred[:,j]
            base=named[a,c]
            require((mark[m].sum(),mark[n].sum(),t[j])==
                    tuple(float(base[k]) for k in ('micro_tp','fp','cut')),'signed product quality')
            cohort[c][a]=np.array([float(base[k]) for k in ORIENT])
            alerts[a,c]=mark
        for j,a in enumerate(track):
            for other in REF:
                b=focus.index(other)
                info=dict(dataset=d,category=c,arm=a,control=other)
                for key,mask in [('micro',m),('normal',n)]:
                    add=mask&pred[:,j]&~pred[:,b]
                    loss=mask&~pred[:,j]&pred[:,b]
                    borderline=(abs(u[:,j]-t[j])<=1.e-6)|(abs(u[:,b]-t[b])<=1.e-6)
                    info[key+'_gained']=int(add.sum())
                    info[key+'_lost']=int(loss.sum())
                    info[key+'_near_gained']=int((add&borderline).sum())
                    info[key+'_near_lost']=int((loss&borderline).sum())
                byproduct.append(info)
        for offset,h in enumerate(selected):
            if not n[offset]:
                continue
            hits={v:int(pred[offset,[focus.index(z) for z in pool]].sum())
               for v,pool in (('control',REF),('winner',use))}
            actionable=any(pred[offset,j] for j in range(len(track))) or hits['control']
            if actionable:
                risks.append(dict(dataset=d,category=c,order=int(h),key_sha=sha256(q[h]['id'].encode()).hexdigest(),
                       **hits,winner_near=sum(bool(pred[offset,j] and abs(u[offset,j]-t[j])<=1.e-6)
                         for j,a in enumerate(track) if a in use),
                       marks=''.join(str(int(p)) for p in pred[offset])))
    for c in groups:
        z=np.sum([[cohort[k][a] for a in focus] for k in groups if k!=c],axis=0)
        z[:,2]/=len(groups)-1
        for kind,refer in META.items():
            comp=z[[focus.index(a) for a in refer]]
            limit=comp.max(0)
            limit[1]=comp[:,1].min()
            for j,a in enumerate(track):
                delta=z[j]-limit
                ok=delta[0]>0 and delta[1]<=0 and delta[2]>=-TOL
                omission.append(dict(dataset=d,removed=c,arm=a,group=kind,micro_margin=delta[0],
                                  fp_margin=-delta[1],auroc_margin=delta[2],passed=int(ok),
                                  known_winner=int(a in use)))
    checks=rows(directory,'check')
    counts=Counter((v['arm'],v['group']) for v in omission if v['passed'])
    for k in track:
        for group in META:
            require(counts[k,group]==int(checks[keys.index(k)][group+'_omit']),'omission audit')
    print(d,len(omission),len(risks),len(byproduct),sum(v['winner']==18 for v in risks),flush=True)
    return dict(omission=omission,alerts=risks,switches=byproduct,
               alert_index=[dict(dataset=d,index=i,arm=a,prior=int(a in use)) for i,a in enumerate(focus)])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    stamp=job.check()
    lab=lib.labels()
    master=rows(OUT,'comparison')
    keys=lib.ids(lab)
    require(tuple(r['arm'] for r in master)==keys,'index')
    for d in VM:
        for name,table in audit(d,lab,keys,master,stamp).items():
            write(OUT/d,name,table,args.verify)
