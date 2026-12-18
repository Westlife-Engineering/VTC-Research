"""Read back the four existing P61 peak positions. CPU-only, no fitting or new search."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import os
import csv
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'peak_prefix'))
import ppfx_replay as rr
import ppfx_index as ix
import action_statics as st
from common6 import R, require, hashfile, digest, load
from analysis6 import checked_csv
from sklearn.metrics import roc_auc_score,average_precision_score
PICK = [160510,160690,36231,36096]
STATIC = ix.STATIC
CONTROL = (*ix.REF,*STATIC)
PHASE = ('cal','test')
ROOT = R/'extension/peak_prefix'
NAMES = ('micro','fp','tp','AUROC','AP')
ENDPOINTS = ('X_RO_2_LR','X_RO_2_FO','X_OO_8_FR','X_OO_8_FO','A5_side_3')
STAGE = 'P61'
st.STAGES[STAGE] = ('peak_prefix','ppfx')


def span(x):
    return tuple(float(a)for a in np.quantile(x,[.025,.975]))


def read_peaks():
    base=BASE/'peak_prefix/results/comparison'
    ack=load(ROOT/'common_summary.json')
    require(ack['stamp']==digest(ack['report']),'P61 comparison receipt')
    def rows(name):
        path=base/(name+'.csv')
        require(hashfile(path)==ack['report']['tables'][name]['sha256'],'P61 table')
        with path.open()as fp:return list(csv.DictReader(fp))
    report=rows('panels')[0]
    require(int(report['primary_id'])==PICK[2] and int(report['public_id'])==PICK[0],
            'P61 peak rows')
    by={int(x['position']):x for x in rows('representatives')}
    return [by[j]for j in PICK]


def route(item,d,phase,features,axes):
    suffix=f'-{phase}-{d}'
    z=axes['PKB0131'+suffix]
    low=z<float(item['t'])
    concentrated=axes['CP31'+suffix]>=float(item['u'])
    low_id=int(item['low_id'])
    require(low_id in (0,28) and item['signal']=='PKB0131','fixed P61 selection')
    use_low=(axes['MS0297'+suffix]>=.75) & (low_id==28)
    x=features[item['risk']+suffix]
    choose=x>=int(item['h'])
    if item['choose_fo']=='lt':choose=~choose
    return np.where(low,use_low.astype(int),np.where(concentrated,2+choose.astype(int),4))


def deltas(d,index,draws,refs,ids,report,result):
    names=('AP',) if d=='KSDD2' else ('micro','fp','AUROC')
    for left,item in enumerate(report):
        scores=tuple(v[left] for v in draws)
        slot=index['slots'][int(item['position'])]
        for right,name in enumerate((*CONTROL,'max24','max30')):
            base=tuple(v[right]for v in refs)if right<30 else ix.draw.extrema(refs,np.arange(24 if name=='max24' else 30))
            success=ix.draw.compare(scores,base)
            count=int(success[1:].sum())
            require(bool(success[0]),f'observed pass {d} {name}')
            if name in ('max24','max30'):
                field='best24' if name=='max24' else 'public'
                require(count==int(item[d+'_'+field])and
                        np.array_equal(np.packbits(success[1:]),ids[field][slot]),'P61 mask')
            elif right<24:
                require(count==int(ids['against'][slot,right]),'one-control counts')
            for metric,x,y in zip(names,scores,base,strict=True):
                gap=x.astype(float)-y.astype(float)
                lower,upper=span(gap[1:])
                result.append(dict(position=item['position'],dataset=d,baseline=name,metric=metric,
                  choice=float(x[0]),reference=float(y[0]),delta=float(gap[0]),low=lower,high=upper,
                  joint_success=count,repetitions=2000))


def calc(values,y):
    return [int(np.sum(values[y==1])),int(np.sum(values[y==0])),int(np.sum(values[y!=0]))]


def observe(d,report,grid,axes,index,data,stats,branches,transfers,metrics):
    cal,test,order,parts,_,_=ix.library(d,grid,signals=False)
    allrows={p:ix.u.read_scores(d,p) for p in PHASE}
    action=np.column_stack([np.concatenate([route(r,d,ph,grid[2],axes)for ph in PHASE])for r in report])
    curves=np.vstack([np.column_stack([allrows[p][1][a]for a in ENDPOINTS])for p in PHASE])
    expected=curves[np.arange(len(action))[:,None],action]
    group=np.r_[np.full(len(cal.samples),'cal'),np.full(len(test.samples),'test')]
    nctrl=len(CONTROL)
    labels=(*CONTROL,*[r['position']for r in report])
    hits=[]; truth=[]; support=[]; masses=[]
    for k,part in enumerate(parts):
        ids=np.r_[index['index'][k,:24],index['static'][k],index['index'][k,24+np.array(PICK)]]
        actual=part.recover(index[f'code{k:02d}'][ids])
        require(np.array_equal(actual[:,nctrl:].view(np.uint64),expected[part.seq].view(np.uint64)) and
                np.array_equal(actual[:,:nctrl].view(np.uint64),
                  part.values[:,[ix.COLUMNS.index(a)for a in CONTROL]].view(np.uint64)),'P61 FP64 routing')
        pos=(95*part.n+99)//100-1
        cuts=np.sort(actual[:part.n],axis=0)[pos]
        scores=actual[part.n:]
        alarms=scores>cuts
        y=part.y
        masks=(y==1,y==0,y!=0)
        coverage=action[part.seq[part.n:]]
        hits.append(alarms)
        truth.append(y)
        support.append(coverage)
        ranks=[]
        for i,label in enumerate(labels):
            micro,fp,tp=calc(alarms[:,i],y)
            a=float(roc_auc_score(y>0,scores[:,i]))
            ap=float(average_precision_score(y>0,scores[:,i]))
            ranks.append([a,ap])
            stats.append(dict(dataset=d,product=part.category,arm=label,cal=part.n,micro_n=int(masks[0].sum()),
                normal_n=int(masks[1].sum()),positive_n=int(masks[2].sum()),cut=float(cuts[i]),micro=micro,
                fp=fp,tp=tp,AUROC=a,AP=ap))
        masses.append(ranks)
    hits,truth,support=map(np.concatenate,(hits,truth,support))
    macro=np.mean(masses,axis=0)
    for i,label in enumerate(labels):
        micro,fp,tp=calc(hits[:,i],truth)
        val=(micro,fp,tp,*macro[i])
        if i>=nctrl:
            row=report[i-nctrl]
            require(np.allclose(val,[float(row[d+'_'+k])for k in NAMES],atol=1e-13,rtol=0),
                    'P61 independent point values')
        metrics.append(dict(dataset=d,arm=label,kind='P61' if i>=nctrl else 'static' if i>=24 else 'control',
                            **dict(zip(NAMES,val,strict=True))))
    for j,r in enumerate(report):
        a=hits[:,nctrl+j]
        for h,label in enumerate(CONTROL):
            b=hits[:,h]
            for key,m in [('micro',truth==1),('normal',truth==0),('anomaly',truth>0)]:
                transfers.append(dict(position=r['position'],dataset=d,reference=label,subset=key,n=int(m.sum()),
                        only_choice=int(np.sum(a&~b&m)),only_reference=int(np.sum(~a&b&m)),
                        both=int(np.sum(a&b&m)),neither=int(np.sum(~a&~b&m))))
        for k,label in enumerate(ENDPOINTS):
            group_ids=support[:,j]==k
            ref=hits[:,CONTROL.index('AP192')]
            t=dict(position=r['position'],dataset=d,endpoint=label,
                  cal=int(np.sum((action[:,j]==k)&(group=='cal'))),test=int(group_ids.sum()))
            for key,m in [('micro',truth==1),('normal',truth==0),('anomaly',truth>0)]:
                subset=m&group_ids
                t[key+'_n']=int(subset.sum())
                t[key+'_hits']=int(np.sum(a&subset))
                t[key+'_added']=int(np.sum(a&~ref&subset))
                t[key+'_dropped']=int(np.sum(~a&ref&subset))
            branches.append(t)


def run(out,verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','read only')
    ix.install()
    report=read_peaks()
    grid=ix.scan.open_grid()
    axes=ix.u.signed_axes()
    intervals,stats,branches,transfers,metrics=[],[],[],[],[]
    for d in ix.DS:
        print('reading',d,flush=True)
        rec,index=ix.read_index(d)
        tables,den=rr.boot.read(d)
        _,joint=rr.joint.read(d,('against','mask'))
        _,static=st.read(STAGE,d,('bits',),modules=(ix,rr))
        data=[np.vstack(v)for v in tables]
        refs=st.pool(data,np.column_stack([index['index'][:,:24],index['static']]),den)
        samples=st.pool(data,index['index'][:,24+np.array(PICK)],den)
        masks=dict(best24=joint['mask'],public=static['bits'],against=joint['against'])
        deltas(d,index,samples,refs,masks,report,intervals)
        observe(d,report,grid,axes,index,rec,stats,branches,transfers,metrics)
        print('checked',d,len(intervals),len(stats),flush=True)
    for name,rows in [('paired',intervals),('products',stats),('routes',branches),('transfers',transfers),
                      ('endpoints',metrics)]:
        print(name,checked_csv(out/(name+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'results/overview/choice')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    run(args.out,args.verify)
