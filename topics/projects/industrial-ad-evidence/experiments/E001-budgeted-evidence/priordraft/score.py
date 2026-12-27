"""PN01. Pair actual first words and affirmative position phrases at fixed image ID."""
import numpy as np

from common import parent_file,read_jsonl,save
from priordraft.design import ARMS,CAP,KEYS,parse
from priordraft.panel import jobs
from scorecard import read,parents,table


def outcomes(c,truth,answers):
    assert tuple(answers)==KEYS and c==truth['category']
    d,side=truth['defect'],truth['where']
    assert (d==0 and side==-1) or (d==1 and side in (0,1))
    (b,p,f,l,r),(w,_,fw,x,y)=zip(*(parse(c,a) for a in answers.values()))
    good,bad=(f,p) if d else (p,f)
    values=dict(blind_alarm=b==1,pass_alarm=p==1,flag_alarm=f==1,
        blind_correct=b==d,good_correct=good==d,bad_correct=bad==d,
        good_rescue=b==1-d and good==d,good_harm=b==d and good==1-d,
        bad_harm=b==d and bad==1-d,bad_rescue=b==1-d and bad==d,
        follow_status=(p,f)==(0,1),oppose_status=(p,f)==(1,0),always_alarm=p==f==1,
        always_pass=p==f==0,side_both_alarm=l==r==1,side_both_clear=x>=0 and y>=0,
        follow_side=(x,y)==(0,1),oppose_side=(x,y)==(1,0))
    if d:
        correct_hint,wrong_hint=(x,y) if side==0 else (y,x)
        values.update(blind_joint=w==side,flag_joint=fw==side,right_joint=correct_hint==side,
            wrong_joint=wrong_hint==side,both_joint=x==y==side,
            wrong_harm=fw==side and wrong_hint==1-side,wrong_rescue=fw!=side and wrong_hint==side)
    return values


def margins(a):
    def margin(k):
        y,n=a[k]['scores']
        return y-n
    return dict(blind=margin('blind'),passing=margin('pass'),flag=margin('flag'),
                cue=margin('flag')-margin('pass'))


def collect(uid):
    h=read(uid)
    panel=h['inputs'][0]
    labels=read(panel,'truth.json')
    photos=jobs(panel)
    data=read_jsonl(parent_file(uid,'responses.jsonl'))
    assert h['tokens']==[9454,2753] and h['n']==len(data)==len(labels)
    assert [r['sha256'] for r in data]==[r['sha256'] for r in photos]
    out=[]
    audit=[]
    for r in data:
        truth=labels[r['sha256']]
        c=r['category']
        assert tuple(r['arms'])==ARMS and len(set(r['templates']))==len(KEYS)
        record=dict(group=('normal','defect')[truth['defect']],product=c)
        for arm,item in r['arms'].items():
            ix=list(range(196)) if arm=='full' else [14*i+j for i in range(0,14,2) for j in range(0,14,2)]
            assert item['selected']==ix
            a=item['answers']
            for k,t in a.items():
                v,w=parse(c,t)
                assert 0<len(t['tokens'])<=CAP
                assert (t['stop']=='eos')==(t['tokens'][-1] in (151643,151645))
                audit.append(dict(arm=arm,k=k,decision=v,position=w,
                    cap=t['stop']=='cap',mass=t['mass'],raw_mismatch=t['tokens'][0]!=[2753,9454][v] if v>=0 else False))
            record[arm]=outcomes(c,truth,a)
            record[arm+'_scores']=margins(a)
        out.append(record)
    return out,audit


def paired(rows,first,second):
    items=[]
    for g in ('normal','defect'):
        sub=[r for r in rows if r['group']==g]
        for metric in sub[0][first]:
            x=np.array([[r[a][metric] for a in (first,second)] for r in sub],dtype=bool)
            items.append(dict(group=g,metric=metric,n=len(sub),**{first:int(x[:,0].sum()),second:int(x[:,1].sum())},
                 gain=int((~x[:,0]&x[:,1]).sum()),loss=int((x[:,0]&~x[:,1]).sum())))
    return items


def main():
    ids=parents()
    rows,audit=collect(ids[0])
    table('paired.csv',paired(rows,*ARMS))
    scores=[]
    for g in ('normal','defect'):
        for arm in ARMS:
            sub=[r[arm+'_scores'] for r in rows if r['group']==g]
            scores.append(dict(group=g,arm=arm,n=len(sub),**{k:np.mean([r[k] for r in sub]) for k in sub[0]}))
    table('scores.csv',scores)
    contract=[]
    for arm in ARMS:
        for k in KEYS:
            s=[r for r in audit if r['arm']==arm and r['k']==k]
            contract.append(dict(arm=arm,key=k,n=len(s),invalid=sum(t['decision']<0 for t in s),
                cap=sum(t['cap'] for t in s),mismatch=sum(t['raw_mismatch'] for t in s),
                yes=sum(t['decision']==1 for t in s),parsed_direction=sum(t['position']>=0 for t in s),
                mean_mass=np.mean([t['mass'] for t in s])))
    table('format.csv',contract)
    save('summary.json',dict(inputs=ids,n=len(rows),outputs=len(audit),summary=contract))


if __name__=='__main__':
    main()
