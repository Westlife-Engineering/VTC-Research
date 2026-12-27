"""MP01. Paired and answer-code-crossed effects on the next turn, all denominators explicit."""
import numpy as np
from common import read_jsonl,parent_file,save
from scorecard import read,parents,table
from carryqa.opportunity import inputs,PAIRS
from multitask.grade import item,bootstrap

NAMES=('full_raw','mean_raw','full_code','mean_code','full_swap','mean_swap')
VIEWS=('full','mean')


def unpack(runs):
    old,model=inputs(parents()[0])
    index={r['id']:(r,d,qq) for r,d,qq in old}
    records={key:[] for key in PAIRS}
    checks=[]
    for rid in runs:
        h=read(rid)
        assert tuple(h['names'])==NAMES and h['model']==model=='3B'
        checks.extend(h['checks'])
        ev=read_jsonl(parent_file(rid,'multiturn.jsonl'))
        assert len(ev)==h['n']
        for z in ev:
            r,d,qq=index.pop(z['id'])
            assert d['visual']==z['visual']
            for arm,k in zip(z['questions'],PAIRS,strict=True):
                assert tuple(arm['name'])==k
                i,prev=qq[k[0]]
                j,curr=qq[k[1]]
                q=r['questions'][j]
                assert arm['raw']==[d['arms'][a]['answers'][i]['raw'] for a in VIEWS]
                assert len(set(arm['text'][2:]))==1
                assert (arm['template'][2]==arm['template'][3])==(prev['full']['resp']==prev['mean']['resp'])
                outputs=[[curr[a]]+[item(q,u,h['tokens']) for u in arm['arms'][a]] for a in VIEWS]
                records[k].append(dict(src=r['source'],pilot=h['mode']=='pilot',
                     initial=[prev[a]['hit'] for a in VIEWS],first=[prev[a]['resp'] for a in VIEWS],
                     raw=arm['raw'],ordinary=[curr[a]['hit'] for a in VIEWS],
                     margin=[[t['margin'] for t in arr] for arr in outputs],
                     hit=[[t['hit'] for t in arr] for arr in outputs],
                     resp=[[t['resp'] or '-' for t in arr] for arr in outputs],
                     valid=[[t['valid'] for t in arr] for arr in outputs],
                     strict=[[t['strict'] for t in arr] for arr in outputs]))
    assert not index
    return records,checks


def compare(a,b):
    return dict(gain=(a>b).sum(),loss=(a<b).sum(),net=(a-b).sum())


def contrast(x):
    # Last axis: standalone, H/L raw, H/L code, H/L code with swapped option strings.
    hn=x[:,:,3]-x[:,:,4]
    hs=x[:,:,5]-x[:,:,6]
    return dict(raw=x[:,:,1]-x[:,:,2],letter=hn,swap=-hs,
                semantic=(hn-hs)/2,code=(hn+hs)/2)


def main():
    data,checks=unpack(parents()[1:4])
    chain,response,inter,bycode,summary=[],[],[],[],[]
    for (a,b),records in data.items():
        meta=dict(first=a,second=b)
        z={k:np.array([v[k] for v in records]) for k in records[0]}
        prior=z['initial']
        d=prior[:,0]-prior[:,1]
        changed=z['first'][:,0]!=z['first'][:,1]
        rawdiff=z['raw'][:,0]!=z['raw'][:,1]
        flip=d!=0
        assert (flip<=changed).all() and (changed<=rawdiff).all()
        assert np.array_equal(z['resp'][~rawdiff,:,1],z['resp'][~rawdiff,:,2])
        out=z['hit']
        resp=z['resp']
        assert out.shape==(96,2,7)
        for i,k in enumerate(VIEWS):
            for j,name in enumerate(['alone',*NAMES]):
                pred=out[:,i,j]
                chain.append(dict(**meta,visual=k,prior=name,n=len(out),hit=pred.sum(),
                      strict=z['strict'][:,i,j].sum(),valid=z['valid'][:,i,j].sum(),
                      change=(resp[:,i,j]!=resp[:,i,0]).sum(),**compare(pred,out[:,i,0]),
                      jointly_fullfirst=(prior[:,0]*pred).sum(),jointly_meanfirst=(prior[:,1]*pred).sum(),
                      jointly_live=(prior[:,i]*pred).sum()))
            for name,ix in [('all',d==d),('changed',changed),('flip',flip),('both_wrong_diff',changed&~flip),
                          ('format_only',rawdiff&~changed),('hurt_first',d>0),('help_first',d<0)]:
                same=(resp[ix,i,1]==resp[ix,i,2])
                response.append(dict(**meta,visual=k,group=name,n=ix.sum(),alone=out[ix,i,0].sum(),
                       keep_full=out[ix,i,1].sum(),keep_mean=out[ix,i,2].sum(),change=(~same).sum(),
                       **compare(out[ix,i,1],out[ix,i,2]),
                       code_change=(resp[ix,i,3]!=resp[ix,i,4]).sum(),
                       swap_change=(resp[ix,i,5]!=resp[ix,i,6]).sum(),
                       follow_code=(resp[ix,i,3]==z['first'][ix,0]).sum()+(resp[ix,i,4]==z['first'][ix,1]).sum()))
            for j,label in enumerate(['raw','canonical','swapped']):
                l,h=(1,2) if j==0 else ((3,4) if j==1 else (6,5))
                post=out[flip,i]
                high,low=np.where(d[flip]>0,l,h),np.where(d[flip]>0,h,l)
                pos=np.arange(len(high))
                good,bad=post[pos,high],post[pos,low]
                bycode.append(dict(**meta,visual=k,history=label,n=len(high),good=good.sum(),bad=bad.sum(),
                                   **compare(good,bad)))
        for subset,ix in [('all',d==d),('flip',flip),('pilot_flip',flip&z['pilot']),('rest_flip',flip&~z['pilot'])]:
            if not ix.any():
                continue
            boot=bootstrap(z['src'][ix])
            for key in ['hit','margin']:
                for label,dx in contrast(z[key]).items():
                    # All uses the two actual historical paths. Flip groups orient toward the correct first answer.
                    val=dx[ix] if subset=='all' else dx[ix]*d[ix,None]
                    ii=val[:,1]-val[:,0]
                    lo,hi=np.percentile(ii[boot].mean(1),[2.5,97.5])
                    inter.append(dict(**meta,subset=subset,measure=key,contrast=label,n=len(ii),
                         full=val[:,0].mean(),mean=val[:,1].mean(),interaction=ii.mean(),
                         lo=lo,hi=hi,increase=(ii>0).sum(),decrease=(ii<0).sum()))
        for i,k in enumerate(VIEWS):
            n=flip.sum()
            normal=d*(out[:,i,3]-out[:,i,4])
            rot=d*(out[:,i,6]-out[:,i,5])
            delta=d*(out[:,i,1]-out[:,i,2])
            same_code=((out[:,i,3]-out[:,i,5])+(out[:,i,6]-out[:,i,4]))*d/2
            assert np.array_equal((normal+rot)*.5,same_code)
            summary.append(dict(**meta,visual=k,n=len(d),changed=changed.sum(),flip=n,alone=out[:,i,0].sum(),
                 next_full=out[:,i,1].sum(),next_mean=out[:,i,2].sum(),
                 raw_switch=(resp[:,i,1]!=resp[:,i,2]).sum(),support=(delta>0).sum(),contrary=(delta<0).sum(),
                 canonical=normal.sum(),swapped=rot.sum(),semantic=same_code.sum(),
                 stable_pos=((normal>0)&(rot>0)).sum(),stable_neg=((normal<0)&(rot<0)).sum(),
                 sign_conflict=((normal*rot)<0).sum()))
    for f,rows in zip(('chain','responses','oriented','interaction','effects'),
                      (chain,response,bycode,inter,summary)):
        table(f+'.csv',rows)
    save('summary.json',dict(inputs=parents(),n=96,model='3B',checks=len(checks),
          worst=max(z['pair'] for z in checks),unmatched=sum(not v['top_match'] for v in checks),
          effects=[{k:int(v) if isinstance(v,np.integer) else v for k,v in t.items()} for t in summary]))


if __name__=='__main__':
    main()
