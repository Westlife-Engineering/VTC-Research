"""OH02. No new prompts, labels, or model runs. Reconstruct OH01 raw counts first."""
import csv,runpy
from pathlib import Path
import numpy as np
from common import save,parent_file,sha
from normaltray.calibrate import packed,evaluate
from normaltray.panel import load
from normaltray.rule import freeze
from normaltray.score import audit
from scorecard import parents,read,table

def main():
    ids=parents()
    pn,fit,run,score=ids[:4]
    assert read(score)['inputs'][:3]==ids[:3]
    funcs=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_normaltray_correct.py'))
    tests=[k for k in funcs if k.startswith('test_')]
    assert len(tests)==2
    for k in tests:funcs[k]()
    a,_=audit(pn,fit,'fit')
    b,_=audit(pn,run,'queries')
    plan=freeze(a)
    assert read(fit,'plan.json')==plan
    targets=load(pn,'targets')
    use=[i for i,t in enumerate(targets) if t['role'] in ('normal','single')]
    assert [r['ticket'] for r in b]==[r['ticket'] for r in targets]
    truth=np.array([((t['cells'][0]-1,t['goal']//2) if t['cells'] else (-1,-1))
                    for i,t in enumerate(targets) if i in use])
    assert len(use)==37 and (truth[:,0]==-1).sum()==12
    train,test=packed(a),packed([b[i] for i in use])
    orig={}
    with parent_file(score,'scores.csv').open() as f:
        for r in csv.DictReader(f):
            if r['split']=='single':orig[r['policy'],r['goal']]=r
    rows=[];detail=[];bounds=[]
    for policy,slots in [('mean4',[]),('full16',range(1,16)),('both',plan['layout']['both']),('edge',plan['layout']['edge'])]:
        group=evaluate(train,test,truth,np.isin(np.arange(1,16),slots))
        for d in ('0','2'):
            for key in ('locate','joint'):
                assert group[0][key+d]==float(orig[policy,d][key])
        if policy in ('mean4','full16'):
            for op in ('mean','max'):
                assert [{k:v for k,v in t.items() if k!='mode'} for t in group if t['mode']=='width_'+op]==[
                    {k:v for k,v in t.items() if k!='mode'} for t in group if t['mode']=='type_'+op]
        for name in dict.fromkeys(x['mode'] for x in group):
            sub=[r for r in group if r['mode']==name]
            assert len(sub)==(14 if name.startswith('shift_') else 1)
            keys=[k for k in sub[0] if k not in ('mode','shift')]
            row={k:round(float(np.mean([r[k] for r in sub])),8) for k in keys}
            rows.append(dict(policy=policy,mode=name,n_offsets=len(sub),**row))
            if len(sub)>1:
                detail.extend(dict(policy=policy,**r) for r in sub)
                for key in ('joint','auc','fit_fp','fit_joint','post_joint'):
                    vs=np.asarray([r[key] for r in sub])
                    match=next(r[key] for r in group if r['mode']==name.replace('shift_','slot_'))
                    bounds.append(dict(policy=policy,mode=name,metric=key,match=match,
                        lo=vs.min(),high=vs.max(),avg=vs.mean(),less=int((vs<match).sum()),equal=int((vs==match).sum())))
    table('correction.csv',rows)
    table('shift.csv',bounds)
    table('offsets.csv',detail)
    save('summary.json',dict(inputs=ids,n_fit=len(a),normal=12,single=25,tests=tests,
                             policies=4,shifts=14,plan=sha(parent_file(fit,'plan.json').read_bytes())))
if __name__=='__main__':main()
