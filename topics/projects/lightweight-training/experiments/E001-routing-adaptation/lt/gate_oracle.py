"""Offline upper bound and inter-question gate diagnostics, route training partition only."""
from collections import Counter, defaultdict
import csv

from .records import EXP, ROOT, REGISTER, labels, read, digest
from .score_io import FIELDS, NONE, load_manifest, load_predictions
from .score import specific


def checked(adapter, k):
    d=labels(f'B3-{adapter}-{k}')[0]
    record=read(REGISTER/(d.name+'.json'))
    assert record['status']=='passed' and digest(d/'evidence.json')==record['evidence'][0]['sha256']
    hashes=read(d/'evidence.json')
    for f in ('config.json','panel-route.jsonl'):
        assert hashes[f]['sha256']==digest(d/f)
    manifest=ROOT/'manifests/route.jsonl'
    c=read(d/'config.json')
    assert c['manifests'][str(manifest)]==digest(manifest) and c['slots']==[0] and c['k']==k
    files=[]
    rows,qs,panel=load_manifest(manifest,FIELDS[:3],files)
    assert panel['role']=='train' and panel['groups']==768 and panel['questions']==2304
    arms=load_predictions([d/'panel-route.jsonl'],qs,files)
    assert list(arms)==[(adapter,'wide')]
    pred=arms[adapter,'wide']
    for qid,p in pred.items():
        q=qs[qid][2]
        assert p['option_order']==[q['option_ids'][l] for l in q['letters']]
        assert p['kq']==k and p['kr']==[16] and p['run_id']==d.name
    return rows,pred,d.name


def summarize(rows,pred):
    counts=defaultdict(Counter)
    for row in rows:
        q=row['questions']
        visible=row['visibility']=='visible'
        p={f:pred[q[f]['question_id']] for f in FIELDS[:3]}
        state={f:q[f]['option_ids'].get(v['pred']) for f,v in p.items()}
        alarm={f:v not in ('No',NONE,None) for f,v in state.items()}
        for f in ('type','loc'):
            rank=specific(q[f],p[f]['logits'])['specific_top1'] if visible else None
            ok=p[f]['pred']==q[f]['answer']
            # Diagnostic requires both separate logits. Never used as a deployable route.
            copy=bool(rank) if alarm['vis'] else not visible
            sub=counts[f,row['visibility']]
            sub.update(dict(n=1,invalid=int(None in state.values()),alarm=alarm[f],vis_alarm=alarm['vis'],
                             self_hit=ok,copy_vis_hit=copy,vis_only=alarm['vis'] and not alarm[f],
                             attr_only=not alarm['vis'] and alarm[f],both=alarm['vis'] and alarm[f],
                             forced=int(bool(rank)),rescued=copy and not ok,lost=ok and not copy))
    for (field,subset),v in counts.items():
        assert v['self_hit']+v['rescued']-v['lost']==v['copy_vis_hit']
        assert v['alarm']==v['both']+v['attr_only']
        yield dict(field=field,subset=subset,**v)


if __name__=='__main__':
    out=[]
    for a in ('m512','e1_map'):
        for k in (16,64,112):
            rows,pred,run=checked(a,k)
            for v in summarize(rows,pred):
                out.append(dict(run=run,k=k,adapter=a,**v))
    path=EXP/'results/transfer_train.csv'
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    print(len(out),digest(path))
