"""Resolve a hashed E006 case to its checked records. This reader never opens a GPU."""
import argparse
import json
import os

from common6 import ALL, DIRECT, DS, HISTORY, cohort, csv_rows, hashfile, load, require, run_dir, sha
from contract6 import check, read_row
from history6 import Archive
from stage6 import load_scores, read_index
from statistics6 import read_calibration
from analysis6 import results_path


def inspect(ds,case,arms,indices=False,raw_sha=None):
    stamp=check()
    tag='test-'+ds
    query,scores=load_scores(tag,stamp)
    hits=[(i,r) for i,r in enumerate(query) if sha(r['id'].encode()).startswith(case)]
    require(len(case)>=8 and len(hits)==1,'expected one matching SHA-256 prefix of at least 8 hex digits')
    i,s=hits[0]
    receipt=read_index(tag,stamp)[s['id']]
    row=read_row(receipt)
    require(row['stamp']==stamp and row['group_id']==s['group_id']
            and (raw_sha is None or raw_sha==receipt['sha']),'case source changed')
    original=Archive(validate=True).get(s)
    cal=run_dir('cal-'+ds)
    cut=read_calibration(cal/'cuts.json')
    require(hashfile(cal/'cuts.json')==load(cal/'accepted.json')['cuts_sha256']
            and original['mapping']==row['mapping'],'model or threshold drift')
    result=dict(dataset=ds,category=s['category'],case_sha256=sha(s['id'].encode()),gold=int(s['gold']),
                micro=bool(s.get('micro',False)),image_sha256=s['sha256'],raw=receipt['path'],
                raw_sha256=receipt['sha'],previous=original['run'],previous_shard=original['shard'],
                previous_first_line=original['first_line'],visual=original['mapping']['visual_hash'],
                thresholds_sha256=cut.digest,arms={})
    entries={**original['arms'],**row['outputs']}
    for a in arms:
        score=row['direct'][a] if a in DIRECT else entries[a]['s']
        threshold=cut.cuts[s['category']][a]
        require(float(scores[i,ALL.index(a)])==score,'score disagreement')
        r=dict(score=score,cut=threshold,alarm=score>threshold)
        if a not in DIRECT:
            x=entries[a]
            r.update(yes=x['yes'],no=x['no'],generated_ids=x['generated_ids'],entry_rows=len(x['selected']),
                     position_hash=x['position_hash'])
            if s['gold']:
                cells,mass=s['target']
                chosen=set(x['selected'])
                r.update(target_cells=len(cells),covered_cells=len(chosen&set(cells)),
                         retained=sum(w for j,w in zip(cells,mass,strict=True) if j in chosen)/sum(mass))
            if indices:
                r.update(selected=x['selected'],selection_order=x.get('selection_order'))
        result['arms'][a]=r
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',choices=DS,default='VisA')
    ap.add_argument('--case',help='SHA-256 prefix from cases.csv. Default is the first recorded case.')
    ap.add_argument('--arms',choices=ALL,nargs='+')
    ap.add_argument('--indices',action='store_true')
    a=ap.parse_args()
    case,arm,expected=a.case,'DY',None
    if case is None:
        item=next(r for r in csv_rows(results_path('cases')) if r['dataset']==a.dataset)
        case,arm,expected=item['case_sha256'],item['arm'],item['raw_sha256']
    print(json.dumps(inspect(a.dataset,case,a.arms or ['D','AN','ST',arm],a.indices,expected),
                     ensure_ascii=False,indent=2,allow_nan=False))

