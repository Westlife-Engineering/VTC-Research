"""Report P50 contrasts against alpha=0 at the same base signal and g."""
from argparse import ArgumentParser
import csv
from collections import defaultdict
from pathlib import Path
import os
from common6 import hashfile,load,require,digest,R
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'operations'))
import paired_panels as pp


def main(verify):
    root=R/'extension'/'tail_width'
    record=load(root/'action_summary.json')
    require(record['stamp']==digest(record['report']),'signed summary')
    path=HERE/'results'/'paired'
    def read(name):
        f=path/(name+'.csv')
        require(hashfile(f)==record['report']['tables'][name]['sha256'],'source '+name)
        with f.open()as fp:return list(csv.DictReader(fp))
    signals=read('signals')
    scopes={r['label']:r for r in read('scopes') if r['group']=='risk'}
    parents={(r['base'],r['g']):r['arm']for r in signals if r['k']=='0'}
    win=defaultdict(set)
    for p in sorted(path.glob('over_half_deployable*.csv')):
        for x in read(p.stem):
            win[x['risk']].add(x['score_code'])
    require(len(parents)==10 and len(scopes)==len(signals)==1090 and
            all(int(scopes[k]['distinct_strict'])==len(win[k])for k in scopes),'population')
    all_base=set().union(*(win[k]for k in parents.values()))
    out=[]
    for r in signals:
        if r['k']=='0': continue
        k=r['arm']
        parent=parents[r['base'],r['g']]
        row=dict(arm=k,base=r['base'],k=r['k'],alpha=r['alpha'],g=r['g'],parent=parent,
                 common=len(win[k]&win[parent]),new_vs_parent=len(win[k]-win[parent]),
                 new_vs_all_parents=len(win[k]-all_base))
        for field in ('positions','strict','distinct_strict','strict_drop_both','best_min'):
            x,y=[scopes[q][field]for q in (k,parent)]
            row[field]=x
            row['ref_'+field]=y
            row['delta_'+field]=int(x)-int(y)if x and y else ''
        out.append(row)
    files={}
    pp.public(HERE/'results'/'parents','comparisons',out,verify,files)
    extended=set().union(*(win[r['arm']]for r in out))
    summary=dict(script=hashfile(Path(__file__)),source=record['stamp'],tables=files,
                 parent=len(all_base),extended=len(extended),new=len(extended-all_base),
                 lost=len(all_base-extended))
    files={}
    pp.public(HERE/'results'/'parents','totals',[dict(summary,source=record['stamp'],tables=digest(summary['tables']))],verify,files)
    print('P50 parents',verify,summary,files,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    main(args.verify)
