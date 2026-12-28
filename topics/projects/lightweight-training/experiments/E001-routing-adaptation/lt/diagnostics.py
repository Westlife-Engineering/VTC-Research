"""Keep small decision tables from version-locked registered CPU analyses."""
import argparse
import csv
from .records import labels, REGISTER, read, EXP, digest


def extract(d,table):
    r=read(REGISTER/(d.name+'.json'))
    assert r['kind']=='score-only' and r['status']=='passed' and r['run_id']==d.name
    assert digest(d/'evidence.json')==r['evidence'][0]['sha256']
    hashes=read(d/'evidence.json')
    info=d/'score/summary.json'
    assert digest(info)==hashes['score/summary.json']['sha256']
    summary=read(info)
    assert not any(x['greedy_conflicts'] for x in summary['arms'])
    f=d/'score'/table
    assert digest(f)==summary['outputs'][table]==hashes['score/'+table]['sha256']
    with f.open() as stream:
        for v in csv.DictReader(stream):
            yield dict(score_run=d.name,score_label=r['label'],score_panels='+'.join(r['split']),**v)


def binding(v):
    context=v['scope'],v['match'],v['group']
    include={
        ('all','all','all'):('accuracy','invalid'),
        ('all','all','visible'):('accuracy','forced','forced_type','forced_loc','tie'),
        ('all','all','negative'):('alarm',),
        ('all','all','pair'):('both_correct','positive_margin_higher','forced_gain'),
        ('all','same_first','pair'):('both_correct','positive_margin_higher','forced_gain'),
        ('full','all','block'):('three_forced',)}
    return v['metric'] in include.get(context,())


def export(key,kind,names):
    assert all(c.isalnum() or c=='_' for c in key) and len(set(names))==len(names)
    table={'ties':'arm.csv','operating':'arm.csv','threshold':'thresholds.csv','agreement':'arm.csv','binding':'arm.csv','budget':'policy.csv','actions':'policy.csv',
           'distribution':'permutations.csv','bound':'paired.csv','gate':'decomposition.csv','allocations':'assigned.csv'}[kind]
    rows=[v for d in labels(*names) for v in extract(d,table) if kind not in ('bound','binding') or binding(v)]
    if kind=='ties':
        rows=[v for v in rows if v['mode']=='tie_sensitivity' and v['subset']=='visible']
    if kind=='operating':
        rows=[v for v in rows if v['metric'] in ('both_images_two_orders','ranked_both_orders','both_images_mean','ranked_but_failed','alarm')]
    if kind=='agreement':
        rows=[v for v in rows if v['mode']=='agreement']
    assert rows and all(set(v)==set(rows[0]) for v in rows)
    out=EXP/f'results/{key}.csv'
    with out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(out,len(rows),digest(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('kind',choices=['ties','operating','threshold','agreement','binding','budget','actions','distribution','bound','gate','allocations'])
    parser.add_argument('names',nargs='+')
    args=parser.parse_args()
    export(args.key,args.kind,args.names)
