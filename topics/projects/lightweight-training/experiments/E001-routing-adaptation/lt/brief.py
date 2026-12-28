"""Generate compact, keyed evidence from registered score-only Runs, without selecting winners."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .records import EXP, REGISTER, labels, read, digest


def extract(d):
    item = read(REGISTER/(d.name+'.json'))
    assert item['kind']=='score-only' and item['status']=='passed'
    evidence = read(d/'evidence.json')
    assert digest(d/'evidence.json') == item['evidence'][0]['sha256']
    assert digest(d/'score'/'summary.json') == evidence['score/summary.json']['sha256']
    summary = read(d/'score'/'summary.json')
    file = d/'score'/'arm.csv'
    assert digest(file) == summary['outputs'][file.name]
    by = defaultdict(dict)
    with file.open() as f:
        for v in csv.DictReader(f):
            key = v['adapter'], v['route']
            ref = v['mode'],v['subset'],v['field'],v['metric']
            assert ref not in by[key]
            by[key][ref] = float(v['value']), int(v['n'])
    for arm in summary['arms']:
        data = by[arm['adapter'],arm['route']]
        assert arm['greedy_conflicts'] == 0
        row = dict(label=item['label'],run=d.name,panel='/'.join(item['split']),
                   shot=summary['panel']['shot'],adapter=arm['adapter'],route=arm['route'])
        row.update({k:arm[k] for k in ('kq_min','kq_mean','kq_max','kr_mean','kextra_mean')})
        if summary['panel']['shot']=='mixed':
            row.update(shot=arm['shot'], reference_slots='/'.join(map(str,arm['slots'])),
                       kr_per_slot='/'.join(map(str,arm['kr'])), weights_adapter=arm['weights_adapter'],
                       format_diagnostic=arm['format_diagnostic'], length_mean=round(arm['length_mean'],6))
        for subset in ('all','visible','normal','invisible','tiny'):
            row['n_'+subset] = data[('first',subset,'vis','accuracy')][1]
        for subset, fields in (('all',('vis','type','loc','binding','singles','all_fields')),
                               ('visible',('vis','type','loc','binding','type_loc','singles','all_fields')),
                               ('tiny',('vis','type','loc','binding','singles')),
                               ('normal',('vis',)), ('invisible',('vis',))):
            for field in fields:
                metric = 'alarm' if subset in ('normal','invisible') else 'accuracy'
                ref = 'first',subset,field,metric
                name = f'{subset}_{field}_{metric}'
                row[name] = row[name+'_n'] = ''
                if ref in data:
                    x,n = data[ref]
                    row[name] = round(x*n)
                    row[name+'_n'] = n
        for field in ('loc','type','type_loc'):
            ref = 'constrained','visible',field,'specific_top1'
            name = f'visible_{field}_concrete'
            row[name] = row[name+'_n'] = ''
            if ref in data:
                x,n = data[ref]
                row[name] = round(x*n)
                row[name+'_n'] = n
        for subset in ('normal','invisible','both'):
            ref = 'margin','visible_vs_'+subset,'vis','auroc'
            row['auc_vs_'+subset] = round(data[ref][0],7) if ref in data else ''
        row['invalid_questions'] = sum(round(x*n) for (mode,subset,field,metric),(x,n) in data.items()
                                       if mode=='first' and subset=='all' and metric=='invalid')
        yield row


def write(name, runs):
    out = EXP/'results'/f'{name}.csv'
    table = [r for d in labels(*runs) for r in extract(d)]
    assert len({(v['run'],v['adapter'],v['route']) for v in table})==len(table)
    with out.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    print(out,len(table),digest(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('table')
    ap.add_argument('runs', nargs='+')
    args = ap.parse_args()
    write(args.table,args.runs)
