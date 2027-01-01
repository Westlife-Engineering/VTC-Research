"""Publish aggregate CSVs after verifying their immutable analysis receipt."""
import argparse
import csv
from pathlib import Path
import shutil

from publish import read,digest,table
from run_record import store

ALLOWED={'position.csv','arms.csv','pairs.csv','alarms.csv','effects.csv','agreement.csv',
         'gates.csv','overlap.csv','rescue_baselines.csv','silent_margins.csv','silent_trace.csv',
         'near_misses.csv','near_overlap.csv','type_distribution.csv','type_confusion.csv','votes.csv',
         'seeds.csv','seed-overlap.csv','condition-0.csv','condition-1.csv','condition-2.csv',
         'answer-changes.csv','arm-attribution.csv','pair-attribution.csv','location-transitions.csv',
         'following.csv','transitions.csv','calibration.csv','relationship.csv','relationship-summary.csv','trajectory.csv','gate-pairs.csv','components.csv',
         'joint-factors.csv','joint-factor-exceptions.csv','peak-margin.csv','peak-strata.csv',
         'direction-probe.csv','direction-margins.csv','repeated-interactions.csv','direction-source.csv','candidate-ties.csv'}


def export(source,dest,*,pairs=None):
    source,dest=Path(source),Path(dest)
    doc=read(source/'receipt.json')
    outputs=doc['outputs']
    for f,sha in outputs.items():
        if Path(f).name!=f or digest(source/f)!=sha:
            raise ValueError(f'changed analysis output {f}')
    if not set(outputs)&ALLOWED:
        raise ValueError('expected aggregate csv files')
    groups=doc['sources']
    if isinstance(groups[0],dict):
        groups=[groups]
    parents=[[str(p) for p in dict.fromkeys(Path(w['path']).parent for w in group)] for group in groups]
    available=set(map(tuple,doc.get('pairs',[])))
    # Some receipts bind a full pair table by digest, without duplicating the rows in JSON.
    if pairs and 'pairs' not in doc and 'pairs.csv' in outputs:
        with (source/'pairs.csv').open() as stream:
            available={(r['base'],r['other']) for r in csv.DictReader(stream)}
    want=set(map(tuple,pairs or []))
    if not want<=available:
        raise ValueError('requested pair absent')
    if want and 'repeated-interactions.csv' in outputs:
        raise ValueError('repeated interactions require the full signed contrast set')
    selected={n for pair in want for n in pair}
    dest.mkdir(exist_ok=False,parents=True)
    for f in sorted(set(outputs)&ALLOWED):
        if f in ('type_distribution.csv','type_confusion.csv'):
            if want:
                raise ValueError('type diagnostic pairs are published as a complete set')
            with (source/f).open() as stream:
                table(dest/f,[r for r in csv.DictReader(stream) if r['scope']=='all_products'])
            continue
        if not want:
            shutil.copyfile(source/f,dest/f)
            continue
        with (source/f).open() as stream:
            rows=csv.DictReader(stream)
            if 'base' in rows.fieldnames:
                keep=[r for r in rows if (r['base'],r['other']) in want]
                if {(r['base'],r['other']) for r in keep}!=want:
                    raise ValueError('missing contrast '+f)
            else:
                keep=[r for r in rows if r['arm'] in selected]
                if {r['arm'] for r in keep}!=selected:
                    raise ValueError('missing arm '+f)
            table(dest/f,keep)
    store(dest/'source.json',dict(source=str(source),receipt_sha256=digest(source/'receipt.json'),
        parents=parents,selection=sorted(want) if want else (
            'all products pooled for type breakdowns' if 'type_distribution.csv' in outputs else 'all aggregate rows'),split=doc['split'],
        settings={k:doc[k] for k in ('draws','seed','reorder','by','batch','threshold_source','bit_order','definitions',
                  'shapley_denominator','support_seed','near_tie_cutoff','condition','model_seed')
                  if k in doc},publisher_sha256=digest(Path(__file__)),
        outputs={p.name:digest(p) for p in sorted(dest.glob('*.csv'))}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--pairs',type=Path)
    a=parser.parse_args()
    export(a.source,a.destination,pairs=read(a.pairs) if a.pairs else None)
