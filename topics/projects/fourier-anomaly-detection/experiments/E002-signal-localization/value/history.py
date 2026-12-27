"""Audit published controls, geometry and supplementary evidence. No raw model data."""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from .development import checked

HERE=Path(__file__).resolve().parents[1]
BASE=HERE/'results'
E1=HERE.parent/'E001-resolution-sensitivity/results'
STUDIES=('','extension','postmap','frequency','late-cross','mechanism','sifting','dispersion','regrid','binding',
         'redistribution','harmonics','aggregation','ties','illumination','transfer')
SECONDARY=('cross-weights','fusion-check','grid-loss','parent-final','readout-check','migration')
GEOMETRY=[BASE/s/'geometry.csv' for s in ('P2b','P3')]
INDEX=[BASE/s/'evidence.json' for s in STUDIES+SECONDARY]
OTHER=[BASE/'fusion-check/interactions.csv',BASE/'readout-check/gates_corrected.csv',
       BASE/'grid-loss/gridloss_pairs.csv.gz',BASE/'sifting/remaining.csv',BASE/'binding/diagnostics/effects.csv.gz',
       BASE/'P3/tables/paired_metrics.csv.gz',BASE/'P3/weak_class_sensitivity.csv',
       *(BASE/x/'main.csv' for x in ('aggregation','ties','illumination')),
       *(BASE/'transfer'/x for x in ('primary.csv','means.csv','support.csv','classes.csv.gz','timing.csv',
              'high.csv','strata.csv.gz','transitions.csv','products.csv','ties.csv','decisions.json'))]
SOURCES=INDEX+GEOMETRY+OTHER+[E1/'tables/evidence.json']


def read(path):
    return json.loads(path.read_bytes())


def parents(sources):
    """Each table checked against its historical release. Keep E001 table provenance distinct."""
    ids=[]
    pins={}
    for file in INDEX:
        doc=read(file)
        if file.parent.name not in SECONDARY:
            ids.append(doc['run'])
        assert doc['run'] in ids
        for rel,fp in doc.get('published_sha256',doc.get('published',{})).items():
            pins[file.parent/rel]=fp
    assert len(set(ids))==len(ids)==len(STUDIES)
    vision=read(E1/'tables/evidence.json')['run_id']
    for p in set(sources):
        if p in INDEX:
            continue
        if E1 in p.parents:
            commit='970d749d34b866815169cec7f4c70072fa2914c6'
            rel=p.relative_to(HERE.parents[4]).as_posix()
            assert p.read_bytes()==subprocess.check_output(['git','show',commit+':'+rel],cwd=HERE),p
            continue
        checked(p,pins[p])
    records=[E1/'runs'/(vision+'.json')]+[BASE/'runs'/(r+'.json') for r in ids]
    for path in records:
        r=read(path)
        assert path.stem==r['run_id'] and r['status']=='passed'
    transfer=BASE/'transfer/evidence.json'
    registered=read(records[-1])
    assert registered['study']=='transfer' and registered['run_id']==read(transfer)['run']
    checked(transfer,registered['acceptance']['evidence_sha256'])
    return records


def build():
    geometry=[]
    for p in GEOMETRY:
        with p.open() as stream:
            rows=[r for r in csv.DictReader(stream) if int(r['area'])==10]
        assert len(rows)==3 and {r['method'] for r in rows}=={'gt','random','uniform'}
        for r in rows:
            assert float(r['actual'])<=.10
            assert int(r['tiny_region_draws_scored'])==(20 if r['method']=='random' else 1)*int(r['tiny_regions_scored'])
            geometry.append(dict(stage=p.parent.name,**r))
    with OTHER[0].open() as f:
        interactions=[r for r in csv.DictReader(f) if int(r['area'])==10]
    assert len(interactions)==32
    return dict(geometry=geometry,fusion_interactions=interactions)
