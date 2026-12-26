"""Close E001 provenance and locate the early dev readouts in the final P2b archive.

Read existing cross records by key only. Do not write new image-level data into
the P3 study. The overlap supplement is an exact view of P2b, never a new cohort.
"""
from __future__ import annotations
import sys
from pathlib import Path
import tempfile

import pandas as pd

from signalops import cross
from signalops.prepare import PARENT
from signalops.provenance import ROOT,HERE,checked,sha,read,write,new_id,t0,elapsed
from signalops.publish import output
from postmap.prepare import BASE,ANCHOR,archive
from postmap.late import closure,CROSS

FINAL = '5e636ef4b0c89e04d57de1c026c20b7da534d00d0d61ac851e63c611e023f18c'
MATRIX = 'e9639899a8b27700d5f7705c03606c8f400b75808215ee5720fc56d74adbf67a'
KEY = ['uid','arm','method','ref','comparison']
ROLES = ['category','arm','model_scale','model_role']
VIEW = ['comparison','arm']


def parent():
    end = read(checked(PARENT/'complete.json',FINAL))
    assert end['status']=='passed' and end['experiment_id']=='E001' and end['run_id']==PARENT.name
    assert set(end['stages'])=={'P1','P2a','P2b','P3'}
    for s,h in end['stages'].items():
        a = read(checked(PARENT/s/'accepted.json',h))
        assert a['status']=='passed' and a['stage']==s
    return end,read(checked(PARENT/'matrix.json',MATRIX))['stages']


def inspected(stage,source,hashes,stages,matrix):
    p = source/'cross.json'
    if stage=='P3':
        rec = closure()
    else:
        rec = read(checked(p,hashes[p.relative_to(BASE).as_posix()]))
        for f,h in rec['files'].items():
            checked(source/f,h)
    assert rec['status']=='passed' and rec['stage']==stage and not rec['e002_issues']
    assert rec['parent']['versions']['matrix_sha256']==MATRIX
    assert rec['parent']['versions']['parent_run']==PARENT.name
    assert rec['parent']['trace']['acceptance_sha256']==stages[stage]
    data = pd.read_pickle(source/'images.pkl')
    assert not data.duplicated(KEY).any() and rec['image_pairs']==len(data)
    scheduled = {(c,z['arm'],z['reference'],z['role']) for c,s in matrix[stage].items() for z in s['cases']}
    keys = pd.MultiIndex.from_frame(data[ROLES])
    exists = keys.isin(scheduled)
    assert data.loc[~exists,'model_status'].eq('readout_not_scheduled').all()
    assert data.signal_status.eq('success').all()
    for field in ('joint_success','paired_gate','spatial_success'):
        assert (data[field]==exists).all()
    assert int(exists.sum())==rec['joint_success']==rec['spatial_pairs']
    assert data.loc[exists,'model_status'].eq('success').all()
    agg = data.groupby(VIEW,sort=True).agg(images=('uid','nunique'),groups=('group','nunique'),
                    pairs=('uid','size'),joint=('joint_success','sum'),gates=('paired_gate','sum'),
                    spatial=('spatial_success','sum')).reset_index()
    agg['unscheduled'] = agg.pairs-agg.joint
    agg.insert(0,'stage',stage)
    info = dict(sha256=sha(p),file=str(p),pairs=len(data),scheduled=int(exists.sum()),
                unscheduled=int((~exists).sum()),source=rec['parent']['versions']['cross_sha256'])
    return info,agg,data if stage!='P3' else None


def exact(x,y):
    pd.testing.assert_frame_equal(x,y,check_exact=True,check_dtype=False)


def overlap(early,late,old_regions,new_regions):
    first = early.set_index(KEY,verify_integrity=True)
    view = late.set_index(KEY,verify_integrity=True).loc[first.index]
    assert view.joint_success.all() and view.spatial_success.all() and view.paired_gate.all()
    assert len(view)==63680 and early.uid.nunique()==398 and len(first)==len(view)
    # The signal's identity, geometry, gate, reference, score and windows must be bit-identical.
    upto = list(first.columns[:first.columns.get_loc('model_ref_uid')])
    exact(first[upto],view[upto])
    original = first.joint_success
    assert original.sum()==44576 and view.from_stage.eq('P2a').equals(original)
    assert view.from_stage.eq('P2b').equals(~original)
    # P2b carries two extra replay locators for already accepted P2a predictions.
    fields = [k for k in first if k not in ('replay_file','replay_sha256')]
    exact(first.loc[original,fields],view.loc[original,fields])
    observations = view.reset_index()
    regions = new_regions.merge(early[KEY],on=KEY,how='inner',validate='many_to_one')
    old = old_regions.set_index(KEY+['component'],verify_integrity=True)
    complete = regions.set_index(KEY+['component'],verify_integrity=True)
    assert len(old)==80752 and len(complete)==int(observations.regions.fillna(0).sum())
    exact(old,complete.loc[old.index])
    # Reconcile *all* new regions, grouping individually by method and image.
    counts = regions.groupby(KEY).size().reindex(view.index,fill_value=0)
    assert (counts==view.regions.fillna(0)).all()
    stage = observations.groupby(VIEW).agg(images=('uid','nunique'),groups=('group','nunique'),
                     pairs=('uid','size'),joint=('joint_success','sum'),gates=('paired_gate','sum'),
                     spatial=('spatial_success','sum')).reset_index()
    stage['unscheduled'] = 0
    stage.insert(0,'stage','P2a_view_of_P2b')
    _,transition = cross.resolution_transitions(observations)
    tables = dict(audit=cross.audit_summary(observations),
        complementarity=cross.location_summary(observations,regions),
        tiny_by_model_detection=cross.tiny_by_model_detection(observations),
        transitions=transition,normal_joint=cross.normal_joint(observations),
        thresholds=cross.threshold_readouts(observations))
    assert tables['audit'].jointly_successful.sum()==63680
    assert set(zip(transition.low,transition.high))==set(cross.TIER_PAIRS)
    counts = dict(images=early.uid.nunique(),groups=early.group.nunique(),pairs=len(view),
                  unchanged=int(original.sum()),added=int((~original).sum()),prior_regions=len(old),
                  complete_regions=len(complete),prior_signal_columns=len(upto),common_columns=len(fields))
    return tables,stage,counts


def run():
    assert ROOT.name=='20261226T022939Z-gpu41-35025f47a61042f78579df466355ae7f'
    start = t0()
    end,matrix = parent()
    hashes = archive()
    sources = dict(P2a=BASE/'stages/P2a/cross',P2b=BASE/'stages/P2b/cross-late',P3=CROSS)
    records,aggs,dev = {},[],{}
    for stage,d in sources.items():
        info,table,data = inspected(stage,d,hashes,end['stages'],matrix)
        records[stage] = info
        aggs.append(table)
        if data is not None:
            dev[stage] = data
        print(stage,info,flush=True)
    assert [v['unscheduled'] for v in records.values()]==[19104,29632,0]
    missing = dev['P2b'][~dev['P2b'].joint_success]
    assert missing.comparison.eq('alternate_reference_id').all() and set(missing.arm)=={'L','N'}
    assert set(missing.model_role)=={'ref2','ref3'}
    tables,agg,counts = overlap(dev['P2a'],dev['P2b'],
        *(pd.read_pickle(sources[s]/'regions.pkl') for s in ['P2a','P2b']))
    tables['availability'] = pd.concat([*aggs,agg],ignore_index=True)
    location = ROOT/'audits/parent-final'/new_id()
    location.mkdir(parents=True)
    export = HERE/'results/parent-final'
    with tempfile.TemporaryDirectory(dir=export.parent,prefix='.parent-') as temp:
        out = Path(temp)/'parent-final'
        raw = {}
        for k,v in tables.items():
            path = location/(k+'.csv')
            v.to_csv(path,index=False)
            raw[path.name] = sha(path)
            output(v,out/(k+('.csv.gz' if len(v)>100 else '.csv')))
        files = {p.name:sha(p) for p in sorted(out.iterdir())}
        record = dict(run=ROOT.name,base=BASE.name,parent=PARENT.name,stages=end['stages'],
               final=FINAL,matrix=MATRIX,anchor=ANCHOR,source=sha(HERE/'additional/finalparent.py'),
               records=records,counts=counts,published=files,raw=raw,role='P2a keyed view of P2b only')
        write(out/'evidence.json',record)
        if export.exists():
            assert {p.name for p in export.iterdir()}==set(files)|{'evidence.json'}
            for p in out.iterdir():
                checked(export/p.name,sha(p))
        else:
            out.rename(export)
    write(location/'receipt.json',dict(**record,status='passed',export=sha(export/'evidence.json'),
                                      cmd=sys.argv,execution=elapsed(start)))
    print('exact overlap',counts,location,flush=True)


if __name__=='__main__':
    run()
