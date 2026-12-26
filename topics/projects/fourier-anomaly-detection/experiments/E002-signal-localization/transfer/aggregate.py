"""Join sealed predictions to GT once per category. Never run the scorer on a partial stage."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np
import pandas as pd

from redistribution.space import guard
from signalops.dispatch import active
from signalops.provenance import ARMS, HERE, ROOT, checked, digest, elapsed, new_id, read, sha, t0, write
from signalops.statistics import STRATA
from . import evaluate, shape, stage
from .worker import image

ST=stage.ST
SETS=['images','regions','classes','labels']


def label_rows(roster):
    """One texture cut from all calibration normals. No per-image routing."""
    texture={uid:shape.texture(np.asarray(image(r['frame']))) for uid,r in roster.items()}
    train=[texture[u] for u,r in roster.items() if r['role']=='cal']
    assert 19<=len(train)<=32
    cutoff=float(np.median(train))
    strata=defaultdict(int)
    for r in roster.values():
        if r['role']=='query':
            strata[r['group']]=max(strata[r['group']],2 if r['positive'] and not r['tiny'] else int(r['tiny']))
    rows=[]
    for uid,r in roster.items():
        if r['role']=='query':
            w,h=r['width'],r['height']
            rows.append(dict(uid=uid,db=r['db'],category=r['category'],group=r['group'],
                             stratum=STRATA[strata[r['group']]],positive=r['positive'],tiny=r['tiny'],
                             very_small=0<2000*r['pixels']<w*h,width=w,height=h,pixels=r['pixels'],
                             texture=texture[uid],texture_cut=cutoff,high_texture=texture[uid]>cutoff))
    return rows


def run_packet(args):
    guard()
    (cat,arm),folders,roster=args
    assert all(row['db']+'/'+row['category']==cat for row in roster.values())
    images,regions,classes=evaluate.packets(folders,roster)
    assert all(c['arm']==arm for c in classes)
    labels=label_rows(roster) if arm=='M' else []
    return typed_images(images),pd.DataFrame(regions),pd.DataFrame(classes),pd.DataFrame(labels)


def typed_images(rows):
    # A whole class may have no tiny images. Preserve undefined ranks as FP64 NaN.
    return pd.DataFrame(rows).astype({'auc_bg':float,'top01':float})


def inputs(round_name):
    fp=stage.validate(round_name)
    path=ST/round_name
    frozen=read(path/'frozen.json')
    for name,expected in frozen.items():
        checked(path/name,expected)
    jobs=stage.get_jobs(round_name,'quality')
    proof=read(path/'quality-accepted.json')
    assert fp==proof['protocol'] and stage.verify_jobs(jobs,'quality')==proof['receipts']
    roster,frames=stage.data()
    assert stage.plan(read(path/'lock.json'),roster,frames,'quality')==jobs
    groups=stage.classes(roster,round_name[0])
    for members in groups.values():
        for uid,row in members.items():
            row['frame']=frames[uid]
    folders=defaultdict(list)
    for job in jobs:
        folders[job['cat'],job['arm']].append(active(job))
    assert set(folders)=={(cat,a) for cat in groups for a in ARMS}
    return [(key,dirs,groups[key[0]]) for key,dirs in sorted(folders.items())]


def validate(sets,methods):
    img,reg,cls,lab=(sets[name] for name in SETS)
    assert len(lab)>0 and lab.uid.is_unique
    assert (lab['tiny']==((lab.pixels>0)&(400*lab.pixels<lab.width*lab.height))).all()
    assert (lab['positive']==(lab.pixels>0)).all()
    assert lab.groupby(['db','category','group']).stratum.nunique().eq(1).all()
    assert set(methods) and len(set(methods))==len(methods)
    panels=len(ARMS)*len(methods)
    for data,keys in [(img,['uid']),(reg,['uid','component']),(cls,['db','category'])]:
        key=keys+['arm','method']
        assert data[key].notna().all().all() and not data.duplicated(key).any()
        assert set(data.method)==set(methods) and set(data.arm)==set(ARMS)
        assert data.groupby(keys).size().eq(panels).all()
    assert set(img.uid)==set(lab.uid)
    assert set(reg.uid)==set(lab.loc[lab.tiny,'uid'])
    assert set(zip(cls.db,cls.category))==set(zip(lab.db,lab.category))
    groups=lab.groupby(['db','category'])
    ref=pd.DataFrame(dict(n=groups.size(),pixels=(lab.height*lab.width).groupby([lab.db,lab.category]).sum(),
                          positive=groups.pixels.sum()))
    counts=cls.set_index(['db','category'])[['n','pixels','positive']]
    assert (counts==ref.reindex(counts.index)).all().all()
    assert cls.ap.between(0,1).all() and np.isfinite(cls.threshold).all()
    labels=lab.set_index('uid').reindex(img.uid)
    assert np.isfinite(img[['threshold','score']]).all().all()
    assert img.empty is False and img['empty'].isin((0,1)).all()
    assert img.opened.isin((0,1)).all() and (img.opened==(img.score>img.threshold)).all()
    for col in ['coverage','miss','region_miss','first','cov5','cov20','auc_bg','top01']:
        mask=labels['tiny' if col in ('auc_bg','top01') else 'positive'].to_numpy()
        assert np.array_equal(img[col].notna(),mask)
        assert img.loc[mask,col].between(0,1).all()
    assert (img['first'].fillna(0)<=img['coverage'].fillna(0)).all()
    assert reg[['covered','miss']].isin([0,1]).all().all() and (reg.covered+reg.miss<=1).all()
    for name in ('auc_bg','top01'):
        assert reg[name].between(0,1).all()
    keys=['uid','arm','method']
    target=img[img.uid.isin(reg.uid)].set_index(keys).sort_index()
    grouped=reg.groupby(keys)
    assert grouped.size().index.equals(target.index)
    for col,summary in [('coverage',grouped.covered.mean()),('miss',grouped.miss.min()),
                        ('region_miss',grouped.miss.mean()),('auc_bg',grouped.auc_bg.mean()),
                        ('top01',grouped.top01.mean())]:
        np.testing.assert_allclose(summary,target[col],rtol=0,atol=1e-14)
    assert (grouped.pixels.sum().to_numpy()==lab.set_index('uid').pixels.reindex(
            target.index.get_level_values('uid')).to_numpy()).all()


def code():
    return {s:sha(HERE/'transfer'/s) for s in ['evaluate.py','aggregate.py','shape.py','worker.py','pixels.py']}


def panels(round_name):
    path=ST/round_name
    record=read(path/'score-accepted.json')
    assert record['protocol']==stage.validate(round_name)
    assert code()==record['code'] and record['receipt']==sha(path/'quality-accepted.json')
    return {k:pd.read_pickle(checked(path/record['attempt']/(k+'.pkl'),record['files'][k])) for k in SETS}


def score(round_name,workers):
    clock=t0()
    path=ST/round_name
    assert not (path/'score-accepted.json').exists()
    jobs=inputs(round_name)
    label=new_id()
    folder=path/label
    folder.mkdir()
    state=dict(protocol=stage.validate(round_name),code=code(),receipt=sha(path/'quality-accepted.json'),
               attempt=label,source=stage.snapshot(label)['source'],workers=workers)
    write(folder/'start.json',state)
    arrays=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for i,pack in enumerate(pool.map(run_packet,jobs),1):
            for k,v in zip(SETS,pack,strict=True):
                if len(v):
                    arrays[k].append(v)
            if i%8==0:
                print('replayed',i,'/',len(jobs),flush=True)
    sets={k:pd.concat(arrays[k],ignore_index=True) for k in SETS}
    del arrays
    validate(sets,sum(read(path/'lock.json')['packs'],[]))
    files={}
    for k,df in sets.items():
        target=folder/(k+'.pkl')
        df.to_pickle(target)
        files[k]=sha(target)
    assert code()==state['code'] and stage.validate(round_name)==state['protocol']
    result=dict(**state,files=files,rows={k:len(d) for k,d in sets.items()},time=elapsed(clock))
    write(folder/'verified.json',result)
    stage.once(path/'score-accepted.json',result)
    print('accepted',round_name,result['rows'],digest(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=stage.STAGES)
    parser.add_argument('--workers',type=int,default=10)
    args=parser.parse_args()
    score(args.stage,args.workers)
