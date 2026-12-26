"""Class-level GT join after sealing. Exact image/component controls and independent replay."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import sys

import numpy as np
import pandas as pd

from signalops.audit import mask_check
from signalops.dispatch import active
from signalops.provenance import BASE as PRIMARY_METHODS
from signalops.pixels import sealed_predictions
from signalops.prepare import identities,data
from signalops.provenance import ROOT, ARMS, sha, digest, checked, read, write, new_id, elapsed, t0
from signalops.score import image_info, components, controls, visible_metrics
from signalops.validate import threshold
from signalops.windows import AREAS
from .prepare import BASE
from .catalog import CONTROLS, OUTPUTS
from .runner import STUDY, require, snapshot, plans

KEYS = ['arm','method','ref','area','hot']
COLS = [*KEYS,'x1','y1','x2','y2','side','window1','window2','ties1','ties2','score','threshold','opened','empty','seed']
PROBS = ['coverage','miss','region_miss','first','weighted','covered_pixels']
GEOMETRY = ('uniform','random','gt')


def gather(cfg,jobs,cuts):
    frames = {u:[] for u in cfg['queries']}
    pixel,cals,exposure = [],[],{}
    for j in jobs:
        path = active(j)
        req,records = sealed_predictions(path)
        nq = len(req['support'])
        calibrated,queries = records[:nq], records[nq:]
        assert [r['uid'] for r in queries]==cfg['queries']
        assert [r['uid'] for r in calibrated]==cfg['cal']
        assert not set(cfg['queries']).intersection(cfg['cal'])
        a = j['arm']
        k = len(req['reference'])
        ref = 'main' if k<=1 else f'K{k}'
        info = dict(category=j['cat'],db=cfg['db'],arm=a,ref=ref)
        p = read(path/'pixel.json')
        assert p['seal']==sha(path/'seal.json')
        for m in req['methods']:
            cut = cuts[a][m]
            assert cut==threshold([r['scores'][m] for r in calibrated])
            pixel.append(dict(**info,method=m,ap=p['ap'][m],pixels=p['pixels'],positive=p['positive'],
                              images=p['n'],gt=p['gt'],task=j['task']))
            cals.append(dict(**info,method=m,threshold=cut,n=nq,order=(95*(nq+1)+99)//100,
                             uid_list=digest(cfg['cal']),refs=digest(req['reference'])))
        for q in queries:
            uid = q['uid']
            if j['op']=='BlockPC':
                diag = q['meta']['diagnostics']
                exposure[uid,a] = req['size'],diag['exposed_xyxy'],diag['fallback_blocks'],diag['tests']
            for m,r in q['methods'].items():
                cut = cuts[a][m]
                for b,hot,x,y,xx,yy,s,v1,v2,t1,t2 in r['windows']:
                    frames[uid].append((a,m,ref,b,hot/10,x,y,xx,yy,s,v1,v2,t1,t2,r['score'],cut,
                                        int(r['score']>cut),int(r['empty']),-1))
    return frames,pixel,cals,exposure


def region_rows(base,gt,covered,first):
    blocks = []
    use = base[[*KEYS,'uid']].reset_index(drop=True)
    random = use.method.eq('random')
    for j,(meta,_) in enumerate(gt):
        block = use.copy()
        n = meta['pixels']
        block['component'] = meta['component']
        block['pixels'] = n
        block['covered'] = covered[:,j]
        block['first_covered'] = first[:,j]
        block['ratio'] = block['covered']/n
        block['ge50'] = (2*block.covered>=n).astype(float)
        block['untouched'] = (block.covered==0).astype(float)
        block['draws'] = 1
        averaged = block[random].groupby([*KEYS,'uid','component','pixels'],as_index=False).mean(numeric_only=True)
        averaged['draws'] = 20
        blocks.extend((block[~random],averaged))
    return blocks


def exposed_pixels(item,gt):
    (ew,eh),rects,failed,total = item
    h,w = gt.shape
    yy,xx = np.nonzero(gt)
    x = (2*xx+1)*ew//(2*w)
    y = (2*yy+1)*eh//(2*h)
    hit = np.zeros(len(x),dtype=bool)
    for l,t,r,b in rects:
        assert 0<=l<r<=ew and 0<=t<b<=eh
        hit |= (l<=x)&(x<r)&(t<=y)&(y<b)
    return dict(exposed=int(hit.sum()),positive=int(len(x)),fallback_blocks=failed,blocks=total)


def score_category(arg):
    cat,cfg,jobs,cuts,tmp,methods = arg
    rows = identities()
    frames,pixel,cals,exposure = gather(cfg,jobs,cuts)
    kinds = {}
    gt_digest = hashlib.sha256()
    for u in cfg['queries']:
        r = rows[u]
        assert r['role']=='dev' and r['category']==cat
        kinds[r['group']] = r['group_stratum']
        gt_digest.update(f"{u}/{r['mask_sha256']}/{r['mask_pixels']}\n".encode())
    assert all(p['gt']==gt_digest.hexdigest() for p in pixel)
    lists = dict(roster=[],roi=[],exposure=[],images=[],regions=[],random=[])
    for uid in cfg['queries']:
        row = rows[uid]
        w,h = row['width'],row['height']
        mask = data.load_mask(row)
        gt = components(mask)
        assert bool(gt)==bool(row['label'])
        info = image_info(row,uid,gt,kinds)
        lists['roster'].append(info)
        for meta,_ in gt:
            lists['roi'].append(dict(uid=uid,**meta))
        for a in ARMS:
            if (uid,a) in exposure:
                lists['exposure'].append(dict(arm=a,**info,**exposed_pixels(exposure[uid,a],mask)))
        records = frames[uid]
        assert len(records)==len(methods)*len(ARMS)*len(AREAS)
        for m,area,loc,seed in controls(uid,w,h,gt,AREAS):
            for a in ARMS:
                records.append((a,m,'main',area,1.,*loc,None,None,None,None,None,None,None,None,seed))
        base = pd.DataFrame.from_records(records,columns=COLS)
        base['uid'] = uid
        base['actual'] = 2*base.side.pow(2)/(w*h)
        metrics,covered,first = visible_metrics(gt,base[['x1','y1','x2','y2','side']].to_numpy())
        for key,val in metrics.items():
            base[key] = val
        rand = base.seed.ge(42)
        lists['random'].append(base[rand])
        rnd = base[rand].groupby(KEYS,as_index=False)[[*PROBS,'actual']].mean()
        rnd['uid'] = uid
        lists['images'].extend((base[~rand].drop(columns='seed'),rnd))
        if gt:
            lists['regions'].extend(region_rows(base,gt,covered,first))
        if row['tiny']:
            # Every actual pair, including random seed draws. Independent sparse graph GT.
            direct = base[['x1','y1','x2','y2','side',*PROBS]].copy()
            direct['regions'] = len(gt)
            direct['pixels'] = row['mask_pixels']
            mask_check((uid,direct))
    for name,items in {**lists,'pixel':pixel,'thresholds':cals}.items():
        if name in ('images','regions','random'):
            table = pd.concat(items,ignore_index=True)
        else:
            table = pd.DataFrame(items)
        table.to_pickle(tmp/f'{cat}-{name}.pkl')
    print('scored',cat,len(lists['roster']),len(lists['roi']),flush=True)
    return [*lists,'pixel','thresholds']


def reproduce_controls(images,controls):
    src = checked(BASE/'stages/P2b/scored/images.pkl','4189083e6c1954567f0772a0fb671aff481ade3c11bfc6cbba26460a6a194188')
    parent = pd.read_pickle(src)
    ids = set(images.uid)
    # AP is recomputed on this run's cohort. It may differ with the same continuous maps.
    keys = ['uid',*KEYS]
    fields = ['x1','y1','x2','y2','side','window1','window2','ties1','ties2','score',
              'threshold','opened','empty','coverage','miss','weighted','region_miss','first','actual']
    def rows(table):
        mask = (table.ref.eq('main') & table.uid.isin(ids) & table.method.isin([*controls,*GEOMETRY])
                & table.hot.eq(1) & table.area.isin([5,10,20]))
        # Original P2b auxiliary control maps only had the primary area.
        mask &= table.area.eq(10) | table.method.isin([*PRIMARY_METHODS,*GEOMETRY])
        return table[mask].set_index(keys,verify_integrity=True)[fields].sort_index()
    a,b = rows(images),rows(parent)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=True,check_index_type=False)
    count = (len(GEOMETRY)+len(set(controls)&set(PRIMARY_METHODS)))*len(AREAS)
    count += len(set(controls)-set(PRIMARY_METHODS))
    assert len(a)==len(ids)*count*len(ARMS)
    return {'parent':str(src),'sha256':sha(src),'exact_rows':len(a),'columns':fields}


def join(pool,jobs,controls,methods,out,cert,root,workers=7):
    out.mkdir(parents=True,exist_ok=True)
    cuts = read(checked(root/'thresholds.json',cert['thresholds']))
    assert {j['task']:sha(active(j).parent/'accepted.json') for j in jobs}==cert['tasks']
    with TemporaryDirectory(dir=ROOT/'tmp') as tmpdir:
        tmp = Path(tmpdir)
        work = [(c,cfg,[j for j in jobs if j['cat']==c],cuts[c],tmp,list(methods)) for c,cfg in pool.items()]
        with ProcessPoolExecutor(workers) as executor:
            names = list(executor.map(score_category,work))
        assert all(n==names[0] for n in names)
        files = {}
        for name in names[0]:
            table = pd.concat([pd.read_pickle(tmp/f'{cat}-{name}.pkl') for cat in pool],ignore_index=True)
            if name=='roster':
                assert table.uid.is_unique and set(table.uid)=={u for cfg in pool.values() for u in cfg['queries']}
                roster = table
            elif name=='images':
                table = table.merge(roster,on='uid',validate='many_to_one')
                assert not table.duplicated(['uid','arm','method','area','hot']).any()
                assert table.loc[table.kind.ne('normal'),'coverage'].notna().all()
                assert table.loc[table.kind.eq('normal'),'coverage'].isna().all()
                assert table.loc[table.method.isin(methods),'threshold'].notna().all()
                assert len(table)==len(roster)*(len(methods)+3)*len(ARMS)*len(AREAS)
                assert set(table.method)==set(methods)|set(GEOMETRY)
                reproduced = reproduce_controls(table,controls)
                print('exact parent replay',reproduced['exact_rows'],'image metrics',len(table),flush=True)
            elif name=='regions':
                assert not table.duplicated(['uid','component','arm','method','area','hot']).any()
                assert table.ratio.between(0,1).all()
                assert len(table)==roster.regions.sum()*(len(methods)+3)*len(ARMS)*len(AREAS)
            if name in ('images','regions','random'):
                path = out/(name+'.pkl')
                table.to_pickle(path)
            else:
                path = out/(name+'.csv')
                table.to_csv(path,index=False)
            files[path.name] = sha(path)
    return dict(files=files,reproduced=reproduced,n=len(roster),tiny=int(roster.kind.eq('tiny').sum()),
                groups=int(roster.group.nunique()),regions=int(roster.regions.sum()))


def main():
    start = t0()
    src = snapshot(new_id())
    cert = require('quality')
    pool = read(ROOT/'meta/pool.json')
    out = STUDY/'scored'
    result = join(pool,plans('quality'),CONTROLS,OUTPUTS,out,cert,STUDY)
    write(out/'score.json',dict(**result,execution=elapsed(start),cmd=sys.argv,protocol=cert['protocol'],source=src))
    print({k:v for k,v in result.items() if k not in ('files','reproduced')},flush=True)


if __name__=='__main__':
    main()
