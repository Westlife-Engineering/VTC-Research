"""P37 CPU scan of all registered tail scales and historical signals."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import os
import shutil
import time
import numpy as np

import sr_data as t
from sr_data import (HERE, ROOT, R, LOCK, OUT, TAG, LEVELS, RISK, CP, SPLITS, DS, LINES, FIELDS, WIDTH,
                     p, h, s, require, run_dir, digest, hashfile, load, checked_csv, END)
from sr_test import Witness

FILES = ('PLAN.md','sr_data.py','sr_test.py','sr_run.py','../threshold_surface/su_grid.py',
         '../threshold_surface/su_run.py','../threshold_surface/su_verify.py','../map_shape/shape.py',
         '../map_shape/measure.py','../adaptive/cache_maps.py','../severity/risk.py',
         '../risk_panorama/rp_data.py','../risk_crossing/rg_data.py','../gate_limits/switch_kernel.py',
         '../gate_limits/switch_kernel.cpp','../operations/control.py','../authority.py')
CTX = None


def definition():
    return dict(authorization=t.AUTH, code={k:hashfile(HERE/k) for k in FILES}, tables=list(FIELDS),
                sources={n:hashfile(run_dir(n)/'accepted.json') for n in [h.TAG,*[t.study.tag(*k) for k in SPLITS]]},
                control=list(t.REF), series=t.labels(), levels=list(LEVELS), actions=h.labels(),
                gain=list(t.GAIN), normal=t.study.check(), precision='uint32 joint runs and full FP64 ranks')


def check():
    old = load(LOCK)
    require(old['stamp'] == digest(old['spec']) == digest(definition()), 'P37 signed definition')
    return old['stamp']


def seal():
    require(not LOCK.exists() and not (R/'control'/(TAG+'-id')).exists(), 'fresh')
    t.parent.open_grid()
    spec = definition()
    blocks = t.prepare(t.parent.open_grid())
    rows = t.profile(blocks)
    data = t.inputs(blocks)
    for key in ('MS0298','MS0739', t.NAMES[-1]):
        guard = Witness(t.parent.open_grid()) if key in h.RISK else None
        row, grid, calls = t.tile(data, RISK.index(key), guard)
        require(guard is None or guard.matches == WIDTH, 'surface probes')
        print('signed test',key,inspect(row,len(grid)),calls,flush=True)
    require(spec == definition() and len(rows) == len(RISK), 'stable range')
    s.rs.fixed(LOCK,dict(stamp=digest(spec), spec=spec),False)
    print('sealed',check(),flush=True)


def tasks(axes=None):
    return [(tag,0,WIDTH) for tag in RISK]


def name(tag, a, b):
    require(a == 0 and b == WIDTH, 'tile span')
    return tag


def order():
    # Include earlier witnesses up front. Interleave historical and enlarged axes by a fixed permutation.
    first = [RISK.index(k) for k in (*h.RISK,'MS0060','MS0566','MS1339','mean4',t.NAMES[0],t.NAMES[-1])]
    return first + [int(i) for i in np.random.default_rng(42).permutation(len(RISK)) if i not in first]


def inspect(row, n):
    states = n*WIDTH*len(LINES)
    pos = row['change']
    frac = row['conditions']
    total = row['counts'].sum((0,1))
    require(row['counts'].shape == (WIDTH,len(LINES),len(FIELDS)) and
            len(pos) == len(frac) == len(row['decisions']) and pos[0] == 0 and pos[-1] < states and
            np.all(pos[1:] > pos[:-1]) and (pos % n == 0).sum() == WIDTH*len(LINES), 'run coverage')
    loc = ((row['u'].astype(np.int64)*len(LINES)+row['line'])*n+row['state'])
    require(np.all(loc[1:] > loc[:-1]) and np.all(loc < states) and len(loc) ==
            t.parent.count_hits(row,states) == total[FIELDS.index('spare_iso_omit')], 'P37 full state count')
    flag = frac[np.searchsorted(pos,loc,side='right')-1]
    require(np.all(flag&128) and np.array_equal((flag&256)>0,row['drop_fp']) and
            np.array_equal((flag&512)>0,row['drop_both']), 'P37 point flags')
    return dict(states=states,changes=len(pos),**dict(zip(FIELDS,total.tolist(),strict=True)))


def task(j):
    data, old, stamp, base, verify = CTX
    require(time.time() < END and shutil.disk_usage(R).free > 10*2**30, 'availability')
    start, before = time.time(), time.process_time()
    key = RISK[j]
    folder = base/'signals'/key
    path, receipt = folder/'cells.npz', folder/'accepted.json'
    if receipt.is_file() and not verify:
        prev = load(receipt)
        require(prev['stamp'] == stamp and prev['key'] == key and
                prev['archive'] == hashfile(path), 'resume tile order')
        return key,prev['statistics'],hashfile(receipt),0.
    guard = Witness(old) if key in h.RISK else None
    row, axis, calls = t.tile(data,j,guard)
    stats = inspect(row,len(axis))
    archive = p.compress(path,dict(**row,shared=axis),verify)
    stats.update(prior=guard.matches if guard is not None else 0,bytes=path.stat().st_size)
    used = load(receipt)['usage'] if verify else dict(start=start,end=time.time(),cpu=time.process_time()-before)
    s.rs.fixed(receipt,dict(stamp=stamp,key=key,statistics=stats,archive=archive,calls=calls,usage=used),verify)
    return key,stats,hashfile(receipt),time.time()-start


def rel(k):
    return 'risk-'+k[0]+'-'+k[1]


def run(workers,verify):
    global CTX
    stamp = check()
    old = t.parent.open_grid()
    blocks = t.prepare(old)
    rows = t.profile(blocks)
    data = t.inputs(blocks)
    base = run_dir(TAG) if verify else t.allocate(TAG,[run_dir(k).name for k in definition()['sources']],stamp=stamp)
    control = dict(run=base.name,stamp=stamp,config=hashfile(base/'config.json'),
                   datasets=load(old[0]/'inputs.json')['datasets'],
                   risk=checked_csv(OUT/'signals.csv',rows,verify),
                   axes={rel(k):s.rs.stable_array(base/(rel(k)+'.npy'),blocks[k],verify) for k in SPLITS},
                   cp=hashfile(old[0]/'axes.npz'),directions=checked_csv(OUT/'directions.csv',h.labels(),verify),
                   order=order())
    s.rs.fixed(base/'inputs.json',control,verify)
    stats, totals, receipts = Counter(), {}, {}
    begin = time.time()
    CTX = data,old,stamp,base,verify
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for i,(key,values,mark,elapsed) in enumerate(pool.imap_unordered(task,order()),1):
                stats.update(values)
                totals[key],receipts[key] = values, mark
                if i <= 10 or i % 10 == 0 or i == len(RISK):
                    print('signals',i,len(RISK),key,round(elapsed,2),round(time.time()-begin,1),
                          {k:stats[k] for k in ('states','raw','spare_iso_omit','drop_both','prior','bytes')},flush=True)
    finally:
        CTX = None
    require(stamp == check() and set(receipts)==set(RISK) and
            stats['states'] == sum(r['shared'] for r in rows)*WIDTH*len(LINES)
            and stats['prior'] == len(h.RISK)*WIDTH,'range complete')
    summary = checked_csv(OUT/'tiles.csv',[dict(key=k,**totals[k]) for k in RISK],verify)
    s.rs.fixed(base/'accepted.json',dict(run=base.name,stamp=stamp,inputs=hashfile(base/'inputs.json'),
               counts=dict(stats),receipts=receipts,summary=summary),verify)
    print('accepted',verify,stamp,dict(stats),flush=True)


def open_grid():
    base = run_dir(TAG)
    rec = load(base/'accepted.json')
    inputs = load(base/'inputs.json')
    require(rec['stamp'] == check() == inputs['stamp'] and inputs['config'] == hashfile(base/'config.json')
            and rec['run'] == base.name == inputs['run'] and set(rec['receipts']) == set(RISK)
            and rec['inputs'] == hashfile(base/'inputs.json') and inputs['order'] == order(), 'grid receipt')
    old = t.parent.open_grid()
    require(inputs['cp'] == hashfile(old[0]/'axes.npz'),'CP source')
    axes = {CP:np.asarray(LEVELS,np.float64)}
    blocks={}
    for key in SPLITS:
        path = base/(rel(key)+'.npy')
        require(inputs['axes'][rel(key)] == hashfile(path),'axis source')
        blocks[key] = np.load(path,mmap_mode='r',allow_pickle=False)
        ph,d=key
        axes[f'{CP}-{ph}-{d}'] = old[2][f'{CP}-{ph}-{d}']
        for j,tag in enumerate(RISK):
            axes[f'{tag}-{ph}-{d}'] = blocks[key][j]
    for j,tag in enumerate(RISK):
        axes[tag] = np.unique(np.r_[np.concatenate([blocks[k][j] for k in SPLITS]),np.inf])
    require(sum(len(axes[v]) for v in RISK)*WIDTH*len(LINES)==rec['counts']['states'],'axes aligned')
    return base,rec,axes


def read(grid,job,fields=None):
    base,rec,axes = grid
    key = name(*job)
    folder = base/'signals'/key
    path = folder/'accepted.json'
    meta = load(path)
    require(hashfile(path)==rec['receipts'][key] and meta['stamp']==rec['stamp'] and meta['key']==key
            and meta['archive']==hashfile(folder/'cells.npz'), 'range tile')
    with np.load(folder/'cells.npz',allow_pickle=False) as f:
        require(np.array_equal(f['shared'],axes[key]),'risk threshold reconstruction')
        return {k:f[k] for k in fields or f.files}


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=['seal','run','verify'])
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=args.workers<=40,'CPU only')
    t.install()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'range.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action=='seal':
            seal()
        else:
            run(args.workers,args.action=='verify')
