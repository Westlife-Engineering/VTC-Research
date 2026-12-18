"""P25 PLAN §3. Re-score the five P23 signals on exactly the 86 P25 endpoints."""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from pathlib import Path
from types import FunctionType
import fcntl
import multiprocessing as mp
import os
import shutil
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'host_frontier'))
import hf_report as h
from hf_report import (DS, SIGNALS, REF, V, M, K, R, SIZE, TOL, require, hashfile,
                       load, digest, checked_csv, run_dir, hf, co, hc, s, p)
from extension.residual_scale import rs_assess as static, rs_effects as fx

ROOT = R/'extension/residual_scale/switch'
OUT = HERE/'results/switch'
ROOT_LOCK = ROOT/'spec.json'
BATCH = hf.BATCH
STATES = (('off','base'),('fixed','base'),('fixed','rank'),('linear','base'),('linear','rank'))
LABELS = dict(zip(STATES, ('ZO','FO','FR','LO','LR'), strict=True))
ARMS = (fx.ZERO, *(fx.CELL[(v, *e)] for v in fx.LEVELS for e in STATES))
NAMES = (*ARMS, *REF)
PAIRS = tuple(permutations(ARMS, 2))
NUM = {pair:i for i,pair in enumerate(PAIRS)}
IDS = np.array([[ARMS.index(a),ARMS.index(b)] for a,b in PAIRS], np.int32)
SLICES = tuple((a, min(len(PAIRS), a+BATCH)) for a in range(0,len(PAIRS),BATCH))
ANCHORS = tuple(a for a in ARMS if a in hf.ARMS)
OLD = {NUM[q]:hf.NUM[q] for q in permutations(ANCHORS,2)}
PH = ('cal','test')
require(set(ANCHORS)==set(static.rs_routes.ANCHORS) and len(OLD)==210 and
        len(ARMS)==86 and set(ARMS)==set(fx.ENDPOINTS) and REF==fx.CONTROLS and
        len(NAMES)==len(set(NAMES))==110 and len(NUM)==7310 and
        SIGNALS==('P4','MS0740','MS0165','MS0924','mean4') and
        SIZE==16400 and len(SLICES)==77,'P25 switch domain')
KERNEL = FunctionType(co.compute.__code__, dict(vars(co), IDS=IDS), 'score', co.compute.__defaults__)
CTX = None


def describe(i):
    a,b = PAIRS[i]
    x,y = (fx.SPECS[u] for u in (a,b))
    low,high = x['lam'],y['lam']
    l,r = (LABELS[u['b'],u['c']] for u in (x,y))
    family = ('state' if low==high else 'lambda' if l==r else 'joint')
    return dict(pair=i,low=a,high=b,lam_low=low,lam_high=high,mode_low=l,mode_high=r,
                family=family,way=('up' if low<high else 'down' if low>high else 'level'),
                reverse=NUM[b,a],old=OLD.get(i,-1))


def spec():
    return dict(phase='P25 PLAN 3', static=static.check(), reference=hc.check(),
                panels=hashfile(h.BUNDLE/'accepted.json'), signals=list(SIGNALS),
                directions=digest([describe(i) for i in range(len(PAIRS))]),
                endpoints=list(ARMS), controls=list(REF), conditions=list(h.PANEL),
                paired_sources=[static.plan.tag(ph,d) for d in DS for ph in PH],
                code={k:hashfile(HERE/k) for k in ('PLAN.md','rs_switch.py','rs_switch_report.py',
                      'SWITCH.md','test_rs_switch.py','../host_frontier/hf_report.py')},
                slices=len(SLICES),size=SIZE,states=len(PAIRS)*len(SIGNALS)*SIZE)


def historical(mark,signal):
    (root,ack,z,ix,stat), data = h.read(mark,signal)
    pick = np.array(list(OLD.values()))
    prev = {k:data[k][pick] for k in ('summary','control','counts','runs','histogram')}
    rows = np.flatnonzero(np.isin(data['line'],pick))

    mapping = {old:new for new,old in OLD.items()}
    lines = np.array([mapping[j] for j in data['line'][rows]],int)
    order = np.lexsort((data['state'][rows],lines))
    keep = {k:data[k][rows[order]] for k in ('state','rule','diagnoses',V+'_held',M+'_held',
            *(d+'_'+v for d in DS for v in ('counts','rank')))}
    keep['line'] = lines[order]
    return z,ix,stat,prev,keep


def valid_overlap(q,first,stop,prev,keep):
    pairs = np.array(list(OLD))
    rows = np.flatnonzero((first<=pairs)&(pairs<stop))
    if not len(rows):
        return 0
    for k,v in prev.items():
        require(np.array_equal(q[k][pairs[rows]-first],v[rows]), 'P25 historical '+k)
    take = np.flatnonzero(np.isin(q['line'],pairs[rows]))
    old = np.flatnonzero((first<=keep['line']) & (keep['line']<stop))
    for k,v in keep.items():
        a,b = q[k][take],v[old]
        require(a.shape==b.shape and (np.allclose(a,b,atol=TOL,rtol=0) if v.dtype.kind=='f'
                                     else np.array_equal(a,b)), 'P25 prior success '+k)
    return len(rows)


def inputs(meta, old_only):
    data, scale, book, fixed, ref = {}, {}, {}, {}, {}
    names = (*ANCHORS,*REF) if old_only else NAMES
    stamp = static.plan.read(static.LOCK)['definition']['protocol']
    def frame(d,ph):
        q,z,previous = hf.w.read(d,ph)
        if old_only:
            return q,z,previous
        sample,x = static.matrices(ph,d,stamp)
        require(q==sample and np.array_equal(x[:,[static.ARMS.index(a) for a in hf.ARMS]],
                np.column_stack([previous[a] for a in hf.ARMS])), 'P25 earlier scores')
        if ph=='cal':
            static.thresholds(d,(sample,x),stamp)
        return q,z,{a:x[:,static.ARMS.index(a)] for a in NAMES}
    for d in DS:
        data[d],book[d] = hf.load_products(d,names,reader=frame)
        scale[d] = hf.rounded(data[d])
        fixed[d],ref[d] = hf.static(d,data[d],names)
    ctx = hf.exact_base(data[K],names), hf.exact_base(scale[K],names)
    for j,exact in enumerate(ctx):
        require(np.allclose([n/exact[5] for n in exact[4]],ref[K]['ap'][j],atol=TOL,rtol=0),
                'KSDD2 integer AP')
    grids = hf.axes(data)
    history = {}
    for sig,(z,_,ix) in grids.items():
        old,indices,limits,prior,passed = historical(meta['reference'],sig)
        require(np.array_equal(z,old) and all(np.array_equal(ix[d],indices[d])for d in DS),
                'P25 original P23 thresholds')
        for d in DS:
            left = fixed[d][[names.index(a)for a in (*ANCHORS,*REF)]]
            right = limits[d][[list(dict.fromkeys((*hf.ARMS,*REF))).index(a)for a in (*ANCHORS,*REF)]]
            require(np.allclose(left,right,atol=TOL,rtol=0),'P25 historical static')
        history[sig] = prior,passed
    return (data,scale,book,fixed,ref,grids,None,ctx), history


def proof_only(definition):
    ctx,history = inputs(definition,True)
    pairs = tuple(PAIRS[j] for j in OLD)
    ids = np.array([(ANCHORS.index(a),ANCHORS.index(b))for a,b in pairs],np.int32)
    old_kernel = FunctionType(co.compute.__code__,dict(vars(co),IDS=ids),'prior',co.compute.__defaults__)
    for sig in SIGNALS:
        # P26 has already measured these 210 rows. Only read back signed results.
        arrays,_ = old_kernel(ctx,sig,0,4,True,False)
        q = h.compact(arrays,4,ctx[5][sig][2])
        for key,vals in history[sig][0].items():
            require(np.array_equal(q[key],vals[:4]),'P25 prior-only '+key)
        print('prior check',sig,flush=True)


def piece(task):
    sig,a,b = task
    ctx,history,stamp,verify = CTX
    path = ROOT/sig/f'{a:05d}.npz'
    tic = time.perf_counter()
    cpu = time.process_time()
    require(shutil.disk_usage(R).free >= 10*2**30,'shared disk floor')
    arrays, stats = KERNEL(ctx,sig,a,b,True,False)
    q = h.compact(arrays,b-a,ctx[5][sig][2])
    q['line'] += a
    q['segments'][:,0] += a
    stats['historical'] = valid_overlap(q,a,b,*history[sig])
    require(all(q['counts'][:,j].sum()==stats[k]for j,k in enumerate(h.PANEL)if k in stats),
            'P25 passage counts')
    packed = {k:v for k,v in arrays.items()if k.endswith(('_first','_values'))}
    packed.update({'native_'+k:v for k,v in arrays.items()if k.endswith(('_counts','_rank'))})
    packed.update(q)
    proof = p.compress(path,packed,verify)
    file = path.with_suffix('.json')
    used = load(file)['usage'] if file.exists() else dict(cpu=time.process_time()-cpu,wall=time.perf_counter()-tic)
    s.rs.fixed(file,dict(stamp=stamp,signal=sig,first=a,stop=b,stats=stats,sha256=proof,
                        size=path.stat().st_size,usage=used),verify)
    return sig,a,hashfile(file),stats


def receipts(definition):
    return {v:hashfile(run_dir(v)/'accepted.json')for v in definition['paired_sources']}


def execute(definition,workers,verify):
    global CTX
    parents = receipts(definition)
    ctx,history = inputs(definition,False)
    stamp = digest(dict(definition=definition,receipts=parents))
    grid = {sig:v[0] for sig,v in ctx[5].items()}
    for sig,(_,native,ix) in ctx[5].items():
        grid.update({sig+'_'+d:native[d] for d in DS})
    grid.update({d+'_static':ctx[3][d] for d in DS})
    checksum = p.compress(ROOT/'axes.npz',grid,verify)
    CTX = ctx,history,stamp,verify
    pieces = {sig:{} for sig in SIGNALS}
    totals = Counter()
    jobs = [(sig,a,b)for a,b in SLICES for sig in SIGNALS]
    with mp.get_context('fork').Pool(workers) as pool:
        for j,(sig,a,proof,stats) in enumerate(pool.imap_unordered(piece,jobs),1):
            require(str(a) not in pieces[sig],'P25 duplicate switch partition')
            pieces[sig][str(a)] = proof
            totals.update(stats)
            if j<4 or j%15==0 or j==len(jobs):
                print('P25 readout',j,len(jobs),dict(totals),flush=True)
    require(totals['states']==definition['states']==599420000 and totals['historical']==1050
            and totals['expanded']==totals['raw'] and spec()==definition and parents==receipts(definition),
            'P25 complete switch analysis')
    proof = dict(stamp=stamp,receipts=parents,axes=checksum,meta=ctx[2],stats=dict(totals),pieces=pieces)
    s.rs.fixed(ROOT/'accepted.json',proof,verify)
    print('P25 signed',verify,stamp,totals,flush=True)


def validate(definition):
    proof = load(ROOT/'accepted.json')
    require(proof['receipts']==receipts(definition) and
            proof['stamp']==digest(dict(definition=definition,receipts=proof['receipts'])) and
            hashfile(ROOT/'axes.npz')==proof['axes'],'P25 switch source changed')
    return proof


def read(sig,proof):
    blocks = []
    for a,b in SLICES:
        f = ROOT/sig/f'{a:05d}.npz'
        rec = load(f.with_suffix('.json'))
        require(rec['stamp']==proof['stamp'] and rec['signal']==sig and rec['first']==a and
                rec['stop']==b and rec['sha256']==hashfile(f) and
                proof['pieces'][sig][str(a)]==hashfile(f.with_suffix('.json')),'P25 switch shard')
        with np.load(f,allow_pickle=False)as obj:
            blocks.append({k:obj[k] for k in obj if not k.endswith(('_first','_values')) and not k.startswith('native_')})
    q = {k:np.concatenate([v[k]for v in blocks])for k in blocks[0]}
    with np.load(ROOT/'axes.npz')as axes:
        z = axes[sig]
    q['segments'],q['width'] = h.validate_spans(z,q['segments'],q['counts'])
    return z,q


def main():
    args = ArgumentParser()
    args.add_argument('command',choices=('check','seal','score','report'))
    args.add_argument('--workers',type=int,default=8)
    args.add_argument('--verify',action='store_true')
    arg = args.parse_args()
    require(1<=arg.workers<=16 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','P25 CPU analysis only')
    hf.install()
    root = spec()
    if arg.command=='check':
        proof_only(root)
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'summary.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s.rs.fixed(ROOT_LOCK,dict(spec=root,sha256=digest(root)),arg.command!='seal' or arg.verify)
        if arg.command=='score':
            execute(root,arg.workers,arg.verify)
        elif arg.command=='report':
            from rs_switch_report import publish
            publish(globals(),root,arg.verify)
        else:
            print('P25 switch spec',digest(root),flush=True)


if __name__=='__main__':
    main()
