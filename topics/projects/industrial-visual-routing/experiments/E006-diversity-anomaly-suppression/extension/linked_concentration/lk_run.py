"""P58 inputs and signed execution on the unchanged P47 tile format."""
from argparse import ArgumentParser
import fcntl
import os
from dataclasses import asdict
from types import SimpleNamespace

import lk_grid as u
import numpy as np
import lk_probe as witness
import du_run as prior
from lk_grid import (DS,FIELDS,HERE,LINES,LOCK,OUT,R,RISK,ROOT,SPLITS,TAG,WIDTH,
                     bind,checked_csv,digest,hashfile,load,p,require,run_dir,s)

FILES = tuple(dict.fromkeys(('PLAN.md', 'SCAN.md', 'lk_grid.py', 'lk_probe.py', 'lk_run.py', 'test_lk.py',
    *(f'../prefix_boundary/{name}' for name in u.p54.FILES),
    *(f'../normal_switch/{name}' for name in u.p53.FILES))))


def source_tags():
    return tuple(dict.fromkeys((u.normal.TAG, u.prefix.TAG, u.cc.TAG, u.base.TAG, *u.visual.RELEASES,
                               *u.p53.source_tags(), *u.p54.source_tags())))


def definition():
    archived = u.verify_archive()
    return dict(authorization=u.AUTH, archived=archived, code={k: hashfile(HERE / k) for k in FILES},
                parents={k: hashfile(run_dir(k) / 'accepted.json') for k in source_tags()},
                kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))),
                geometry={k: hashfile(u.visual.OUT / k) for k in ('summary.json', 'features.npz')},
                historical_stamps={'P47': prior.check(), 'P52': u.prefix.previous.check(),
                                   'P53': u.p53.check(), 'P54': u.p54.check(),
                                   'P52_dispatch': hashfile(u.cc.ROOT / 'dispatch.json')},
                actions=u.labels(), endpoints=list(u.ENDPOINTS), risks=list(RISK), masks=u.mask_labels(),
                thresholds=u.STATE_COUNT, control=list(u.REF), tables=list(FIELDS),
                counts=list(u.h.co.DESCRIPTION), rank=list(u.h.co.RANKS),
                historical_lines=[asdict(item) for item in witness.overlaps(RISK[0])],
                states=u.TOTAL, precision='FP64 CP31 and unmodified single-answer FP64 score vectors')


def check():
    record=load(LOCK)
    require(record['stamp']==digest(record['spec'])==digest(definition()),'P58 sealed identity')
    return record['stamp']


def seal(verify):
    spec=definition()
    u.prepare(u.histories())
    require(spec==definition(),'stable P58 sources')
    s.rs.fixed(LOCK,dict(stamp=digest(spec),spec=spec),verify)
    print('sealed',check(),flush=True)


def order():
    return list(range(len(RISK)))


def open_grid():
    base = run_dir(TAG)
    receipt = load(base / 'accepted.json')
    inputs = load(base / 'inputs.json')
    require(receipt['stamp'] == check() == inputs['stamp']
            and receipt['run'] == inputs['run'] == base.name
            and inputs['config'] == hashfile(base / 'config.json')
            and receipt['inputs'] == hashfile(base / 'inputs.json')
            and inputs['order'] == order() and set(receipt['receipts']) == set(RISK),
            'P58 accepted identity')
    require(receipt['counts']['states'] == u.TOTAL
            and receipt['counts']['prior'] == sum(witness.prior_count(k) for k in RISK)
            and receipt['counts']['cube'] == sum(witness.cube_count(k) for k in RISK),
            'P58 output coverage')
    for record, filename in (('risk', 'signals'), ('directions', 'directions'),
                             ('masks', 'masks'), ('endpoints', 'endpoints')):
        require(inputs[record]['sha256'] == hashfile(OUT / (filename + '.csv')), f'P58 {record} table')
    require(receipt['summary']['sha256'] == hashfile(OUT / 'tiles.csv'), 'P58 summary table')
    arrays = {}
    expected = {f'{key}-{ph}-{d}' for ph, d in SPLITS for key in ('risk', 'CP31', 'CP30', 'masks')}
    require(set(inputs['axes']) == expected, 'P58 input axis inventory')
    for key, fp in inputs['axes'].items():
        path = base / (key + '.npy')
        require(fp == hashfile(path), f'P58 input axis {key}')
        arrays[key] = np.load(path, mmap_mode='r', allow_pickle=False)
    axes = {key: values for key, values in arrays.items() if not key.startswith('risk-')}
    for ph, d in SPLITS:
        suffix = f'{ph}-{d}'
        block = arrays[f'risk-{suffix}']
        cp31, cp30 = (axes[f'{code}-{suffix}'] for code in ('CP31', 'CP30'))
        actual = axes[f'masks-{suffix}']
        require(block.ndim == 2 and block.shape == (len(RISK), len(cp31))
                and block.dtype == np.float64 and actual.dtype == np.bool_
                and np.array_equal(actual, u.masks(cp31, cp30)), f'P58 feature layout {suffix}')
        for j, risk in enumerate(RISK):
            axes[f'{risk}-{suffix}'] = block[j]
    for ph, d in SPLITS:
        suffix = f'{ph}-{d}'
        require(u.mixture.same_bits(axes[f'{RISK[0]}-{suffix}'], axes[f'CP31-{suffix}']),
                f'P58 signed CP31 identity {suffix}')
    shared, _, _ = u.base.rd.grid({k: arrays[f'risk-{k[0]}-{k[1]}'] for k in SPLITS}, 0)
    require(len(shared) == u.STATE_COUNT and np.isposinf(shared[-1])
            and np.isfinite(shared[:-1]).all(), 'P58 complete CP31 axis')
    axes[RISK[0]] = shared
    axes['masks'] = np.arange(WIDTH, dtype=np.uint16)
    return base, receipt, axes


def inputs_receipt(base,stamp,data,verify):
    rec=core_inputs(base,stamp,data,verify)
    require(rec['endpoints']['rows']==len(u.ENDPOINTS),'P58 complete endpoints')
    return rec


_scope=dict(vars(prior),__name__=__name__,__file__=__file__,u=u,witness=witness,HERE=HERE,
            LOCK=LOCK,OUT=OUT,ROOT=ROOT,TAG=TAG,WIDTH=WIDTH,RISK=RISK,LINES=LINES,check=check,
            definition=definition,source_tags=source_tags,order=order,FILES=FILES,
            inputs_receipt=inputs_receipt)
archive=dict(prior._archive,__name__=__name__,RISK=RISK,WIDTH=WIDTH,LINES=LINES)
for k in ('tasks','name','inspect','read'):
    globals()[k]=archive[k]=_scope[k]=bind(getattr(prior,k),archive)
_scope['open_grid']=open_grid
for k in ('start_proof','tile_task','run'):
    globals()[k]=_scope[k]=bind(getattr(prior,k),_scope)
# Scores for these endpoints already contain the whole-image routing decisions.
core_inputs=bind(prior.inputs_receipt,dict(_scope,u=SimpleNamespace(
    **dict(vars(u),LOWER=u.base.ENDPOINTS,UPPER=tuple(u.BRANCH_COLUMNS.values()),BACKGROUNDS=()))))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('seal','run','check'))
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=args.workers<=len(RISK),'P58 CPU only')
    u.verify_archive()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'scan.lock').open('a')as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='check':print(check())
        elif args.action=='seal':seal(args.verify)
        else:run(args.workers,args.verify)
