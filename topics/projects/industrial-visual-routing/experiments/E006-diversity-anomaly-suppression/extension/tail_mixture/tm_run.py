"""Seal, run, verify and read the P39 exact CPU threshold scan."""
from argparse import ArgumentParser
import fcntl
import os
from types import FunctionType, SimpleNamespace

import numpy as np

import tm_data as t
from tm_data import (HERE, ROOT, R, LOCK, OUT, TAG, LEVELS, RISK, CP, SPLITS, DS, LINES, FIELDS,
                     WIDTH, require, run_dir, digest, hashfile, load)
from tm_test import Witness, smoke

_prior = t.prior_scan
FILES = ('PLAN.md', 'tm_data.py', 'tm_test.py', 'tm_run.py', 'test_tm_scan.py',
         '../signal_range/PLAN.md', '../signal_range/sr_data.py', '../signal_range/sr_test.py',
         '../signal_range/sr_run.py', *(k for k in _prior.FILES if k.startswith('../')))
_P37_GRID = None


def definition():
    upstream = (_prior.TAG, t.h.TAG, *(t.study.tag(*k) for k in SPLITS))
    return dict(authorization=t.AUTH, code={k: hashfile(HERE / k) for k in FILES},
                tables=list(FIELDS), sources={n: hashfile(run_dir(n) / 'accepted.json') for n in upstream},
                control=list(t.REF), series=t.labels(), levels=list(LEVELS), actions=t.h.labels(),
                weights=[list(pair) for pair in t.WEIGHTS], denominator=t.DENOMINATOR, gain=list(t.GAIN),
                normal=t.study.check(), vertices=t.VERTICES, overlap=len(t.VERTICES) * WIDTH,
                precision='uint32 joint runs and full FP64 ranks')


def check():
    lock = load(LOCK)
    require(lock['stamp'] == digest(lock['spec']) == digest(definition()), 'P39 signed definition')
    return lock['stamp']


def seal():
    require(not LOCK.exists() and not (R / 'control' / (TAG + '-id')).exists(), 'fresh P39 scan')
    spec = definition()
    import json
    require(spec == json.loads(json.dumps(spec,allow_nan=False)), 'canonical P39 registration')
    first = ROOT / 'rejected-01' / 'protocol.json'
    if first.is_file():
        prior = load(first)['spec']
        prior['code']['tm_run.py'] = spec['code']['tm_run.py']
        require(prior == spec, 'P39 changed scientific scope before registration')
    smoke()
    require(spec == definition(), 'stable P39 sources')
    t.s.rs.fixed(LOCK, dict(stamp=digest(spec), spec=spec), False)
    print('sealed', check(), flush=True)


def order():
    first = list(dict.fromkeys((*t.SMOKE_INDICES, *(t.RISK.index(key) for key in t.VERTICES))))
    seen = set(first)
    return first + [int(j) for j in np.random.default_rng(42).permutation(len(RISK)) if j not in seen]


def _prepare(original):
    return t.prepare(original, prior=_P37_GRID)


def _witness(_original):
    return Witness(_P37_GRID)


# Bind the P37 scan and receipt code to the P39 protocol without changing P37.
# P34 remains the input source. The reserved witness hooks use accepted P37 vertices.
_data = SimpleNamespace(parent=t.parent, prepare=_prepare, profile=t.profile, inputs=t.inputs,
                        allocate=t.allocate, tile=t.tile)
_anchors = SimpleNamespace(RISK=t.VERTICES, labels=t.h.labels)
_scan = dict(vars(_prior), __name__=__name__, t=_data, h=_anchors, HERE=HERE, ROOT=ROOT, R=R,
             LOCK=LOCK, OUT=OUT, TAG=TAG, RISK=RISK, LEVELS=LEVELS, WIDTH=WIDTH,
             check=check, definition=definition, order=order, Witness=_witness)
_shared = ('tasks', 'name', 'inspect', 'task', 'run', 'open_grid', 'read')
for _key in _shared:
    _fn = getattr(_prior, _key)
    _scan[_key] = FunctionType(_fn.__code__, _scan, _key, _fn.__defaults__)

tasks = _scan['tasks']
name = _scan['name']
inspect = _scan['inspect']
task = _scan['task']  # The fork pool resolves this callable by its module and name.
open_grid = _scan['open_grid']
read = _scan['read']


def run(workers, verify=False):
    global _P37_GRID
    _P37_GRID = _prior.open_grid()
    try:
        _scan['run'](workers, verify)
    finally:
        _P37_GRID = None


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('smoke', 'seal', 'run', 'verify'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and 1 <= args.workers <= 40, 'CPU only')
    t.install()
    if args.action == 'smoke':
        smoke()
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / 'scan.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == 'seal':
                seal()
            else:
                run(args.workers, args.action == 'verify')
