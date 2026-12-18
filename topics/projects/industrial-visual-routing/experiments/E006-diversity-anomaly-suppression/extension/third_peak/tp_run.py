"""Seal, scan and verify P62 with the P57/P47 native CPU archive."""
from argparse import ArgumentParser
import fcntl
import os

import tp_grid as u
import tp_probe as witness
from tp_grid import (HERE, LINES, LOCK, OUT, RISK, ROOT, TAG, WIDTH, bind, digest, hashfile, load, require,
                     run_dir, s)

prior = u.historical
FILES = ('PLAN.md', 'SCAN.md', 'tp_grid.py', 'tp_probe.py', 'tp_run.py', 'test_tp.py',
         '../operations/context.py', '../operations/control.py', '../authority.py', '../current.json',
         *(f'../peak_balance/{name}' for name in prior.FILES))


def source_tags():
    return (u.p57.TAG,)


def definition():
    base, accepted, _ = prior.open_grid()
    marks = {name: hashfile(base / (name + '.json')) for name in ('accepted', 'inputs', 'config')}
    return dict(authorization=u.AUTH, archived=u.verify_archive(),
                code={key: hashfile(HERE / key) for key in FILES},
                parents={u.p57.TAG: dict(run=base.name, **marks)},
                kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))), normal=u.study.check(),
                historical_stamps={'P57': accepted['stamp']},
                actions=u.labels(), endpoints=list(u.ENDPOINTS), masks=u.mask_labels(),
                risks=list(RISK), design={key: list(value) for key, value in u.DESIGN.items()},
                priors={key: list(value) for key, value in u.PRIORS.items()}, p56_lines=list(u.P56_LINES),
                historical_lines=[list(pair) for pair in u.HISTORY_LINES],
                historical_masks=list(u.HISTORY_MASKS), states=u.TOTAL, control=list(u.REF),
                tables=list(u.FIELDS), counts=list(u.h.co.DESCRIPTION), rank=list(u.h.co.RANKS),
                precision='native FP64 risk, raw single answers and full paired-pressure readings')


def check():
    record = load(LOCK)
    require(record['stamp'] == digest(record['spec']) == digest(definition()), 'P62 sealed identity')
    return record['stamp']


def seal(verify):
    spec = definition()
    require(spec == definition(), 'stable P62 sources')
    s.rs.fixed(LOCK, dict(stamp=digest(spec), spec=spec), verify)
    print('P62 sealed', check(), flush=True)


def order():
    return list(range(len(RISK)))


_scope = dict(prior._scope, __name__=__name__, __file__=__file__, u=u, witness=witness, HERE=HERE,
              LOCK=LOCK, OUT=OUT, ROOT=ROOT, TAG=TAG, WIDTH=WIDTH, RISK=RISK, LINES=LINES, check=check,
              definition=definition, source_tags=source_tags, order=order, FILES=FILES)
_archive = dict(prior._archive, __name__=__name__, RISK=RISK, WIDTH=WIDTH, LINES=LINES)
for key in ('tasks', 'name', 'inspect', 'read'):
    globals()[key] = _archive[key] = _scope[key] = bind(getattr(prior, key), _archive)
for key in ('inputs_receipt', 'start_proof', 'tile_task', 'started_hash'):
    globals()[key] = _scope[key] = bind(getattr(prior, key), _scope)
_open_grid = _scope['_open_grid'] = bind(prior._open_grid, _scope)
open_grid = _scope['open_grid'] = bind(prior.open_grid, _scope)


def print_scan(message, *args, **kwargs):
    print(message.replace('P57', 'P62'), *args, **kwargs)


_scope['print'] = print_scan
run = bind(prior.run, _scope)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', 'run', 'check', 'preflight'))
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= len(RISK), 'P62 CPU only')
    if args.action == 'preflight':
        spec = definition()
        print('P62 signed inputs', spec['parents'], 'states', spec['states'], flush=True)
    elif args.action == 'check':
        print(check(), flush=True)
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / 'scan.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == 'seal':
                seal(args.verify)
            else:
                run(args.workers, args.verify)
