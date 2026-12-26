"""Execution settings for the remainder of E001 on gpu41.

A whole set of arms used by a paired comparison stays in one worker. Each
subtask uses the original score_class, including exact sorting, resampling,
and ID checks. The launcher and proof are bound into the accepted score tree.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from fad import devices, evaluate, run
from fad.assets import EXPERIMENT, dump, sha
from fad.protocol import Treatment, digest

ORIGINAL = evaluate.score_class
FILES = ('parallel.sh', 'parallel_score.py')
RECEIPT = None
GIB = 1024**3
DEVICE = 'GPU-35f143fb-349e-472c-ca50-1f0c7a86f6b6'


def gpu0():
    """Allow a brief settling interval after a worker releases GPU 0."""
    for step in range(11):
        candidates = [card for card in devices.idle_cards()
                      if card['index'] == 0 and card['uuid'] == DEVICE]
        if candidates or step == 10:
            return candidates
        time.sleep(2)


def keys(spec):
    return set().union(*evaluate.expected(spec).values(),
                       {Treatment(a).key('lang') for a in spec['language']})


def edges(spec):
    available = keys(spec)
    return {(b+'/'+name, left, right) for b, name, left, right in evaluate.pairs(spec)
            if left in available and right in available}


def partition(spec):
    """Isolate all block-16 decisions, and keep merger vs. 32_pool together."""
    if spec['stage'] not in ('P2b','P3') or spec['layers'] != [8, 16, 24, 32, 'merger']:
        raise ValueError('Parallel schedule is only defined for the full E001 matrix')
    cases = spec['cases']
    primary = [c for c in cases if c['role'] == 'ref' and c['reference'] == 'M']
    controls = [c for c in cases if c not in primary]
    parts = [dict(spec, layers=[16])]
    for layer in (8,24):
        parts.append(dict(spec, layers=[layer], language=[]))
    for block in [primary, *[controls[i:i+6] for i in range(0, len(controls), 6)]]:
        parts.append(dict(spec, layers=[32, 'merger'], language=[], cases=block))
    for extract in (keys, edges):
        subsets = [extract(p) for p in parts]
        whole = extract(spec)
        if set().union(*subsets) != whole or sum(map(len,subsets)) != len(whole):
            raise ValueError(f'Partition would split, omit or duplicate {extract.__name__}')
    return sorted(parts, key=lambda p:-len(keys(p)))


def capacity(scratch):
    """Bound 3 simultaneous categories to at most 18 low-priority children."""
    shared = Path('/dev/shm')
    if not scratch.resolve().is_relative_to(shared):
        return 1
    free = shutil.disk_usage(shared).free/GIB
    available = next(int(line.split()[1])/1024**2 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    spare = len(os.sched_getaffinity(0)) - max(os.getloadavg()[:2])
    if free > 150 and available > 220 and spare > 64:
        return 6
    if free > 112 and available > 145 and spare > 32:
        return 3
    return 1


def subtask(part, rows, vision, language, path):
    path.mkdir()
    return ORIGINAL(part, rows, vision, language, path, path)


def scheduled_class(spec, rows, predictions, language, out, scratch):
    parts = partition(spec)
    n = min(capacity(scratch), len(parts))
    if n == 1:
        result = ORIGINAL(spec, rows, predictions, language, out, scratch)
    else:
        metrics, comparisons = {}, {}
        with TemporaryDirectory(prefix='readouts-', dir=scratch) as sub:
            with ProcessPoolExecutor(max_workers=n, initializer=os.nice, initargs=(4,)) as pool:
                futures = [pool.submit(subtask, p, rows, predictions, language if p['language'] else {},
                                       Path(sub)/str(i)) for i,p in enumerate(parts)]
                for f in futures:
                    m, pairs = f.result()
                    if set(metrics).intersection(m) or set(comparisons).intersection(pairs):
                        raise ValueError('Duplicate readout or comparison at merge')
                    metrics.update(m)
                    comparisons.update(pairs)
        required = {name for name, l, r in edges(spec)
                    if metrics[l]['status'] == metrics[r]['status'] == 'passed'}
        if set(metrics) != keys(spec) or set(comparisons) != required:
            raise ValueError('Incomplete merged class')
        dump(out/'class.json', dict(metrics=metrics, comparisons=evaluate.compact(comparisons)))
        result = metrics, comparisons
    dump(out/'schedule.json', dict(workers=n, partitions=[sorted(keys(p)) for p in parts],
                                    overlay=RECEIPT, stage=spec['stage'], category=spec['category']))
    return result


def sources():
    return {name:sha(EXPERIMENT/name) for name in FILES}


def bind(campaign):
    record = evaluate.read(campaign/'run.json')
    if (record['run_id'] != campaign.name or record['working_tree_hash'] != digest(run.source_state())
            or record['config_hash'] != digest(evaluate.read(campaign/'matrix.json'))
            or record['environment'] != sha(campaign/'pip.freeze')):
        raise ValueError('Locked source, environment or matrix drift')
    return dict(run_id=campaign.name, core=record['working_tree_hash'], overlay=sources(),
                matrix=record['config_hash'], environment=record['environment'])


def semantic_digest(output):
    metrics, comparisons = deepcopy(output)
    for v in metrics.values():
        v.pop('pixel_seconds', None)
    # Draws, ties, transitions, counts, AP methods and scratch peaks are included.
    return digest(dict(metrics=metrics, comparisons=comparisons))


def verify(campaign, destination):
    """Real P1 Sheet Metal queries with the complete set of P2b arms and paired draws."""
    initial = bind(campaign)
    destination.mkdir(parents=True)
    config, rows, freeze = run.verified()
    (destination/'pip.freeze').write_bytes(freeze)
    for file in FILES:
        shutil.copyfile(EXPERIMENT/file, destination/file)
    for stage in ('P1','P2a'):
        run.accepted(campaign/stage, stage, evaluate.read(campaign/'run.json'))
    for stage in ('P2b','P3'):
        for spec in config['stages'][stage].values():
            partition(spec)
    cat = 'sheet_metal'
    full = config['stages']['P2b'][cat]
    selected = dict(full, queries=config['stages']['P1'][cat]['queries'])
    subset = {i:rows[i] for i in selected['queries']+selected['cal']}
    vision = {}
    raw = {}
    for mode in ('vision','language'):
        root = campaign/'P2b'/('quality-'+mode)
        raw[mode] = sha(root/'passed.json')
        table,_ = evaluate.collect(full, run.load_jobs(root)[cat], mode)
        part = {key:value for key,value in table.items() if key[0] in subset}
        if mode == 'vision':
            vision = part
        else:
            language = part
    checks = []
    for name, fn in [('serial',ORIGINAL), ('parallel',scheduled_class)]:
        out = destination/name
        out.mkdir()
        with TemporaryDirectory(prefix='fad-e001-verify-', dir='/dev/shm') as scratch:
            start = time.monotonic()
            output = fn(selected, subset, vision, language, out, Path(scratch))
            checks.append(dict(mode=name, sha256=semantic_digest(output), seconds=time.monotonic()-start,
                               records=len(output[0]), pairs=len(output[1]), files=run.hashes(out)))
            print(checks[-1],flush=True)
    used = evaluate.read(destination/'parallel/schedule.json')['workers']
    if checks[0]['sha256'] != checks[1]['sha256'] or used < 2 or initial != bind(campaign):
        raise RuntimeError('No verified parallel equivalence, keep the original campaign scorer')
    dump(destination/'verified.json', dict(**initial, workers=used, checks=checks, category=cat,
         query_source='P1', calibration=len(selected['cal']), queries=len(selected['queries']),
         configuration=digest(selected), raw_ledgers=raw, command=shlex.join(['./parallel.sh',*sys.argv[1:]])))


def resume(campaign, proof):
    """Run the original gates in a new process, with the CPU executor identified in every class receipt."""
    global RECEIPT
    binding = bind(campaign)
    checks = evaluate.read(proof/'verified.json')
    if (any(checks.get(k) != v for k,v in binding.items()) or checks['workers'] < 2
            or checks['checks'][0]['sha256'] != checks['checks'][1]['sha256']
            or any(sha(proof/k) != v for k,v in binding['overlay'].items())
            or sha(proof/'pip.freeze') != binding['environment']
            or any(run.hashes(proof/c['mode']) != c['files'] for c in checks['checks'])
            or any(sha(campaign/'P2b'/('quality-'+m)/'passed.json') != h
                   for m,h in checks['raw_ledgers'].items())):
        raise ValueError('Invalid parallel verification evidence')
    if (campaign/'P2b/accepted.json').exists():
        receipt = evaluate.read(campaign/'P2b/accepted.json')
        for item in (campaign/'P2b'/receipt['scores']).glob('*/schedule.json'):
            prior = evaluate.read(item)['overlay']
            if prior['verification_sha'] != sha(proof/'verified.json') or prior['overlay'] != binding['overlay']:
                raise ValueError('Parallel schedule changed since development')
    attempt = campaign/'cpu-schedule'/run.new_id()
    attempt.mkdir(parents=True)
    for file in FILES:
        shutil.copyfile(EXPERIMENT/file, attempt/file)
    (attempt/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary','HEAD'], cwd=run.ROOT))
    shutil.copyfile(campaign/'pip.freeze', attempt/'pip.freeze')
    RECEIPT = dict(**binding, gpu_uuid=DEVICE, verification_sha=sha(proof/'verified.json'), proof=str(proof),
                   location=str(attempt), command=shlex.join(['./parallel.sh',*sys.argv[1:]]),
                   start_utc=datetime.now(timezone.utc).isoformat())
    dump(attempt/'activation.json', RECEIPT)
    print('CPU scheduling overlay',attempt,flush=True)
    # This binding is scoped to the current process and its forked scoring children.
    # GPU workers run the unmodified fad.worker module in separate interpreters.
    evaluate.score_class = scheduled_class
    run.idle_cards = gpu0
    sys.argv = ['fad.run','resume',str(campaign)]
    run.main()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['resume','verify'])
    cli.add_argument('campaign', type=Path)
    cli.add_argument('directory', type=Path)
    args = cli.parse_args()
    if args.action == 'verify':
        verify(args.campaign.resolve(strict=True), args.directory.resolve())
    else:
        resume(args.campaign.resolve(strict=True), args.directory.resolve(strict=True))
