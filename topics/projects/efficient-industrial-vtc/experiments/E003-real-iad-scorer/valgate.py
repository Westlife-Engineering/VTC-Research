"""Validation-loss selection and independent GPU replay over an intact S0 lineage."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median

import blocks
from s0.records import canonical, code_fingerprint, read_json, read_locked, sha_file


SCHEMA = 'real-iad-s0-validation-v2'
REPLAY = 'real-iad-s0-validation-replay-v2'
FAST = .05
WINDOW = 5
PATIENCE = 2 * WINDOW
ELEVATION = .02
MATERIAL = .005
MINIMUM = 20
CONFIG = dict(minimum_epochs=MINIMUM, initial_validation='each-epoch', validation='weighted-bce',
              patience_checks=PATIENCE, exact_tie='earliest', cadence_drop_threshold=FAST,
              median_window_observations=WINDOW, material_progress=MATERIAL, elevation=ELEVATION,
              fast_interval=10, slow_interval=5, switch='any-head-slow-or-no-improvement',
              stop='all-heads-confirmed', scope='revision-after-observing-development-losses')


def validation_trend(epochs, losses):
    """Compare two nonoverlapping medians to the best earlier window. No single-point stop."""
    values = [losses[e] for e in epochs]
    history = values[:-PATIENCE]
    reference = min(median(history[i:i+WINDOW]) for i in range(len(history)-WINDOW+1))
    first, last = median(values[-PATIENCE:-WINDOW]), median(values[-WINDOW:])
    best = min(epochs, key=lambda e: (losses[e], e))
    stale = len(epochs)-1-epochs.index(best)
    recovering = last < first*(1-MATERIAL)
    improving = min(first, last) < reference*(1-MATERIAL)
    confirmed = stale >= PATIENCE and not (recovering or improving)
    elevated = min(first, last) > reference*(1+ELEVATION)
    reason = ('persistent-elevation' if elevated else 'no-material-progress') if confirmed else 'monitor'
    return dict(epoch=best, loss=losses[best], stale=stale, confirmed=confirmed, reason=reason,
                historical_median=reference, previous_median=first, latest_median=last,
                first_window=epochs[-PATIENCE:-WINDOW], last_window=epochs[-WINDOW:])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cadence(history, previous_five=False):
    """Only validation BCE ranks or stops. Use training trend to spend validation work."""
    require(set(history) == set(blocks.HEADS), 'Three matched training histories required')
    details = {}
    common = None
    for key in blocks.HEADS:
        train, valid = history[key]['train'], history[key]['valid']
        n = len(train)
        epochs = sorted(valid)
        require(n >= MINIMUM and n % 5 == 0 and epochs and epochs[-1] == n
                and all(type(e) is int and e > 0 for e in epochs)
                and epochs[:MINIMUM] == list(range(1, MINIMUM+1))
                and all(b-a in (5, 10) for a, b in zip(epochs[MINIMUM-1:], epochs[MINIMUM:]))
                and (common is None or epochs == common), 'Mismatched or incomplete validation times')
        common = epochs
        require(all(math.isfinite(v) and v >= 0 for series in (train, valid.values()) for v in series),
                'Loss must be finite and nonnegative')
        before, after = fmean(train[-10:-5]), fmean(train[-5:])
        details[key] = validation_trend(epochs, valid)
        details[key]['relative_drop'] = (before-after)/before if before else 0.
    slow = previous_five or any(d['relative_drop'] < FAST or d['stale'] for d in details.values())
    return dict(stop=all(d['confirmed'] for d in details.values()), interval=5 if slow else 10,
                heads=details)


def regenerate(formal, end, legacy_sha, *, deep=False):
    """Read the old three-head decisions as observations without changing their recorded instructions."""
    if deep:
        import dispatch
        dispatch.guard_controller()
    protocol = read_json(formal/'protocol.json')
    source = code_fingerprint()
    require(end >= MINIMUM and end % 10 == 0 and protocol['heads'] == list(blocks.HEADS)
            and protocol['code_sha256'] == source
            and protocol['controller_sha256'] == sha_file(Path(blocks.__file__))
            and protocol['minimum_drop'] == blocks.MIN_DROP, 'Wrong original protocol')
    require(not any(int(path.stem.split('-')[-1]) > end
                    for pattern in ('decision-*.json', 'epoch-*') for path in formal.glob(pattern)),
            'Later formal artifacts exist')
    parent = None
    history = {head: dict(train=[], valid={}) for head in blocks.HEADS}
    candidates = {head: {} for head in blocks.HEADS}
    checks, originals = [], {}
    for n in range(MINIMUM, end+1, 10):
        path = formal/f'decision-{n:03d}.json'
        digest = sha_file(path)
        record = read_json(path, legacy_sha if n == end else digest)
        require(parent is None or parent['next_epoch'] == n, 'Gap in former controller chain')
        originals[str(n)] = digest
        measured = {}
        for head in blocks.HEADS:
            entry = record['heads'][head]
            root = formal/f'epoch-{n:03d}'/head
            previous = None if parent is None else parent['heads'][head]
            require(root.resolve() == Path(entry['directory']), 'Unexpected run directory')
            if deep:
                data = blocks.collect(root, protocol['train'], protocol['design'], previous)
                _, run, summary, receipt = data
                require(receipt == entry['summary_sha256'], 'Summary differs from old decision')
                dispatch.verify_completion(formal.parent, root, summary)
            else:
                run = read_json(root/'run.json', entry['run_sha256'])
                summary = read_json(root/'summary.json', entry['summary_sha256'])
                data = root, run, summary, entry['summary_sha256']
            require(summary['run_sha256'] == entry['run_sha256']
                    and run['train']['sha256'] == protocol['train']
                    and run['design']['sha256'] == protocol['design']
                    and (run['parent'] is None) == (previous is None)
                    and (not previous or all(run['parent'][key] == previous[key]
                                             for key in ('directory', 'summary_sha256', 'run_sha256'))),
                    'Broken parent or cohort')
            measured[head] = data
            history[head]['train'].extend(row['train_loss'] for row in summary['train_epochs'])
            for row in summary['epochs']:
                e, val = row['epoch'], row['validation']
                require(e not in history[head]['valid'], 'Duplicate validation')
                history[head]['valid'][e] = val['loss']
                candidates[head][e] = dict(epoch=e, loss=val['loss'], model_sha256=row['model']['sha256'],
                                           logits_sha256=val['logits_sha256'], summary_sha256=entry['summary_sha256'],
                                           directory=str(root), run_sha256=entry['run_sha256'])
        require(record == blocks.decision(n, measured, source), 'Former controller evidence changed')
        checks.append(dict(epoch=n, **cadence(history, bool(checks and checks[-1]['interval'] == 5))))
        parent = record
    require(checks[-1]['stop'], 'Validation is still improving. Do not issue a final receipt')
    winners = {h: candidates[h][checks[-1]['heads'][h]['epoch']] for h in blocks.HEADS}
    return dict(epoch=end, legacy_sha256=legacy_sha, heads=winners, decisions=originals,
                first_retrospective_stop=next(c['epoch'] for c in checks if c['stop']),
                checks=checks, protocol_sha256=sha_file(formal/'protocol.json'),
                source_sha256=source, gate_sha256=sha_file(Path(__file__)), policy=CONFIG)


def selected(entry, kind):
    root = Path(entry['directory'])
    summary = read_json(root/'summary.json', entry['summary_sha256'])
    run = read_json(root/'run.json', entry['run_sha256'])
    row, = [item for item in summary['epochs'] if item['epoch'] == entry['epoch']]
    val = row['validation']
    require(run['head'] == kind and summary['outcome'] == 'passed'
            and run['code_sha256'] == code_fingerprint() and summary['run_sha256'] == entry['run_sha256']
            and val['loss'] == entry['loss'] and row['model']['sha256'] == entry['model_sha256']
            and val['logits_sha256'] == entry['logits_sha256'], 'Winner is not the recorded checkpoint')
    return root, run, row


def _readout(entry, kind, device):
    from s0.fit4096 import _restore_epoch
    root, _, row = selected(entry, kind)
    head = _restore_epoch(root, entry['run_sha256'], row, kind, device)
    return head.requires_grad_(False).eval()


def replay(home, end, legacy_sha):
    """Reload all three winners, including epochs never replayed by the older recall selector."""
    import torch
    from s0 import fit4096
    from s0.materialized import load_split
    from s0.metrics4096 import evaluate

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Require one allocated GPU')
    device = torch.device('cuda:0')
    runtime = fit4096._configure(device)
    formal = home/'formal'
    result = regenerate(formal, end, legacy_sha, deep=True)
    protocol = read_json(formal/'protocol.json')
    recipe = fit4096.Recipe4096()
    design = fit4096.Split.from_cache(load_split(home/'cache', 'design', protocol['design']), recipe.design_views)
    for kind, entry in result['heads'].items():
        root, run, row = selected(entry, kind)
        require(run['runtime'] == runtime and run['design'] == design.provenance
                and run['recipe'] == recipe.resolved(), 'Replay setup changed')
        model = _readout(entry, kind, device)
        v = row['validation']
        current, scores = fit4096._validation(model, design, run['positive_weight'], recipe.batch_size,
                                              device, evaluate)
        require(all(current[key] == v[key] for key in ('logits_sha256', 'loss', 'metrics'))
                and read_locked(root/v['logits_file'], entry['logits_sha256']) == scores,
                f'{kind} validation replay did not reproduce the observed logits and scores')
        print('MATCH', kind, entry['epoch'], entry['loss'], entry['logits_sha256'], flush=True)
    return dict(result, schema=REPLAY)


def verify_replay(formal, expected, job, digest):
    require(re.fullmatch(r'\d{8}T\d{6}Z-gpu41-[0-9a-f]{32}', job), 'Invalid replay run ID')
    root = formal.parent/'jobs'/job
    status = read_json(root/'exit.json', digest)
    require(status['rc'] == 0 and not status['conflict'] and status['run_id'] == job,
            'GPU replay pending or failed')
    for name in ('request.json', 'output.log', 'monitor.csv', 'snapshot.json', 'pip.freeze', 'tracked.diff'):
        f = root/name
        require(status['files'][name] == [f.stat().st_size, sha_file(f)], 'Replay file changed')
    request = read_json(root/'request.json')
    snapshot = read_json(root/'snapshot.json')
    code, = [v for k, v in snapshot.items() if k.endswith('/E003-real-iad-scorer/valgate.py')]
    require(request['stage'] == 'validation' and request['run_id'] == job
            and request['cmd'][-7:] == ['-m', 'valgate', 'replay', '--end', str(expected['epoch']),
                                        '--decision-sha256', expected['legacy_sha256']]
            and code == expected['gate_sha256'], 'Incorrect validation replay invocation or source')
    report = json.loads((root/'output.log').read_bytes().splitlines()[-1])
    require(report == dict(expected, schema=REPLAY), 'GPU replay results differ')
    return dict(job=job, exit_sha256=digest)


def assemble(formal, last, job, exit_digest, *, deep=False):
    epoch = last['epoch']
    path = formal/f'decision-{epoch:03d}.json'
    require(read_json(path) == last, 'Former endpoint mismatch')
    observed = regenerate(formal, epoch, sha_file(path), deep=deep)
    receipt = verify_replay(formal, observed, job, exit_digest)
    heads = {head: dict(last['heads'][head], validation_best=observed['heads'][head])
             for head in blocks.HEADS}
    return dict(observed, schema=SCHEMA, extend=False, next_epoch=None, heads=heads,
                schedule_sha256=last['schedule_sha256'], replay=receipt)


def verify_final(formal, final, last_decision):
    require(final['schema'] == SCHEMA, 'Unknown validation final record')
    valid = assemble(formal, last_decision, final['replay']['job'], final['replay']['exit_sha256'])
    require(final == valid, 'Reconstructed terminal record differs')
    for kind, item in valid['heads'].items():
        best = item['validation_best']
        root, run, row = selected(best, kind)
        require(sha_file(root/row['model']['file']) == best['model_sha256']
                and sha_file(root/row['validation']['logits_file']) == best['logits_sha256'],
                'Selected checkpoint or saved predictions changed')


def restore(formal, final, kind, device):
    """Load only the validated winner for a verified terminal S0 signature."""
    last = read_json(formal/f"decision-{final['epoch']:03d}.json", final['legacy_sha256'])
    verify_final(formal, final, last)
    return _readout(final['heads'][kind]['validation_best'], kind, device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('audit', 'replay', 'finalize'))
    p.add_argument('--end', type=int, required=True)
    p.add_argument('--decision-sha256', required=True)
    p.add_argument('--job')
    p.add_argument('--exit-sha256')
    a = p.parse_args()
    require(__debug__, 'Run with assertions enabled')
    home = Path(os.environ['S0_RUNS']).resolve()
    formal = home/'formal'
    last = read_json(formal/f'decision-{a.end:03d}.json', a.decision_sha256)
    if a.action == 'replay':
        print(canonical(replay(home, a.end, a.decision_sha256)).decode(), end='')
    elif a.action == 'audit':
        report = regenerate(formal, a.end, a.decision_sha256, deep=True)
        print(canonical(report['checks'][-1]).decode(), end='')
    else:
        require(a.job and a.exit_sha256, 'A pinned GPU replay is required')
        final = assemble(formal, last, a.job, a.exit_sha256, deep=True)
        verify_final(formal, final, last)
        blocks.save(formal/'final.json', final)
        print('FINAL', a.end, sha_file(formal/'final.json'))


if __name__ == '__main__':
    main()
