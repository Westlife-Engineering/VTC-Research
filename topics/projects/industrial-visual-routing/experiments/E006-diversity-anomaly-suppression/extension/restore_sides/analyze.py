"""Seal and replay the P14e rank diagnosis against accepted P13/P14b/P14c evidence."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import time
import unittest
import uuid

import numpy as np

from analysis6 import keyed, tabulate
from common6 import DS, PLAN, R, csv_rows, digest, hashfile, keyset, load, publish, put, require, run_dir, sha
from statistics6 import read_calibration
from verification.archived import install

DIR = Path(__file__).resolve().parent
ROOT = R / 'extension/restore_sides'
LOCK = ROOT / 'protocol.json'

sys.path.insert(0, str(DIR.parent))
sys.path.insert(0, str(DIR.parent / 'label_diagnostic'))
from restore_sides.restore import (BINS, EFFECTS, EPS, GROUPS, PAIRS, P3, SIDES, STATES, STRATA,
                                   assignments, close, decompose, evaluate, strata)
from label_diagnostic import analyze as pc
from paired import CENTER, KINDS, MODES, PREFIX, exact, fixed, normal_response, p, p13
from authority import AUTH, END, GUARD, allocate

FILES = ('PLAN.md', 'analyze.py', 'publish.py', 'restore.py', 'test_restore.py',
         '../authority.py', '../current.json', '../label_diagnostic/partition.py',
         '../../analysis6.py')
PRODUCTS = dict(VisA=12, MVTec=15, KSDD2=1)
CHANGED = dict(VisA=2, MVTec=7, KSDD2=0)
GRID = tuple((signal, t) for signal in p.SIGNALS for t in p.T)
ARMS = {arm: i for i, arm in enumerate(p.ARMS)}
PATHS = {arm: i for i, arm in enumerate(p.PATHS)}
RISKS = {signal: i for i, signal in enumerate(p.m.PATHS)}
MAPS = p13.prior.maps


def tag(ds):
    return 'restore-sides-' + ds


def parents(ds):
    return (pc.tag(ds), *pc.parents(ds), p13.tag('cal', ds))


def dependencies(ds):
    return {k: hashfile(run_dir(k) / 'accepted.json') for k in parents(ds)}


def spec():
    require(len(GRID) == 264 and len(p.SIGNALS) * len(CENTER) == 120 and p.m.P3 == P3,
            'P13 grid or P3 risk drift')
    return dict(
        implementation={k: hashfile(DIR / k) for k in FILES},
        p14c=pc.check(), authorization=AUTH,
        inputs={ds: dependencies(ds) for ds in DS},
        grid=[list(cell) for cell in GRID], center=list(CENTER), products=PRODUCTS, changed=CHANGED,
        modes=list(MODES), kinds=list(KINDS), states=list(STATES), groups=list(GROUPS),
        p3=P3, bins=list(BINS), strata=list(STRATA), pairs=list(PAIRS), effects=list(EFFECTS),
        tolerance=EPS,
    )


def check():
    lock = load(LOCK)
    require(lock['spec'] == spec() and lock['stamp'] == digest(lock['spec']), 'P14e protocol drift')
    return lock['stamp']


def seal():
    require(not LOCK.exists() and time.time() < END, 'already sealed or authorization expired')
    before = spec()
    suite = unittest.defaultTestLoader.loadTestsFromName('test_restore')
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    require(tests.wasSuccessful() and tests.testsRun >= 8 and not tests.skipped and before == spec()
            and time.time() < END, 'failed P14e preflight')
    stamp = digest(before)
    put(LOCK, dict(spec=before, stamp=stamp, sealed=time.time(), tests=tests.testsRun), pretty=True)
    require(check() == stamp, 'P14e seal mismatch')
    print('sealed', stamp, flush=True)


def open_run(ds, stamp, verify):
    protocol = load(LOCK)
    deps = dependencies(ds)
    require(deps == protocol['spec']['inputs'][ds], 'new parent evidence')
    parent_ids = [run_dir(k).name for k in deps]
    scope = dict(stamp=stamp, ds=ds, dependencies=deps)
    if verify:
        root = run_dir(tag(ds))
    else:
        require(time.time() < END, 'authorization expired')
        root = allocate(tag(ds), parent_ids, **scope)
    conf = load(root / 'config.json')
    require(conf['authorization'] == AUTH and conf['budgets'] == GUARD and conf['run'] == root.name
            and conf['parents'] == parent_ids and conf['tag'] == tag(ds) and conf['plan'] == PLAN
            and conf['scope'] == scope and protocol['sealed'] <= conf['created'] < END
            and all(load(run_dir(k) / 'accepted.json')['sealed'] <= conf['created'] for k in deps),
            'P14e registration or parent chronology')
    return root, scope


def independent_panel(ds, protocol, order):
    """Read only the accepted prior diagnostics, their image order, and the fixed cutoffs."""
    paired, paired_receipt = pc.prior(ds, 'test')
    require(paired_receipt['order'] == order, 'P14b image order drift')
    prior = run_dir(pc.tag(ds))
    info = load(prior / 'accepted.json')
    require(info['stamp'] == protocol['p14c'] and info['ds'] == ds and info['run'] == prior.name
            and info['order'] == order
            and info['dependencies'] == {k: protocol['inputs'][ds][k] for k in pc.parents(ds)},
            'invalid P14c receipt')
    expected = {'checks', 'counts', 'diagnostics'} if CHANGED[ds] else {'checks'}
    require(set(info['outputs']) == expected and all(
        hashfile(prior / (name + '.csv')) == table['sha256']
        for name, table in info['outputs'].items()), 'P14c output hash mismatch')

    cal = run_dir(p13.tag('cal', ds))
    cutfile = cal / 'cuts.json'
    cutoff_ref = load(cal / 'accepted.json')
    require(cutoff_ref['run'] == cal.name and cutoff_ref['dataset'] == ds and cutoff_ref['phase'] == 'cal'
            and cutoff_ref['stamp'] == p13.check() and hashfile(cutfile) == cutoff_ref['cuts']
            and hashfile(cutfile) == load(run_dir(p13.tag('test', ds)) / 'accepted.json')['cuts'],
            'P13 fixed calibration mismatch')
    calibration = read_calibration(cutfile)
    require(calibration.arm_ids == p.ARMS and calibration.digest == cutoff_ref['cut_digest'],
            'P13 fixed arm cutoffs')

    audit = keyed(csv_rows(paired / 'audit.csv'), 'category')
    checks = keyed(csv_rows(prior / 'checks.csv'), 'category')
    old = keyed(csv_rows(prior / 'diagnostics.csv'), 'category', 'arm', 'kind') if CHANGED[ds] else {}
    expected_cases = CHANGED[ds] * len(GRID) * len(MODES) * len(KINDS)
    require(len(audit) == len(checks) == PRODUCTS[ds] and len(old) == expected_cases,
            'prior panel count mismatch')
    return audit, checks, old, calibration.cuts


def check_prior(mass, wins, observed):
    worst = 0.
    for i, state in enumerate(('subtype', 'observed')):
        col = (0, 3)[i]
        reference_mass = [float(observed['mass_' + state + '_' + pair]) for pair in PAIRS]
        reference_wins = [float(observed['win_' + state + '_' + pair]) for pair in PAIRS]
        reference_auc = float(observed['auroc_native_' + state])
        close(mass, reference_mass, 'P14c same-pair mass ' + state)
        close(wins[0, col], reference_wins, 'P14c same-pair contribution ' + state)
        close(wins[0, col].sum(), reference_auc, 'P14c AUROC ' + state)
        worst = max(worst, float(np.abs(mass - reference_mass).max()),
                    float(np.abs(wins[0, col] - reference_wins).max()),
                    abs(wins[0, col].sum() - reference_auc))
    close(wins[0, 3].sum() - wins[0, 0].sum(), float(observed['auroc_mean_within']),
          'P14c within-subtype effect')
    close(wins[:, 3], wins[0, 3], 'OO depends on stratification')
    return worst


def score_rows(meta, values, labels, randomization, observed, native_cut):
    require(all(str(meta[k]) == observed[k] for k in ('dataset', 'category', 'signal', 't', 'kind',
                                                     'mode', 'arm', 'center')),
            'P14c condition identity')
    mass, wins = evaluate(values, labels, randomization)
    worst = check_prior(mass, wins, observed)
    auc = wins.sum(axis=-1)
    effects = decompose(auc)
    rows = []
    for j, name in enumerate(STRATA):
        row = dict(**meta, stratum=name, native_cut=native_cut)
        row.update({f'auroc_{s}': auc[j, i] for i, s in enumerate(STATES)})
        row.update({name: effects[j, i] for i, name in enumerate(EFFECTS)})
        row.update({f'mass_{cell}': mass[k] for k, cell in enumerate(PAIRS)})
        row.update({f'win_{s}_{cell}': wins[j, i, k]
                    for i, s in enumerate(STATES) for k, cell in enumerate(PAIRS)})
        rows.append(row)
    return rows, worst


def write_table(path, rows, verify):
    """Write once inside the run tree. A partial write cannot become a published table."""
    data = tabulate(rows)
    checksum = sha(data)
    if not path.exists() and not verify:
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}')
        with temp.open('xb') as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        temp.chmod(0o400)
        publish(temp, path)
    require(hashfile(path) == checksum, 'changed table ' + str(path))
    return dict(rows=len(rows), bytes=len(data), sha256=checksum)


def run(ds, stamp, verify):
    begin, cpu = time.time(), time.process_time()
    root, scope = open_run(ds, stamp, verify)
    q, scores, routed = p13.data('test', ds, p13.check())
    order = keyset(q)
    risks = MAPS.fields('test', ds, MAPS.check())
    groups = Counter(x['group_id'] for x in q)
    audit, prior_checks, reference, cuts = independent_panel(ds, load(LOCK)['spec'], order)
    require(set(audit) == set(prior_checks) == {row['category'] for row in q} == set(cuts),
            'test products drift')
    diagnostics, exchange, checks = [], [], []
    for cat, parent in audit.items():
        if not verify:
            require(time.time() < END, 'authorization ended before product diagnosis')
        ix = np.flatnonzero([row['category'] == cat for row in q])
        rules, means, *_ = p.endpoints(normal_response(ds, cat))
        changed = not np.array_equal(rules['U'], rules['G'])
        require(len(ix) == int(parent['rows']) == int(prior_checks[cat]['n']) and
                int(changed) == int(parent['changed']) == int(prior_checks[cat]['changed']) and
                all(p.FORMULA[rules[m][i]] == parent[m + '_' + side]
                    for m in MODES for i, side in enumerate(('low', 'high'))), 'endpoints drift')
        n = len(ix)
        product_rows = 0
        worst = 0.
        sample = np.arange(n)
        fixed_choices = 0
        if changed:
            require(all(groups[q[i]['group_id']] == 1 for i in ix), 'dependent test images')
            labels = np.asarray([0 if not q[i]['gold'] else 1 if q[i].get('micro') else 2 for i in ix])
            blocks = strata(labels, risks[ix, RISKS[P3]])
            raw = scores[np.ix_(ix, p.HOST)]
        for signal, t in GRID:
            high = risks[ix, RISKS[signal]] >= t
            decision = high.astype(int)
            arms = {m: p.SEEN[signal, m, t] for m in MODES}
            for m, arm in arms.items():
                require(np.array_equal(p.HOST[rules[m][decision]], routed['choices'][ix, PATHS[arm]]),
                        'P13 endpoint assignment drift')
            if not changed:
                u, g = arms['U'], arms['G']
                require(np.array_equal(routed['choices'][ix, PATHS[u]], routed['choices'][ix, PATHS[g]])
                        and all(np.array_equal(scores[ix, ARMS[prefix + u]], scores[ix, ARMS[prefix + g]])
                                and cuts[cat][prefix + u] == cuts[cat][prefix + g]
                                for prefix in PREFIX), 'equal endpoints diverged')
                fixed_choices += 1
                continue
            randomization = assignments(labels, high, blocks)
            base = dict(dataset=ds, category=cat, signal=signal, t=t, center=int(t in CENTER))
            for j, name in enumerate(STRATA):
                row = dict(**base, stratum=name)
                for col, side in enumerate(SIDES):
                    row[f'{side}_exchangeable'] = randomization.exchangeable[j, col]
                    row[f'{side}_expected_switch'] = randomization.expected_switch[j, col]
                exchange.append(row)
            for m, arm in arms.items():
                endpoints = rules[m]
                panel = exact.shifts(raw, means, endpoints, p.ANCHOR, high)
                for kind, prefix, values in zip(KINDS, PREFIX, panel, strict=True):
                    existing_arm = prefix + arm
                    require(np.array_equal(values[sample, decision], scores[ix, ARMS[existing_arm]]),
                            'P13 observed score drift ' + existing_arm)
                    meta = dict(**base, mode=m, arm=arm, kind=kind)
                    rows, error = score_rows(meta, values, labels, randomization,
                                            reference.pop((cat, arm, kind)), cuts[cat][existing_arm])
                    diagnostics.extend(rows)
                    product_rows += len(rows)
                    worst = max(worst, error)
        require(fixed_choices == int(not changed) * len(GRID) and product_rows ==
                int(changed) * len(GRID) * len(MODES) * len(KINDS) * len(STRATA),
                'product coverage or missing equality audit')
        checks.append(dict(dataset=ds, category=cat, rows=n, changed=int(changed),
                           U_low=parent['U_low'], U_high=parent['U_high'],
                           G_low=parent['G_low'], G_high=parent['G_high'],
                           grid=len(GRID), matching_choices=fixed_choices,
                           diagnostics=product_rows, max_p14c_error=worst))
        print(ds, cat, product_rows, 'equal grid', fixed_choices, 'max P14c', worst, flush=True)
    require(sum(row['changed'] for row in checks) == CHANGED[ds]
            and len(diagnostics) == len(exchange) * len(MODES) * len(KINDS)
            and not reference and stamp == check(), 'incomplete or drifted analysis')
    tables = {'checks': checks}
    if diagnostics:
        tables.update(diagnostics=diagnostics, exchange=exchange)
    outputs = {k: write_table(root / (k + '.csv'), data, verify) for k, data in tables.items()}
    if not verify:
        require(time.time() < END, 'authorization ended before run acceptance')
    rec = fixed(root / 'accepted.json', dict(**scope, run=root.name, order=order, outputs=outputs), verify)
    require(load(root / 'config.json')['created'] <= rec['sealed'] < END, 'run acceptance chronology')
    print('verified' if verify else 'accepted', tag(ds), root.name, len(diagnostics),
          'wall', time.time() - begin, 'cpu', time.process_time() - cpu, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('seal', 'run', 'verify'))
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'use E006 CPU runtime')
    install()
    if args.action == 'seal':
        seal()
    else:
        stamp = check()
        for ds in DS:
            run(ds, stamp, args.action == 'verify')


if __name__ == '__main__':
    main()

