"""P28c. Replay risk-matched assignments for native answers, mean offsets and lambda only."""
from argparse import ArgumentParser
import fcntl
import multiprocessing as mp
from pathlib import Path
import random
import sys
import numpy as np

import ta_strata
import cp_frequency as f
from cp_frequency import (DS, K, REF, PHASES, FLAGS, QUALITY, OUTCOMES, SEED, PERMUTATIONS, replay,
                          require, load, digest, hashfile)
from common6 import keyset

HERE = Path(__file__).resolve().parent
FOLDER = replay.ROOT.parent / 'tail_reassignment/match'
OUT = HERE / 'results/match'
LEVELS = (1, 2, 4, 8, 16, 0)
ROLES = (*f.ROLES, 'Lambda')
RD = replay.cd.rd
DRAWS = PERMUTATIONS + 1
POOL = None
FILES = ('PLAN.md', 'ta_match.py', 'ta_strata.py', 'test_ta_match.py', 'test_ta_strata.py',
         '../concentration/cp_frequency.py', '../concentration/cp_replay.py',
         '../risk_panorama/rp_data.py', '../gate_limits/rebuild.py', '../operations/control.py')


def load_data():
    stamp, inputs, meta, names, cases = f.signed_inventory()
    require(stamp == replay.check(), 'P28 replay version')
    prior = load(f.DEST / 'accepted.json')
    config = load(f.DEST / 'protocol.json')
    require(prior['protocol'] == hashfile(f.DEST / 'protocol.json')
            and config['stamp'] == stamp and config['seed'] == SEED and config['permutations'] == PERMUTATIONS
            and config['cases'] == [r['case'] for r, _, _ in cases] and config['roles'] == list(f.ROLES)
            and all(hashfile(replay.HERE / q) == h for q, h in config['files'].items()), 'P28 frequency')
    parent = RD.study.check()
    bank = replay.s.library()
    libraries, proofs = {}, {}
    signals = sorted({replay.cd.GATES[replay.NAMES.index(r['gate'])][0] for r, _, _ in cases})
    for d in DS:
        lib, proof = f.signed_library(d, (inputs, meta), bank, stamp, names, cases)
        require(proof == config['libraries'][d], 'P28 data identity')
        proof['phases'] = {}
        for ph in PHASES:
            rows, _, x = replay.read(d, ph)
            require(rows == lib['queries'][ph], 'same order')
            fields = RD.fields(ph, d, parent)
            risk = {g: fields[RD.RISKS.index(g)].copy() for g in signals}
            lam = np.stack([x[q] for q in replay.cd.PROBE])
            lib[ph] = risk, lam
            for q, _, _ in cases:
                prior_col = lib['local'][q['case']]
                for key, who in (('low', 'L'), ('high', 'U')):
                    require(np.array_equal(x[q[key]], lib['original'][ph][:, prior_col[who]]),
                            'answer provenance ' + q['case'])
            proof['phases'][ph] = dict(order=keyset(rows), risk={k: RD.sha(v.tobytes()) for k,v in risk.items()},
                                      probe=RD.sha(lam.tobytes()))
        libraries[d], proofs[d] = lib, proof
    protocol = dict(files={p: hashfile(HERE / p) for p in FILES}, authorization=replay.AUTH,
        replay=stamp, risk=parent, frequency=hashfile(f.DEST / 'accepted.json'), branches=config['cases'],
        libraries=proofs, archive='first axis is draw 0 original, 1..511 permutation, second is role',
        normal=config['normal'], seed=SEED, levels=list(LEVELS), permutations=PERMUTATIONS,
        level_zero='adjacent pairs, equal maxima keep the lowest group rank',
        seed_key=['case number', 'library index', 'phase index', 'level (omitted for 1)'],
        bitorder='little', phases=list(PHASES), library_order=list(DS), roles=list(ROLES),
        quality=list(QUALITY), flags=list(FLAGS), outcomes=list(OUTCOMES), products=config['products'],
        controls=list(REF), probe=list(replay.cd.PROBE), python=sys.version.split()[0], numpy=np.__version__)
    return libraries, [r for r, _, _ in cases], prior, protocol


def ref_rng(case, d, ph, level):
    key = (int(case[2:]), DS.index(d), PHASES.index(ph)) + (() if level == 1 else (level,))
    seed = np.random.SeedSequence(SEED, spawn_key=key)
    return random.Random(seed.generate_state(4).astype('<u4').tobytes())


def route_summary(masks, h, risk, mobility):
    require(masks.shape[1:] == h.shape == risk.shape == mobility.shape and not masks[:, ~h].any(),
            'risk alignment')
    a = masks[0]
    changed = masks != a
    require(not changed[:, ~mobility].any() and np.all(masks.sum(1) == a.sum()), 'mobility')
    # Report H -> U risk and H -> L risk separately, with empty means identified by counts.
    moved = changed.sum(1)
    require(not np.any(moved % 2), 'equal swaps')
    total = risk[h].sum()
    used = np.where(masks, risk, 0.).sum(1)
    other = np.where(h & ~masks, risk, 0.).sum(1)
    require(np.allclose(used + other, total, atol=1e-9, rtol=1e-13), 'risk sum')
    info = dict(changed=moved, U_mean=used / max(1, int(a.sum())),
                back_mean=other / max(1, int(h.sum() - a.sum())))
    info['gap'] = info['U_mean'] - info['back_mean']
    info['abs_gap_shift'] = np.abs(info['gap'] - info['gap'][0])
    return info


def routes(lib, row, ph, level):
    case, d = row['case'], lib['d']
    signal_idx = replay.NAMES.index(row['gate'])
    g, t = replay.cd.GATES[signal_idx]
    risk, lam = lib[ph]
    risk = risk[g]
    h = lib['selectors'][ph][0][signal_idx]
    z = lib['selectors'][ph][1][:, replay.cm.NAMES.index(row['code'])]
    actual = lib['signed_masks'][ph][case]
    high = z >= float(row['t'])
    require(np.array_equal(h, risk >= t) and np.array_equal(actual,
        h & (high if row['side'] == 'concentrated' else ~high)), 'P28 gate assignment')
    masks, strata, mobility = ta_strata.assignments(lib['queries'][ph], h, actual, risk,
         level, PERMUTATIONS, ref_rng(case, d, ph, level))
    diag = route_summary(masks, h, risk, mobility)
    require(mobility.sum() == sum(r['movable_images'] for r in strata), 'mobility totals')
    archive = {**diag, 'risk':risk, 'movable':np.packbits(mobility, bitorder='little'),
               'H':np.packbits(h, bitorder='little'), 'U':np.packbits(masks, axis=-1, bitorder='little')}
    summaries = dict(split=ph, H=int(h.sum()), U=int(actual.sum()), movable=int(mobility.sum()),
                     movable_U=int((mobility & actual).sum()), groups=sum(r['H_groups'] for r in strata),
                     strata=len(strata), distinct_routes=len(np.unique(archive['U'], axis=0)))
    for k, x in diag.items():
        summaries[k+'_actual'] = float(x[0])
        summaries[k+'_mean'] = float(x[1:].mean())
        summaries[k+'_min'] = float(x[1:].min())
        summaries[k+'_max'] = float(x[1:].max())
    scores = np.column_stack((f.build_phase(lib, row, ph, masks), np.where(masks.T, lam[1][:,None], lam[0][:,None])))
    return scores, archive, [dict(split=ph, **q) for q in strata], summaries


def indices():
    j = np.arange(DRAWS)
    k = len(REF)
    ix = np.column_stack((k+1+2*j, k+2+2*j, np.full_like(j, k), k+1+2*DRAWS+j))
    names = (*REF, 'G', *(f'{r}{q:03}' for q in j for r in f.ROLES[:2]), *(f'Lambda{q:03}' for q in j))
    require(len(names) == len(set(names)) and np.array_equal(np.unique(ix), np.arange(k,len(names))),
            'response column indexing')
    return ix, names


def old_equal(path, sha, out, level):
    require(hashfile(path) == sha, 'P28 conditional input')
    with np.load(path, allow_pickle=False) as prev:
        for name in prev.files:
            a, b = out[name], prev[name]
            if name.startswith('reference_') or name == 'labels' or name.endswith('_H'):
                pass
            else:
                if not name.endswith('_U'):
                    a = a[:, :3]
                if level != 1:
                    a, b = a[:1], b[:1]
            require(a.dtype == b.dtype and np.array_equal(a, b), f'P28 agreement {path} {name}')


def replay_case(lib, row, level, sha):
    d, case = lib['d'], row['case']
    data, out, audit, stats = {}, {}, [], []
    for ph in PHASES:
        scores, arrays, strata, route = routes(lib, row, ph, level)
        data[ph] = lib['queries'][ph], scores
        out.update({ph+'_'+k:v for k,v in arrays.items()})
        audit.extend(strata)
        stats.append(route)
    ix, names = indices()
    columns = [dict(mode='Bm' if q.startswith('Bm') else 'W') for q in names]
    _, res = replay.metrics(d, names, columns, data['cal'], data['test'])
    f.check_original(lib, case, data['cal'][1], data['test'][1], res, ix[0,:3])
    flags, legacy, bits, near = f.decisions(d, res, data['test'][1], ix)
    quality = res['quality'][ix]
    delta, outcomes = f.versus_gate(d, quality)
    ref = len(REF)
    out.update(dict(quality=quality, cuts=res['cuts'].T[ix],
        products=res['products'].transpose(2,0,1)[ix], labels=res['labels'],
        omissions=res['omissions'][ix], flags=flags, replay_flags=legacy, controls=bits, exact_ap_near=near,
        minus_G=delta, versus_G=outcomes, reference_quality=res['quality'][:ref],
        reference_cuts=res['cuts'][:,:ref], reference_products=res['products'][...,:ref],
        reference_omissions=res['omissions'][:ref]))
    old_equal(f.DEST / d / (case+'.npz'), sha, out, level)
    require(np.all(flags[0,0]) and outcomes[0,0,0], 'original improvement')
    return out, audit, stats


def conditions(flags, direction):
    gain = direction[...,0]
    return dict(**dict(zip(FLAGS, np.moveaxis(flags,-1,0), strict=True)),
                gain=gain, loss=direction[...,1], tie=direction[...,2],
                raw_gain=gain & flags[...,0], full_gain=gain & flags[...,-1])


def counts(row, level, dataset, flags, direction):
    tests = conditions(flags, direction)
    for i, role in enumerate(ROLES):
        result = dict(case=row['case'], level=level, dataset=dataset, role=role, draws=PERMUTATIONS)
        for k, x in tests.items():
            result[k+'_signed'] = int(x[0,i])
            result[k] = int(x[1:,i].sum())
        yield result


def effects(case, level, d, quality):
    for j, k in ((0,2), (0,1), (0,3), (1,2), (3,2)):
        for name, x in zip(QUALITY, (quality[:,j]-quality[:,k]).T, strict=True):
            v = x[1:]
            yield dict(case=case,level=level,dataset=d,arm=ROLES[j],reference=ROLES[k],metric=name,
                       actual=x[0],mean=v.mean(),q025=np.quantile(v,.025),q975=np.quantile(v,.975),
                       min=v.min(),max=v.max(),n_lower=int((v<x[0]-replay.TOL).sum()),
                       n_upper=int((v>x[0]+replay.TOL).sum()))


def solve(task):
    i, level, d = task
    libraries, cases, old, verify = POOL
    row = cases[i]
    case = row['case']
    out, strata, stats = replay_case(libraries[d], row, level, old['archives'][d+'/'+case])
    label = case + f'-L{level:02}'
    proof = f.archive(FOLDER / d / (label+'.npz'), out, verify)
    print(d,label,'full',int(out['flags'][1:,0,-1].sum()),flush=True)
    return task, (proof, strata, stats, out['flags'], out['versus_G'], out['quality'])


def summarize(cases, results, verify):
    all_counts, responses, strata, route, files = [], [], [], [], {}
    for i, row in enumerate(cases):
        case = row['case']
        for level in LEVELS:
            by_arm, by_contrast, check_h, check_u = [], [], 0, 0
            for d in DS:
                proof, bins, stats, flags, direction, quality = results[i,level,d]
                files[f'{d}/{case}-L{level:02}.npz'] = proof
                require(np.array_equal(quality[0], results[i,1,d][-1][0]), 'original four roles')
                strata.extend(dict(case=case,level=level,dataset=d,**b) for b in bins)
                route.extend(dict(case=case,level=level,dataset=d,**r) for r in stats)
                check_h += sum(t['H'] for t in stats)
                check_u += sum(t['U'] for t in stats)
                by_arm.append(flags)
                by_contrast.append(direction)
                all_counts.extend(counts(row,level,d,flags,direction))
                responses.extend(effects(case,level,d,quality))
            require((check_h,check_u)==(int(row['triggered']),int(row['upper'])), 'same H and U')
            all_counts.extend(counts(row,level,'joint',np.logical_and.reduce(by_arm),
                              np.logical_and.reduce(by_contrast)))
    receipts = {k:replay.checked_csv(OUT/(k+'.csv'), a, verify)
                for k,a in [('cases',cases),('routes',route),('strata',strata),
                            ('comparisons',all_counts),('effects',responses)]}
    return files, receipts


def run(workers, verify, smoke):
    global POOL
    libraries, cases, old, protocol = load_data()
    print('materialized', len(cases), len(LEVELS), DS, flush=True)
    if smoke:
        case = cases[-1]
        for d in DS:
            for level in (1,0):
                out, _, stats = replay_case(libraries[d], case, level, old['archives'][d+'/'+case['case']])
                print(d, level, [r['movable'] for r in stats], int(out['flags'][1:,0,-1].sum()), flush=True)
        return
    replay.s.rs.fixed(FOLDER/'protocol.json',protocol,verify)
    jobs = [(i,level,d) for i in range(len(cases)) for level in LEVELS for d in DS]
    POOL = libraries, cases, old, verify
    try:
        with mp.get_context('fork').Pool(min(workers, len(jobs))) as pool:
            outputs = dict(pool.imap_unordered(solve,jobs))
    finally:
        POOL = None
    require(len(outputs) == len(jobs) == 252, 'complete matched sweep')
    files, tables = summarize(cases, outputs, verify)
    replay.s.rs.fixed(FOLDER/'accepted.json',dict(protocol=hashfile(FOLDER/'protocol.json'),
                      files=files,tables=tables), verify)
    print('verified' if verify else 'accepted', len(files), 'matched archives', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    cli.add_argument('--workers', type=int, default=9)
    opt = cli.parse_args()
    replay.install()
    FOLDER.mkdir(exist_ok=True,parents=True)
    with (FOLDER/'run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(opt.workers, opt.verify, opt.smoke)
