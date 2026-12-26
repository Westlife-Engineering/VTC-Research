"""CPU-only sealed packets. No source images, masks or model scores."""
from functools import lru_cache
from importlib import import_module
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from expansion import bank, background, diagnostics, modes, structures
from expansion.catalog import OPS, permission
from signalops.provenance import canonical, digest, read, sha, write
from signalops.spectral import Spectral


@pytest.fixture
def packets(tmp_path, monkeypatch):
    # Only the two post-seal functions are used. Exclude the data loader when
    # running this module alone. The real dispatch and seal checks stay active.
    stub = SimpleNamespace(identities=None, data=None, manifest=None)
    with patch.dict(sys.modules, {'signalops.prepare': sys.modules.get('signalops.prepare', stub)}):
        dispatch = import_module("signalops.dispatch")
        monkeypatch.setattr(dispatch, 'TASKS', tmp_path/'tasks')
        yield Packets(tmp_path)


def _source(i, repeat=False):
    seed = 0 if repeat and i == 1 else i
    return Spectral(torch.rand((3, 47, 67), generator=torch.Generator().manual_seed(seed)))


@lru_cache(None)
def _diagnostic(op, blank):
    q = _source(0) if not blank else Spectral(torch.zeros(3, 47, 67))
    if op in modes.SPECS:
        return modes.compute(op, q)[1]
    if op in background.SPECS:
        return background.compute(op, q)[1]
    if op in structures.SPECS:
        return structures.compute(op, q, q if op == 'BlockPC' else None)[1]
    if op == 'R02':
        return dict(registration=dict(failed=blank, reason='degenerate' if blank else None))
    return {}


class Packets:
    def __init__(self, root):
        self.root = root
        self.out = root/'tables'
        self.out.mkdir()
        self.jobs, self.images, self.roster = [], [], {}

    def add(self, op, cat='a', db='a2', repeat=True, lattice=None):
        def key(i):
            return dict(uid=f'{cat}-{i}', effective=digest([cat, i]))

        methods = OPS[op]['outputs']
        k = permission(op)
        refs = [key(f'r{i}') for i in range(k)]
        support = [key('cal')]
        queries = [key(i) for i in range(5)]
        req = dict(op=op, arm='H', size=[67, 47], native=[67, 47], methods=methods,
                   support=support, queries=queries, reference=refs, protocol=digest('v1'))
        task = digest(['quality', req])
        job = dict(op=op, arm='H', cat=cat, task=task, methods=methods)
        self.jobs.append(job)
        path = self.root/'tasks'/task/'good'
        path.mkdir(parents=True)
        write(path.parent/'accepted.json', dict(attempt='good'))
        write(path/'request.json', req)
        uids = [v['uid'] for v in refs]
        info = dict(uids=uids, ms=1.0)
        folds = []
        if op in bank.INDEX:
            _, kind = bank.INDEX[op]
            frames = [_source(i, repeat) for i in range(k)]
            features = [bank.features(kind, f) for f in frames]
            info.update(**bank.fit(kind, features)[1], diagnostic_ms=10.)
            folds = bank.leave_one_out(kind, frames, features, uids)
        write(path/'heldout.json', folds)
        rows = []
        for i, key_row in enumerate(support + queries, -1):
            diag = _diagnostic(op, i <= 0)
            if op == 'Lattice' and lattice is not None:
                state = 'fallback' if i == 4 and cat == 'a' else 'stable'
                fail = state == 'fallback'
                diag = dict(diag, failed=fail, fallback='Q20' if fail else None, stable=not fail,
                            reason='no_sharp_peak' if fail else None)
            meta = dict(diagnostics=diag, solver_ms=100. if i < 0 else float(i+1))
            pred = dict(key_row, meta=meta, failed=False)
            if i == -1:
                pred['scores'] = dict.fromkeys(methods, 1.)
            else:
                uid = key_row['uid']
                group = f'{cat}-{[0, 1, 1, 2, 3][i]}'
                self.roster[uid] = dict(dataset=db, category=cat, group=group,
                                        lighting='test', label=i > 0, tiny=i > 0)
                pred['methods'] = {}
                for name in methods:
                    value = lattice[i-1] if lattice and i else 0.
                    pred['methods'][name] = dict(score=i, empty=i == 0, map_sha256=digest([uid, i]))
                    self.images.append(dict(uid=uid, db=db, category=cat, arm='H', group=group,
                                            kind='tiny' if i else 'normal', method=name, score=i,
                                            empty=i == 0, opened=np.nan if db == 'real' else i > 1,
                                            coverage=value if i else np.nan,
                                            miss=float(value == 0) if i else np.nan))
            rows.append(canonical(pred))
        (path/'pred.jsonl').write_bytes(b'\n'.join(rows))
        seal = dict(request=digest(req), methods=methods, reference=info,
                    files={n: sha(path/n) for n in ('pred.jsonl', 'heldout.json')})
        write(path/'seal.json', seal)
        return path

    def run(self):
        diagnostics.summarize(self.jobs, self.out, self.roster, pd.DataFrame(self.images[::-1]))

    def table(self, name, **where):
        rows = pd.read_csv(self.out/f'diag_{name}.csv')
        for field, value in where.items():
            rows = rows[rows[field] == value]
        return rows.reset_index(drop=True)


def test_equal_groups_classes_databases_and_absent_conditions(packets):
    p = packets
    for db, cat, values in [('a2', 'a', [1., 0., 1., 0.]), ('a2', 'b', [0.]*4), ('real', 'c', [1.]*4)]:
        p.add('Lattice', cat, db, lattice=values)
        p.add('Q20', cat, db)
    p.run()
    row = p.table('conditions', condition='stable', kind='tiny', db='both').iloc[0]
    assert row.frames == 11 and row.groups == 8 and row.classes == 3
    assert row.coverage == row.delta == ((0.75 + 0.)/2 + 1.)/2
    assert row.frames_up == 6 and row.groups_up == 5 and row.groups_equal == 3
    assert pd.isna(row.opened) and row.opened_n == 7
    fallback = p.table('conditions', condition='fallback', kind='tiny', db='both').iloc[0]
    assert fallback.frames == 1 and fallback.status == 'descriptive_missing_db'
    assert pd.isna(fallback.coverage) and fallback.equal_maps == 1
    a = p.table('condition_classes', category='a', condition='fallback', kind='tiny').iloc[0]
    assert a.frames == a.groups == 1 and a.coverage == a.control_coverage == 0
    missing = p.table('conditions', condition='fallback', kind='normal', db='both').iloc[0]
    assert missing.frames == 0 and missing.status == 'descriptive_empty'
    assert pd.isna(missing.groups_equal)


def test_mode_solver_and_search_units(packets):
    p = packets
    for op in [*modes.SPECS, *background.SPECS, *structures.SPECS, 'Q20', 'R02']:
        p.add(op)
    p.run()
    s = p.table('solvers', op='VMD', kind='tiny').iloc[0]
    assert s.frames == 4 and s.groups == 3
    assert s.solver_ms_total == 14 and s.solver_ms == pytest.approx((2.5+4+5)/3)
    assert s.convergence_n == 4 and s.reconstruction_linf_max < 1e-5
    cal = p.table('solvers', op='VMD', role='calibration').iloc[0]
    assert cal.frames == 1 and cal.solver_ms == 100 and cal.degenerate == 1
    assert cal.stop_counts == 'constant=1' and pd.isna(cal.unconverged)
    assert len(p.table('modes', kind='tiny')) == 17
    assert len(p.table('mode_frames', op='VMD')) == 6*6
    assert len(p.table('frames', op='VMD')) == 6
    assert p.table('modes', method='VMD_m3', kind='tiny').iloc[0].radius > 0
    assert p.table('modes', method='BEMD_m3', role='calibration').iloc[0].stop_counts == 'unattempted=1'
    assert p.table('modes', method='LogGabor_d3', kind='tiny').iloc[0].angle_deg == 60
    block = p.table('search', op='BlockPC', role='query', kind='normal').iloc[0]
    assert block.accepted == 0 and block.tests == block.fallback_blocks
    assert block.rejected_degenerate == block.tests and block.block_success_fraction == 0
    pc = p.table('conditions', op='BlockPC', condition='all_rejected', db='a2', kind='normal').iloc[0]
    assert pc.control == 'R02' and pc.control_failed == 1
    notch = p.table('search', op='Notch', role='calibration').iloc[0]
    assert notch.failed == notch.fallback == 1
    assert p.table('search', op='Graph', kind='tiny').iloc[0].tests > 0
    line = p.table('search', op='LineNFA', kind='tiny').iloc[0]
    assert line.tests == line.tests_17 + line.tests_33 and line.null == 'iid_uniform_axial'
    region = p.table('search', op='RegionNFA', kind='tiny').iloc[0]
    assert region.root_threshold_trials == 4*3*47*67 and region.null == 'exchangeable_ranks'
    assert region.tests == sum(region[f'components_{n}permille'] for n in (5, 20, 50))


def test_nested_banks_paired_loo_and_support(packets):
    p = packets
    for k in (4, 16):
        for kind in bank.SOLVERS:
            p.add(f'K{k}{kind}')
    for kind in ('Y', 'Pair', 'Wiener'):
        p.add('K4'+kind, 'b', 'real', repeat=False)
    p.run()
    summary = p.table('loo', category='a')
    assert len(summary) == 20 and (summary.folds == summary.k).all()
    assert (summary.distinct == summary.k).all() and (summary.train+1 == summary.k).all()
    assert len(p.table('folds', category='a')) == 20*10
    for k in (4, 16):
        win = p.table('wiener', category='a', k=k)
        fitted = win[win.scope == 'fitted'].iloc[0]
        no_fit = win[win.scope == 'no_fit'].iloc[0]
        assert fitted.folds == k-2 and no_fit.folds == no_fit.equal_vs_y == no_fit.equal_vs_pair == 2
        assert fitted.fitted_blocks == (k-2)*6
        on = win[win.scope == 'fitted_pixels'].iloc[0]
        assert on.folds == fitted.folds and on.wiener_rmse == pytest.approx(fitted.wiener_rmse)
        assert on.improved_vs_pair + on.degraded_vs_pair + on.equal_vs_pair == k-2
    assert p.table('loo', op='K4Wiener', category='b').iloc[0].no_fit == 1
    assert p.table('conditions', op='K4Wiener', kind='tiny', control='K4Pair',
                   db='real', condition='no_fit').iloc[0].frames == 4
    assert set(diagnostics.COMPACT) <= {f.name for f in p.out.iterdir()}


@pytest.mark.parametrize('fault', ['tamper', 'repeat', 'train', 'pair', 'mask', 'identity', 'duplicate'])
def test_reject_corrupt_evidence(packets, fault):
    p = packets
    for kind in ('Y', 'Pair', 'Wiener'):
        path = p.add('K4'+kind)
    if fault == 'identity':
        p.images[0]['group'] = 'wrong'
    elif fault == 'duplicate':
        p.images.append(p.images[0])
    else:
        folds = read(path/'heldout.json')
        seal = read(path/'seal.json')
        if fault == 'repeat':
            folds[0] = folds[1]
        elif fault == 'train':
            folds[0]['train'][0] = folds[0]['uid']
        else:
            folds[0]['pair_sha256' if fault == 'pair' else 'support_sha256'] = 'a'*64
        write(path/'heldout.json', folds)
        if fault != 'tamper':
            seal['files']['heldout.json'] = sha(path/'heldout.json')
            write(path/'seal.json', seal)
    with pytest.raises(ValueError):
        p.run()
    assert not list(p.out.iterdir())


def test_large_search_counts_and_standalone_graph(packets):
    p = packets
    p.add('Graph')
    p.run()
    assert p.table('search', op='Graph', kind='tiny').iloc[0].null == 'none'
    assert diagnostics._compact(1234567891.) == '1234567891'


def test_joint_catalog_and_primary_times(packets):
    p = packets
    for op in OPS:
        p.add(op, 'sheet_metal')
    p.run()
    assert len(p.table('solvers')) == 3*len(OPS)
    assert len(p.table('frames')) == 6*len(OPS)
    assert p.table('solvers').solver_ms_total.sum() == 115*len(OPS)
    assert set(diagnostics.COMPACT) <= {f.name for f in p.out.iterdir()}
