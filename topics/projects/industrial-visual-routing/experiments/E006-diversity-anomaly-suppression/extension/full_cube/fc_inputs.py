"""Read-only P40 projection of accepted FP64 answers and P34 gate inputs."""

from dataclasses import dataclass
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
import os
import sys

import numpy as np

from common6 import ALL, DS, R, STUDY, INDUSTRIAL, cohort, csv_rows, digest, hashfile, keyset, load, require, run_dir
from extension.gpu_reports import export_assess
from extension.spatial_coverage import wc_routes

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / part) for part in ('threshold_surface', 'site_intervention')]
import site_routes
import su_run as surface
import su_grid as h

PHASES = ('cal', 'test')
REF = tuple(h.REF)
HOST = tuple(h.hf.ARMS)
SITE = site_routes.ARMS
COVERAGE = wc_routes.ARMS
ARMS = (*HOST, *SITE, *COVERAGE)
COLUMNS = (*ARMS, *REF)
ENDPOINT = MappingProxyType({name: i for i, name in enumerate(ARMS)})
CONTROL = MappingProxyType({name: len(ARMS) + i for i, name in enumerate(REF)})
RISKS = RISK = h.RISK
CP = h.CP
SIGNALS = (*RISKS, CP)
READINGS = h.p.RULES
TRIPLES = h.TRIPLES
STATIC_COUNTS = ('micro_tp', 'fp', 'tp', 'inclusive_micro_tp', 'inclusive_fp', 'strict_micro_tp', 'strict_fp')
STATIC_RANK = ('auroc', 'ap', 'micro_at_05', 'merged_auroc', 'merged_ap', 'merged_micro_at_05')
TOL = h.ev.TOL
EPS = h.ev.EPS
EXTERNAL = ('DINO192', 'PC_MAP_1', 'PC_MAP_5')
CHALLENGER_PARAMETERS = {
    'PA_mean5': ('off', 'mean5 residual × first reference weight', 1., 0., 'off'),
    'PA_soft5': ('off', 'soft5 residual × first reference weight', 1., 0., 'off'),
    'PA_image': ('off', 'nearest-image reference', 1., 0., 'off'),
    'PA_patch': ('off', 'patch-level weight', 1., 0., 'off'),
    'PA_local': ('off', 'nearest-image reference + patch-level weight', 1., 0., 'off'),
    'DP_plain': ('log Schur residual', 'off', 0., 0., 'off'),
    'DP_ap': ('log Schur residual', 'log min-max AP', 2., 0., 'off'),
    'DP_question': ('log Schur residual', 'log min-max question relevance', 2., 0., 'off'),
    'FL_plain': ('facility coverage gain', 'off', 0., 0., 'off'),
    'CA_only': ('off', 'mean standardized block 8/16/24', 1., 0., 'off'),
    'CA_res': ('ten-neighbor residual', 'rank-mapped block 8/16/24 mean', 2., 0., 'off'),
    'CA_rank': ('ten-neighbor residual', 'rank-mapped block 8/16/24 mean', 2., .1, 'rank residual coverage'),
}
SOURCE_STAMPS = {
    'P17': '047d00812c9288ec69d0ef927c9d0743c2a3bf5c9cd2317ead5b4ba0638a35c1',
    'P19': '203666f26837c4283ac77dfb547ca9ab6c9687eed412816e47c75facd9e099a7',
    'P26': '4c4fb227262c436bb3f193217bf71dc5b04d7d9d48f09947a6154d00cad08fd0',
    'P34': '3c7dc428e4d41d815b847425a3c6b6682afaaa6fea7cb612804b7757d8aaff57',
    'P34_index': 'dbcbd49351a26be0bb726c66dbfffc997458b94d41955062e88d2b64a1cdd160',
}
require((len(HOST), len(SITE), len(COVERAGE), len(REF), len(COLUMNS)) == (225, 56, 60, 24, 365)
        and len(set(ARMS)) == 341 and len(set(REF)) == 24 and set(REF) - set(ARMS) == set(EXTERNAL)
        and all(name in ENDPOINT for row in TRIPLES for name in row), 'P40 endpoint inventory')


@dataclass(frozen=True)
class Product:
    name: str
    n: int
    y: np.ndarray
    scores: np.ndarray
    risk: np.ndarray
    cp: np.ndarray
    ids: tuple[str, ...]
    groups: tuple[str, ...]
    indices: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class ExactAP:
    weights: tuple[int, ...]
    numerators: tuple[tuple[int, ...], tuple[int, ...]]
    denominator: int

    def numerator(self, scores, y, *, merged=False):
        truth = np.asarray(y) > 0
        values = np.asarray(scores, dtype=np.float64)
        require(values.shape == truth.shape == (len(self.weights) - 1,) and np.isfinite(values).all(),
                'KSDD2 exact AP scores and labels')
        return h.ev.num(h.p.merge(values) if merged else values, truth, self.weights)


@dataclass(frozen=True)
class Inputs:
    products: MappingProxyType
    references: MappingProxyType
    axes: MappingProxyType
    exact: ExactAP
    static: MappingProxyType


def merge(scores):
    return h.p.merge(scores)


def _readonly(x):
    value = np.ascontiguousarray(x)
    value.setflags(write=False)
    return value


def catalog():
    """Return endpoint and control definitions in their exact matrix column order."""
    original = {x['id']: x for x in (*STUDY, *INDUSTRIAL)}
    # The checked-out design describes both new cells and historical aliases.
    import design
    factorial = {x["arm"]: x for x in design.ALL_ROWS}
    site = {row['arm']: row for row in site_routes.inventory()['arms']}
    coverage = {row['arm']: row for row in wc_routes.DESIGN}
    rows = []
    for column, arm in enumerate(COLUMNS):
        if arm in site:
            stage, source, params = 'P17', 'site_intervention/site_routes.py', site[arm]
        elif arm in coverage:
            stage, source, params = 'P19', 'spatial_coverage/wc_routes.py', coverage[arm]
        elif arm in h.s.b.p5.ARMS:
            stage, source = 'P26', 'challengers/PLAN.md'
            params = dict(zip(('d', 'a', 'lam', 'beta', 'c'), CHALLENGER_PARAMETERS[arm], strict=True))
        else:
            stage = 'P26'
            source = ('design.py' if arm in factorial else
                      '../industrial.csv' if arm in EXTERNAL else '../matrix.csv')
            require(arm in original or arm in factorial, 'missing endpoint definition ' + arm)
            params = {**original.get(arm, {}), **factorial.get(arm, {})}
        rows.append(dict(column=column, arm=arm, kind='endpoint' if column < len(ARMS) else 'control',
                         stage=stage, source=source, parameters=dict(params)))
    return tuple(rows)


def _record(path):
    require(path.is_file() and not path.stat().st_mode & 0o222, 'unsealed source ' + str(path))
    return load(path)


def _proof(path):
    return {'path': str(path.relative_to(R)), 'sha256': hashfile(path)}


def _seals():
    p26_lock = h.hf.LOCK
    host = _record(p26_lock)
    spec = host['design']
    require(host['stamp'] == SOURCE_STAMPS['P26'] == digest(spec)
            and tuple(spec['arms']) == HOST and tuple(spec['controls']) == REF
            and all(hashfile(h.hf.HERE / f) == v for f, v in spec['sources'].items()),
            'P26 endpoint seal')
    grid = surface.open_grid()
    root, receipt, _ = grid
    index_path = h.ROOT / 'index.json'
    index = _record(index_path)
    require(receipt['stamp'] == SOURCE_STAMPS['P34']
            and index['stamp'] == SOURCE_STAMPS['P34_index'] == digest(index['spec'])
            and index['spec']['scan'] == hashfile(root / 'accepted.json')
            and tuple(index['spec']['labels']) == tuple(dict.fromkeys((*REF, *h.ENDPOINTS))),
            'P34 scan and index seals')
    return grid, index['spec']


def _signed_block(tag, ds, phase, query, columns, stamp, evidence, expected=None):
    path = run_dir(tag)
    receipt_path = path / 'accepted.json'
    rec = _record(receipt_path)
    require(rec['experiment'] == stamp and rec['run'] == path.name
            and rec['dataset'] == ds and rec['phase'] == phase
            and rec['images'] == len(query) and rec['order'] == keyset(query)
            and tuple(rec['arms']) == columns
            and hashfile(path / 'jobs.json') == rec['jobs_sha256'], 'score receipt identity ' + tag)
    if expected is not None:
        require(hashfile(receipt_path) == expected, 'changed score parent ' + tag)
    score_path = path / 'scores.npy'
    require(not score_path.stat().st_mode & 0o222 and hashfile(score_path) == rec['scores_sha256'],
            'score hash ' + tag)
    matrix = np.load(score_path, mmap_mode='r', allow_pickle=False)
    require(matrix.shape == (len(query), len(columns)) and matrix.dtype == np.float64
            and np.isfinite(matrix).all(), 'score dimensions ' + tag)
    evidence[tag] = dict(receipt=_proof(receipt_path), scores=_proof(score_path), order=rec['order'])
    return matrix, rec


def _split(ds, phase, query, axes, index, evidence):
    factor = h.hf.w.p4.parent
    p5 = h.s.b.p5
    original = ('extra-' + phase + '-' + ds, 'challenge-' + phase + '-' + ds)
    factor_columns = tuple(factor.COMBINED)
    challenge_columns = tuple(p5.SCORED)
    x, _ = _signed_block(original[0], ds, phase, query, factor_columns, load(factor.LOCK)['stamp'],
                         evidence, index['parents'][original[0]])
    v, _ = _signed_block(original[1], ds, phase, query, challenge_columns, load(p5.SEAL)['stamp'],
                         evidence, index['parents'][original[1]])
    require(np.array_equal(x[:, :len(ALL)].view(np.uint64), v[:, :len(ALL)].view(np.uint64)),
            'P26 base and challenger overlap')
    history = {name: x[:, j] for j, name in enumerate(factor_columns)}
    history.update({name: v[:, j] for j, name in enumerate(challenge_columns) if name not in history})
    new = []
    for stage, prefix, arms, subdir in (('P17', 'site', SITE, 'site_intervention'),
                                        ('P19', 'coverage', COVERAGE, 'spatial_coverage')):
        columns = (*ALL, *arms)
        stamp = SOURCE_STAMPS[stage]
        tag = f'{prefix}-{phase}-{ds}'
        lock = R / 'extension' / subdir / 'protocol.json'
        seal = _record(lock)
        require(seal['stamp'] == stamp == digest(seal['spec']), 'score protocol seal ' + stage)
        m, rec = _signed_block(tag, ds, phase, query, columns, stamp, evidence)
        cuts = run_dir(f'{prefix}-cal-{ds}') / 'cuts.json'
        require(not cuts.stat().st_mode & 0o222 and hashfile(cuts) == rec['cuts_sha256']
                and (phase == 'cal' or rec['parents'][str(cuts)] == rec['cuts_sha256']),
                'test calibration binding ' + stage)
        if stage == 'P19':
            require(rec['protocol'] == hashfile(lock)
                    and rec['gram_exact_orders'] == len(query), 'P19 selector provenance')
        require(np.array_equal(x[:, :len(ALL)].view(np.uint64), m[:, :len(ALL)].view(np.uint64)),
                'original 64 anchor scores ' + stage)
        evidence[tag].update(protocol=_proof(lock), cuts=_proof(cuts))
        new.append(m[:, len(ALL):])
    values = np.column_stack([axes[f'{signal}-{phase}-{ds}'] for signal in SIGNALS])
    require(values.shape == (len(query), len(SIGNALS)) and values.dtype == np.float64
            and np.isfinite(values).all(), 'P34 signal geometry ' + str((ds, phase)))
    scores = np.column_stack([*(history[name] for name in HOST), *new, *(history[name] for name in REF)])
    require(scores.shape == (len(query), len(COLUMNS)), 'complete P40 matrix')
    return scores, values


def _products(ds, grid, index, evidence):
    root, _, axes = grid
    cal, test = (cohort(ds, phase)[1] for phase in PHASES)
    signed = load(root / 'inputs.json')['datasets'][ds]
    require(signed['arm_count'] == len(HOST)
            and tuple(signed['columns']) == tuple(dict.fromkeys((*HOST, *REF)))
            and all(keyset(rows) == signed[phase] for phase, rows in zip(PHASES, (cal, test), strict=True)),
            'P34 row identity')
    require(len({r['id'] for r in (*cal, *test)}) == len(cal) + len(test)
            and not ({r['group_id'] for r in cal} & {r['group_id'] for r in test})
            and all(r['source'] == ds and not r['gold'] for r in cal)
            and all(r['source'] == ds for r in test), 'group and partition integrity')
    cats = signed['cats']
    require(sorted({r['category'] for r in cal}) == sorted({r['category'] for r in test}) == cats,
            'P34 product order')
    c, z = _split(ds, 'cal', cal, axes, index, evidence)
    t, w = _split(ds, 'test', test, axes, index, evidence)
    labels = np.array([0 if not row['gold'] else 1 if row.get('micro') else 2 for row in test], np.int8)
    require(np.count_nonzero(labels == 1) == h.hf.DEN[ds], 'micro positives')
    products = []
    for name in cats:
        i = np.flatnonzero([r['category'] == name for r in cal])
        j = np.flatnonzero([r['category'] == name for r in test])
        value = np.concatenate((z[i], w[j]))
        rows = [*(cal[k] for k in i), *(test[k] for k in j)]
        products.append(Product(name, len(i), _readonly(labels[j]), _readonly(np.vstack((c[i], t[j]))),
                                _readonly(value[:, :len(RISKS)]), _readonly(value[:, -1]),
                                tuple(r['id'] for r in rows), tuple(r['group_id'] for r in rows),
                                (_readonly(i), _readonly(j))))
    return tuple(products)


def _comparison(products):
    return {part.name: (part.risk[:part.n], part.risk[part.n:], part.y,
                        part.scores[:part.n], part.scores[part.n:], None, *part.indices)
            for part in products}


def _verify_assessment(ds, products, static, evidence):
    metric_names = ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_at_05')
    for stage, arms in (('P17', SITE), ('P19', COVERAGE)):
        folder, records, sha = export_assess._source(stage, ds)
        audit = {}
        tables = {}
        for name in ('quality', 'thresholds', 'by_product'):
            path = folder / (name + '.csv')
            audit[name] = _proof(path)
            require(audit[name]['sha256'] == records[name]['sha256'], 'accepted assessment ' + name)
            rows = [row for row in csv_rows(path) if row['arm'] in arms]
            table = {(row['category'], row['arm']): row for row in rows}
            expected = len(arms) * (1 if name == 'quality' else len(products))
            require(len(rows) == len(table) == expected, stage + ' assessment cardinality ' + name)
            tables[name] = table
        indices = [ENDPOINT[arm] for arm in arms]
        whole = [[float(tables['quality']['ALL', arm][key]) for key in metric_names] for arm in arms]
        require(np.allclose(whole, static[indices][:, (0, 1, 2, 7, 8, 9)], atol=TOL, rtol=0),
                stage + ' signed aggregate scoring ' + ds)
        for part in products:
            matrix = part.scores[:, indices]
            c, t = matrix[:part.n], matrix[part.n:]
            kth = (95 * part.n + 99) // 100 - 1
            cuts = np.partition(c, kth, axis=0)[kth]
            witnessed = [float(tables['thresholds'][part.name, arm]['cutoff']) for arm in arms]
            require(np.array_equal(cuts, witnessed), stage + ' frozen calibration ' + part.name)
            observed = h.hf.scan.th.metrics(t.T, cuts, part.y)
            expected = [[float(tables['by_product'][part.name, arm][key])
                         for key in (*metric_names[:5], 'micro_tp_at_05')] for arm in arms]
            require(np.allclose(observed, expected, atol=TOL, rtol=0),
                    stage + ' signed product scoring ' + part.name)
        receipt = _proof(folder / 'accepted.json')
        require(receipt['sha256'] == sha, stage + ' assessment receipt drift')
        evidence[f'{stage}_assessment-{ds}'] = dict(receipt=receipt, **audit)


def _exact(products, ref):
    items = _comparison(products)
    modes = (h.hf.exact_base(items, COLUMNS), h.hf.exact_base(h.hf.rounded(items), COLUMNS))
    result = ExactAP(tuple(modes[0][3]), tuple(tuple(x[4]) for x in modes), modes[0][5])
    for nums, cuts in zip(result.numerators, ref['ap'], strict=True):
        require(np.allclose([n / result.denominator for n in nums], cuts, rtol=0, atol=TOL),
                'P34 KSDD2 exact AP controls')
    return result


def omission_margins(contributions, reference):
    """Apply P34 symmetric single-product deletion to one or more raw candidates."""
    values = np.asarray(contributions, dtype=np.float64)
    controls = np.asarray(reference, dtype=np.float64)
    require(values.ndim == 3 and values.shape[1:] == (len(controls), 6)
            and controls.shape == (values.shape[1], len(REF), 3) and values.shape[1] > 1,
            'raw candidate contributions and P34 product references')
    margins = values[:, :, [0, 1, 3]].copy()
    h.co.hf_omit._omit(values.sum(axis=1), margins, controls)
    return margins


@lru_cache(maxsize=1)
def _load():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source the CPU-only E006 runtime')
    grid, index = _seals()
    root, _, axes = grid
    host_path = run_dir('host-frontier-' + h.hf.SIGNALS[0])
    host = _record(host_path / 'accepted.json')
    require(host['stamp'] == SOURCE_STAMPS['P26'] and tuple(host['controls']) == REF
            and host['axes'] == hashfile(host_path / 'axes.npz'), 'P26 static scores receipt')
    evidence = {name: _proof(path) for name, path in {
        'P26_protocol': h.hf.LOCK,
        'P26_accepted': host_path / 'accepted.json',
        'P26_axes': host_path / 'axes.npz',
        'P34_protocol': h.LOCK,
        'P34_accepted': root / 'accepted.json',
        'P34_inputs': root / 'inputs.json',
        'P34_axes': root / 'axes.npz',
        'P34_index': h.ROOT / 'index.json',
    }.items()}
    products, references, static = {}, {}, {}
    with np.load(host_path / 'axes.npz', allow_pickle=False) as f:
        for ds in DS:
            products[ds] = _products(ds, grid, index, evidence)
            items = _comparison(products[ds])
            c, ref = h.hf.static(ds, items, COLUMNS)
            old = f[ds + '_static']
            ids = [*range(len(HOST)), *(CONTROL[arm] for arm in EXTERNAL)]
            require(np.allclose(c[ids], old, rtol=0, atol=TOL), 'P26 accepted static readouts ' + ds)
            point_path = h.ROOT / 'points' / ds / 'accepted.json'
            point = _record(point_path)
            require(point['digest'] == digest({k: v for k, v in point.items() if k not in ('digest', 'sealed')})
                    and point['design']['surface'] == SOURCE_STAMPS['P34_index']
                    and point['design']['categories'] == [part.name for part in products[ds]]
                    and tuple(point['design']['references']) == REF
                    and np.allclose(c[len(ARMS):], point['reference'], rtol=0, atol=TOL),
                    'P34 indexed reference readouts ' + ds)
            _verify_assessment(ds, products[ds], c, evidence)
            evidence['P34_points-' + ds] = _proof(point_path)
            references[ds] = MappingProxyType({name: _readonly(x) for name, x in ref.items()})
            static[ds] = _readonly(c)
    exact = _exact(products[h.K], references[h.K])
    protocol = dict(evidence=evidence, stages=SOURCE_STAMPS, datasets=list(DS), arms=list(ARMS),
                    controls=list(REF), signals=list(SIGNALS), readings=list(READINGS),
                    catalog_sha256=digest(catalog()), loader_sha256=hashfile(Path(__file__)))
    protocol['sha256'] = digest(protocol)
    data = Inputs(MappingProxyType(products), MappingProxyType(references),
                  MappingProxyType({name: _readonly(x) for name, x in axes.items()}),
                  exact, MappingProxyType(static))
    return data, protocol


def inputs():
    """Return the in-process snapshot of the authenticated P40 input data."""
    return _load()[0]


def protocol():
    """Return a JSON-ready copy of the source digests and input schema."""
    return deepcopy(_load()[1])
