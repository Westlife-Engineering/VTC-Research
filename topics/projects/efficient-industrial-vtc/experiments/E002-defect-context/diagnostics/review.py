"""Lock E002 review hypotheses and sample the separate Real-IAD confirmation role."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .cohort import (CAMERAS, PAIR_LIMIT, REVISION, SEED, _area_bin, _digest, _images,
                     _letter_counts, _pair_candidates, _pair_records, _pick_pairs,
                     _record_native, _write_jsonl)
from .editplan import DIVISORS, SELECTORS
from .questions import DEFECT_LABELS, labels, make_controls, make_questions, model_request, order_key


PRELOCK_SCHEMA = 'e002-review-prelock-v1'
SOURCE_ROLE = 'confirmation'
REVIEW_ROLE = 'sealed-review'
CATEGORY_COUNT = 24
REQUIRED_ARTIFACTS = {'design', 'selection', 'training', 'calibration',
                      'matchcheck', 'power', 'timing_power', 'timing_source'}
PRIMARY_ARTIFACTS = {'criteria', 'primary_summary', 'joint_planning', 'decision_program'}
CATALOG_NAME = 'catalog.jsonl'
CODE_FILES = ('review.py', 'cohort.py', 'questions.py', 'editplan.py', 'geometry.py', 'operators.py',
              'runner.py', 'panel.py', 'host_records.py', 'receipts.py', 'controls.py', 'controlscore.py',
              'analysis.py', 'effects.py', 'effects_reads.py', 'effects_stats.py', 'graph_b1.py', 'accelerated.py',
              'exhibit.py', 'auto_joint.py', 'selection_audit.py')
UPSTREAM = ('real_eval/quality.py', 'real_eval/stimuli.py', 'real_eval/scoring.py', 'real_eval/paired.py',
            'real_eval/latency_power.py', 'real_eval/timescore.py', 'real_eval/time_export.py',
            'real_eval/job.py', 'ivt/estimates.py', 'ivt/model.py', 'ivt/route.py', 'ivt/spec.py')
EFFECTS_CODE = {'effects.py', 'effects_reads.py', 'effects_stats.py'}
TIMING_PROBABILITIES = ('p50_coverage', 'p95_coverage', 'p50_nondegenerate', 'p95_nondegenerate',
                        'p50_pass', 'p95_pass', 'timing_pass', 'timing_mc_lo', 'timing_mc_hi')


def _canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode()


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError('Require an independently recorded SHA-256')
    return value


def _locked_bytes(path, expected):
    _sha(expected)
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f'Frozen file changed: {path}')
    return payload


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _reference(ref, base):
    if not isinstance(ref, dict) or set(ref) != {'path', 'sha256'} or not _text(ref['path']):
        raise ValueError('Require a file path and SHA-256 for every frozen evidence record')
    return {'path': str((base / ref['path']).resolve()), 'sha256': _sha(ref['sha256'])}


def _protocol():
    here = Path(__file__).resolve()
    e1 = here.parents[2] / 'E001-lightweight-routing'
    e3 = here.parents[2] / 'E003-real-iad-scorer'
    code = {name: _digest(here.with_name(name)) for name in CODE_FILES}
    code.update({'E002/' + name: _digest(here.parent.parent / name) for name in
                 ('decision_tables.py', 'panel_release.py', 'dose_summary.py', 'panel_figures.py')})
    code.update({'E001/' + name: _digest(e1 / name) for name in UPSTREAM})
    code.update({'E003/s0/' + path.name: _digest(path) for path in sorted((e3 / 's0').glob('*.py'))})
    code.update({'E003/' + name: _digest(e3 / name) for name in ('valgate.py', 'blocks.py')})
    code.update({p.name: _digest(p) for pat in ('power*.py', 'matchcheck*.py')
                 for p in sorted(here.parent.glob(pat))})
    return {'dataset_revision': REVISION, 'seed': SEED, 'source_role': SOURCE_ROLE,
            'role': REVIEW_ROLE, 'category_count': CATEGORY_COUNT, 'pairs_per_category': PAIR_LIMIT,
            'divisors': list(DIVISORS), 'code_sha256': code}


def _spec(spec, base):
    if not isinstance(spec, dict) or set(spec) != {'data_lock', 'artifacts', 'selectors', 'hypotheses'}:
        raise ValueError('Require data_lock, artifacts, selectors, and hypotheses in the prelock specification')
    artifacts = spec['artifacts']
    selectors = spec['selectors']
    if (not isinstance(selectors, list) or selectors != [s for s in SELECTORS if s in selectors]
            or 'uniform' not in selectors):
        raise ValueError('List available selectors in protocol order, including uniform')
    required = REQUIRED_ARTIFACTS if 's0' in selectors else REQUIRED_ARTIFACTS - {'training'}
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        raise ValueError('Require design, selection, calibration and any selected S0 training evidence')
    if tuple(selectors) == SELECTORS and not PRIMARY_ARTIFACTS <= artifacts.keys():
        raise ValueError('The three-selector comparison requires joint evidence and the registered criteria')
    hypotheses = spec['hypotheses']
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError('Require at least one frozen hypothesis with subgroups and a criterion')
    ids = set()
    for row in hypotheses:
        if (not isinstance(row, dict) or set(row) != {'id', 'contrast', 'direction', 'subgroups', 'criterion'}
                or not all(_text(row[key]) for key in ('id', 'contrast', 'direction', 'criterion'))
                or not isinstance(row['subgroups'], list) or not row['subgroups']
                or not all(_text(subgroup) for subgroup in row['subgroups']) or row['id'] in ids):
            raise ValueError('Each hypothesis requires a unique ID, contrast, direction, subgroups, and criterion')
        ids.add(row['id'])
    return {'data_lock': _reference(spec['data_lock'], base),
            'artifacts': {name: _reference(ref, base) for name, ref in artifacts.items()},
            'selectors': selectors, 'hypotheses': hypotheses}


def _design_ready(spec):
    """Bind an actual full development analysis before any confirmation scan."""
    from .exhibit import REQUIRED
    from .runner import CALIBRATION, DESIGN, DESIGN_SHA, HOST_SHA, S0, pointwise

    refs, selectors = spec['artifacts'], spec['selectors']
    design = json.loads(Path(refs['design']['path']).read_bytes())
    cal = json.loads(Path(refs['calibration']['path']).read_bytes())
    lock = spec['data_lock']
    if (refs['design'] != {'path': str((DESIGN/'summary.json').resolve()), 'sha256': DESIGN_SHA}
            or Path(refs['calibration']['path']) != CALIBRATION.resolve()
            or design['inputs'].get(lock['path']) != lock['sha256']
            or cal['cohort_sha256'] != DESIGN_SHA or cal['n'] != design['calibration_images']
            or cal['projection'] != 'last' or cal['full'] != 'full' or cal['edge'] != 672):
        raise ValueError('Design, calibration or data lock mismatch')
    winner = None
    if 's0' in selectors:
        if Path(refs['training']['path']) != (S0/'formal/final.json').resolve():
            raise ValueError('Require the actual S0 final decision')
        _, winner = pointwise(refs['training']['sha256'], HOST_SHA, 'cpu')
    path = Path(refs['selection']['path'])
    proof = json.loads(path.read_bytes())
    if (path.name != 'evidence.json' or proof.get('analysis') != 'effects' or proof.get('scope') != 'all'
            or proof.get('cohort') != DESIGN_SHA or proof.get('selectors') != selectors
            or proof.get('calibration') != refs['calibration']['sha256']
            or proof.get('wrapper') != _digest(Path(__file__).with_name('receipts.py'))
            or not proof.get('e001') or proof.get('effects') != proof.get('summary_sha256')):
        raise ValueError('Require full design effects with matching selectors and calibration')
    summary = json.loads(_locked_bytes(path.with_name('summary.json'), proof['effects']))
    _check_selection(design, cal, summary, proof, winner)
    _check_analysis_outputs(path, summary, 'effects', REQUIRED['effects'], EFFECTS_CODE)
    _check_planning(refs, proof, summary)
    if tuple(selectors) == SELECTORS:
        _check_primary(spec, proof, summary)


def _check_primary(spec, proof, effects):
    """Recheck the all-selector deletion decision against both design analyses and planning."""
    refs = spec['artifacts']
    here = Path(__file__).resolve().parent

    def load(key):
        return json.loads(_locked_bytes(Path(refs[key]['path']), refs[key]['sha256']))

    criteria = load('criteria')
    order = ['D-remove-location', 'D-complement', 'context', 'B-proxy', 'normal-and-readout', 'full-controls']
    if (criteria != spec['hypotheses'] or [r['id'] for r in criteria] != order
            or refs['criteria']['sha256'] != _digest(here.parent/'review_hypotheses.json')
            or refs['decision_program']['sha256'] != _digest(here/'primary_summary.py')):
        raise ValueError('Criteria or primary decision code do not match the declared hypotheses')
    primary, planning = load('primary_summary'), load('joint_planning')
    columns = [(s, 576//d) for s in ('visionselector', 's0') for d in DIVISORS]
    n = effects['pairs']
    if (primary['schema'] != 'e002-primary-audit-v1' or primary['scope'] != 'all'
            or primary['split'] != 'design' or primary['pairs'] != n or primary['frozen_pairs'] != n
            or primary['cohort_sha256'] != proof['cohort']
            or primary['sources'] != [refs[k]['sha256'] for k in ('selection', 'matchcheck')]
            or primary['script_sha256'] != refs['decision_program']['sha256']
            or primary['exhibit_sha256'] != _digest(here/'exhibit.py')
            or [(r['selector'], r['k']) for r in primary['columns']] != columns
            or [r['direction'] for r in primary['columns']] != primary['four_directions']):
        raise ValueError('Primary panel is not the matching full design analysis')
    expected = dict(schema='e002-primary-planning-v1', scope='all', role='design', objects=n,
                    primary=order[0], metric='location/strict-correct', direction=-1, assumed_true_effect=-.05,
                    cohort=proof['cohort'], power_sha256=refs['power']['sha256'], effects_runs=proof['runs_sha256'],
                    inner=2000, outer=256, seed=421024, reference=.8, formal_acceptance_size='insufficient-evidence')
    code = ('power.py', 'power_stats.py', 'power_primary.py', 'receipts.py')
    if (any(planning.get(k) != v for k, v in expected.items())
            or planning['code'] != {k: _digest(here/k) for k in code}
            or [(r['selector'], r['k']) for r in planning['columns']] != columns
            or sum(planning['classes'].values()) != n or not planning['projections']
            or planning['projections'][0]['allocation'] != 'observed-allocation'
            or planning['projections'][0]['objects'] != n):
        raise ValueError('Joint planning does not match the complete design and power receipts')
    origin = Path(refs['primary_summary']['path'])
    counts, class_counts = {}, {}
    for filename, meta in primary['tables'].items():
        path = origin.with_name(filename)
        if path.stat().st_size != meta['bytes'] or _digest(path) != meta['sha256']:
            raise ValueError('Primary table changed after analysis')
        if not re.fullmatch(r'primary(?:-classes)?-[0-9]+\.csv', filename):
            continue
        with path.open(newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                key = (row['selector'], int(row['k']))
                if key not in columns:
                    continue
                target = class_counts.setdefault(key, {}) if 'category' in row else counts
                entry = row.get('category', key)
                if entry in target:
                    raise ValueError('Duplicate primary denominator')
                target[entry] = int(row['comparable'])
    for key, panel in zip(columns, planning['columns'], strict=True):
        if counts.get(key) != panel['comparable'] or class_counts.get(key) != panel['by_class']:
            raise ValueError('Primary effects and planning do not have the same eligible objects by category')


def _check_analysis_outputs(path, stats, name, required_files, required_code):
    code = stats['analysis_code_sha256']
    if (set(code) != required_code
            or any(_digest(Path(__file__).with_name(k)) != h for k, h in code.items())):
        raise ValueError(f'Analysis source changed or is incomplete for {name}')
    if set(stats['files']) != required_files:
        raise ValueError(f'Incomplete {name} analysis')
    for file, spec in stats['files'].items():
        item = path.with_name(file)
        if item.stat().st_size != spec['bytes'] or _digest(item) != spec['sha256']:
            raise ValueError(f'Analysis output changed at {item}')


def _check_planning(refs, proof, effects):
    """Require independent analyses of the same development receipts before selection."""
    from .exhibit import REQUIRED
    from .matchcheck import SCHEMA as MATCH
    from .power import SCHEMA as POWER
    from .power_export import ANALYSIS_FILES, PLAN

    def identity(record):
        return {k: v for k, v in record.items() if k not in ('summary_sha256', 'effects', 'analysis')}

    for name, schema in (('matchcheck', MATCH), ('power', POWER)):
        p = Path(refs[name]['path'])
        record = json.loads(_locked_bytes(p, refs[name]['sha256']))
        if (p.name != 'evidence.json' or record['analysis'] != name or record['effects'] is not None
                or identity(record) != identity(proof)):
            raise ValueError(f'Unmatched development receipts for {name}')
        stats = json.loads(_locked_bytes(p.with_name('summary.json'), record['summary_sha256']))
        fields = ('cohort_sha256', 'pairs', 'frozen_pairs', 'views', 'questions', 'threshold', 'band')
        if stats['schema'] != schema or any(stats[k] != effects[k] for k in fields):
            raise ValueError(f'Unverified design parameters for {name}')
        if name == 'power':
            if (not stats['complete_design'] or stats['scope'] != 'development-design'
                    or stats['studies'] <= 0 or stats['formal_acceptance_size'] != 'insufficient-evidence'
                    or any(stats.get(k) != v for k, v in PLAN.items())):
                raise ValueError('Unverified power design or unsupported formal sample size')
            required, code = set(ANALYSIS_FILES), EFFECTS_CODE | {'power.py', 'power_stats.py'}
        else:
            if stats['selectors'] != proof['selectors']:
                raise ValueError('Tight matching selector roster changed')
            required, code = REQUIRED['matchcheck'], EFFECTS_CODE | {'matchcheck.py', 'geometry.py'}
        _check_analysis_outputs(p, stats, name, required, code)
    _check_timing(refs['timing_source'], refs['timing_power'], proof['cohort'])


def _timing_targets(source, cohort):
    from real_eval.time_export import DIRECTIONS, SCHEMA, TARGETS, slots
    from real_eval.timescore import BOOTSTRAPS

    if (source.get('schema') != SCHEMA or source.get('provenance') != 'local-measurement'
            or source.get('design_sha256') != cohort or source.get('issues') != []):
        raise ValueError('Require a clean E001 timing summary on the same design')
    expected_slots = slots('main')
    denominators = dict(requests=284, unique_questions=142, objects=48, categories=CATEGORY_COUNT,
                        repeats=BOOTSTRAPS)
    paths, exits, ratios = set(), set(), {}
    for group in source['pair_groups']:
        if ((group['scope'], group['edge'], group['projection'], group['suite'], group['fixed'])
                != ('main', 672, 'last', 'wall', 0) or group['candidate'] not in TARGETS):
            continue
        arm = group['candidate']
        pairs = {(p['shard'], p['direction']): p for p in group['pairs']}
        if (arm in ratios or group['complete'] is not True or group['missing'] != []
                or len(group['timing_schedules']) != 1
                or pairs.keys() != expected_slots or len(group['pairs']) != len(expected_slots)):
            raise ValueError(f'Incomplete or duplicate E001 timing pairs for {arm}')
        for shard, direction in expected_slots:
            pair = pairs[shard, direction]
            if (len(pair['gpu']) != 2 or not all(_text(part) for part in pair['gpu'])
                    or pair['gpu'] != pairs[shard, DIRECTIONS[0]]['gpu']):
                raise ValueError(f'Inconsistent E001 timing device for {arm}')
            for role in ('full', 'candidate'):
                path, exit_sha = pair[role], _sha(pair[role + '_exit_sha256'])
                if not _text(path) or not Path(path).is_absolute() or path in paths or exit_sha in exits:
                    raise ValueError(f'Missing or reused E001 timing receipt for {arm}')
                paths.add(path)
                exits.add(exit_sha)
        stats = group['subsets']['both']['all']
        if any(stats.get(key) != value for key, value in denominators.items()):
            raise ValueError(f'Unexpected E001 timing denominators for {arm}')
        p50, p95 = (stats['e2e'][field] for field in ('p50_ratio', 'p95_ratio'))
        if not all(math.isfinite(value) and value > 0 for value in (p50, p95)):
            raise ValueError(f'Invalid E001 timing ratios for {arm}')
        ratios[arm] = p50, p95
    if ratios.keys() != set(TARGETS):
        raise ValueError('Require all E001 timing targets in the complete automatic design')
    return ratios


def _check_timing(source_ref, power_ref, cohort):
    from real_eval import latency_power

    source = json.loads(_locked_bytes(Path(source_ref['path']), source_ref['sha256']))
    ratios = _timing_targets(source, cohort)
    path = Path(power_ref['path'])
    report = json.loads(_locked_bytes(path, power_ref['sha256']))
    targets = dict(latency_power.SCENARIOS)
    expected = set(product(ratios, latency_power.PER_CLASS, targets))
    required = dict(schema='vtc-real-timing-planning-v1', provenance='estimate',
                    source=source_ref['sha256'], design_sha256=cohort,
                    algorithm=_digest(Path(latency_power.__file__)), pilot_objects=48, classes=CATEGORY_COUNT,
                    outer=latency_power.OUTER, inner=latency_power.BOOTSTRAPS, seed=latency_power.SEED,
                    rows=len(expected), formal_size='undetermined')
    if any(report.get(k) != v for k, v in required.items()):
        raise ValueError('Require complete automatic-task latency planning on the same design')
    csv_path = path.with_name('planning.csv')
    data = _locked_bytes(csv_path, report['file_sha256'])
    reader = csv.DictReader(StringIO(data.decode('utf-8'), newline=''))
    fields = ('arm', 'scenario', 'per_class', 'objects', 'rescale', 'population_p50_ratio',
              'population_p95_ratio', *TIMING_PROBABILITIES, 'timing_ref80')
    if reader.fieldnames != list(fields):
        raise ValueError('Unexpected latency planning columns')
    for row in reader:
        if None in row or None in row.values():
            raise ValueError('Incomplete or extra latency planning values')
        arm, n, scenario = row['arm'], int(row['per_class']), row['scenario']
        key = (arm, n, scenario)
        if key not in expected or int(row['objects']) != CATEGORY_COUNT * n:
            raise ValueError('Unexpected or duplicate latency planning scenario')
        expected.remove(key)
        p50, p95 = ratios[arm]
        target = targets[scenario]
        factor = 1. if target is None else target / p50
        scaled = dict(rescale=factor, population_p50_ratio=p50*factor, population_p95_ratio=p95*factor)
        if any(not math.isclose(float(row[k]), value, rel_tol=1e-12) for k, value in scaled.items()):
            raise ValueError('Latency planning scenario disagrees with its E001 timing source')
        if (any(not 0 <= float(row[k]) <= 1 for k in TIMING_PROBABILITIES)
                or row['timing_ref80'] != str(float(row['timing_pass']) >= .80)):
            raise ValueError('Invalid latency planning probability')
    if expected:
        raise ValueError('Missing latency planning scenarios')


def _check_selection(design, cal, summary, proof, winner):
    jobs = proof['jobs']
    selectors = proof['selectors']
    pairs = design['design_pairs']
    questions = sum(design['question_counts'].values())
    expected = {'full'} | {f'{tag}-{d}' for name, tag in [('uniform', 'uniform'), ('visionselector', 'vs')]
                           if name in selectors for d in DIVISORS}
    comparisons = proof['comparisons']
    if (not jobs or len({r['run_id'] for r in jobs}) != len(jobs)
            or any(r['s0'] != winner or r['images'] <= 0 for r in jobs)
            or sum(r['images'] for r in jobs) != 2*pairs or proof['images'] != 2*pairs
            or sum(r['counts']['questions'] for r in jobs) != questions
            or set(comparisons) != expected or any(r['n'] != questions for r in comparisons.values())):
        raise ValueError('Missing, duplicate or unmatched design receipts')
    required = dict(schema='e002-effects-v1', split='design', cohort_sha256=proof['cohort'],
                    selectors=selectors, divisors=list(DIVISORS), pairs=pairs, frozen_pairs=pairs,
                    views=2*pairs, pieces=2*pairs, questions=questions,
                    threshold=cal['threshold'], band=cal['noise_band'])
    if any(summary.get(k) != value for k, value in required.items()):
        raise ValueError('Incomplete design analysis or mismatched measurement protocol')


def _prerequisites(spec):
    data_ref = spec['data_lock']
    path = Path(data_ref['path'])
    if path.name != 'lock.json':
        raise ValueError('Require the frozen E003 data lock.json')
    data = json.loads(_locked_bytes(path, data_ref['sha256']))
    categories = data.get('training_categories')
    if (data.get('schema') != 'realiad-s0-data-v1' or data.get('dataset_revision') != REVISION
            or data.get('seed') != SEED or not isinstance(categories, list) or len(categories) != CATEGORY_COUNT
            or not all(_text(cat) for cat in categories) or len(set(categories)) != CATEGORY_COUNT
            or set(categories).intersection(data['held_out'])):
        raise ValueError('Require the pinned Real-IAD data lock and its 24 trained categories')
    _sha(data['files'][CATALOG_NAME])
    release = Path(data['dataset_root']).resolve()
    seen = set()
    for ref in spec['artifacts'].values():
        artifact = Path(ref['path'])
        if (artifact in seen or artifact == release or release in artifact.parents
                or artifact == path.parent or path.parent in artifact.parents):
            raise ValueError('Evidence artifacts must be distinct files outside data and release directories')
        seen.add(artifact)
        if _digest(artifact) != ref['sha256']:
            raise ValueError(f'Frozen evidence artifact changed: {artifact}')
    _design_ready(spec)
    return data


def _new_path(path, spec, data):
    path = path.resolve()
    roots = (Path(spec['data_lock']['path']).parent, Path(data['dataset_root']).resolve())
    if any(path == root or root in path.parents for root in roots):
        raise ValueError('Output must be separate from the data and release directories')
    if path.exists():
        raise FileExistsError(f'A frozen output already exists: {path}')
    return path


def freeze_prelock(spec_path, output):
    spec = _spec(json.loads(spec_path.read_bytes()), spec_path.resolve().parent)
    data = _prerequisites(spec)
    output = _new_path(output, spec, data)
    payload = _canonical({'schema': PRELOCK_SCHEMA, 'protocol': _protocol(), 'spec': spec})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.review-prelock-', dir=output.parent) as tmp:
        staged = Path(tmp) / 'prelock.json'
        staged.write_bytes(payload)
        os.link(staged, output)
    return sha256(payload).hexdigest()


def _confirmation_views(path, catalog_sha, categories):
    """Decode confirmation rows only, using E003's canonical JSONL encoding."""
    digest = sha256()
    views, owners = {}, {}
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            if b'"role": "confirmation"' not in line:
                continue
            row = json.loads(line)
            if row['role'] != SOURCE_ROLE:
                raise ValueError('Unexpected role in confirmation-catalog row')
            group, category, view = row['group_id'], row['category'], row['view_id']
            if (category not in categories or view in views or view != row['image_member']
                    or row['camera'] not in CAMERAS or not all(_text(k) for k in (group, view, row['object_id']))):
                raise ValueError(f'Invalid, out-of-scope, or repeated audited view: {view}')
            for key in ('group_id', 'object_id', 'source_sha256', 'rgb_sha256'):
                value = row[key]
                if value is not None and owners.setdefault((key, value), (category, group)) != (category, group):
                    raise ValueError(f'Incompatible audited membership for {key}: {view}')
            views[view] = row
    if digest.hexdigest() != catalog_sha:
        raise ValueError(f'Catalog failed the frozen E003 SHA-256: {path}')
    return views


def _select(views, categories):
    by_category = defaultdict(list)
    for row in views.values():
        by_category[row['category']].append(row)
    selected, details = [], {}
    for category in sorted(categories, key=lambda cat: order_key(SEED, 'category', cat)):
        rows = by_category[category]
        candidates, mixed = _pair_candidates(rows, seed=SEED)
        pairs = _pick_pairs(candidates, PAIR_LIMIT, seed=SEED, s0_groups=())
        selected.extend(pairs)
        details[category] = {
            'review_pairs': len(pairs), 'pair_target': PAIR_LIMIT, 'shortfall': PAIR_LIMIT - len(pairs),
            'source_visibility_counts': dict(Counter(row['visibility'] for row in rows)),
            'mixed_normal_anomaly_groups_excluded': len(mixed),
            'available_matched_cameras': sorted({v['camera'] for v, _ in candidates}),
            'available_matched_visible_area_bins': sorted({_area_bin(v) for v, _ in candidates}),
            'camera_counts': dict(Counter(v['camera'] for v, _ in pairs)),
            'visible_area_counts': dict(Counter(_area_bin(v) for v, _ in pairs)),
        }
    return selected, details


def _code_conflicts(views):
    codes, conflicts = defaultdict(set), set()
    for row in views.values():
        if row['object_defect_code'] in DEFECT_LABELS:
            group = row['group_id']
            codes[group].add(row['object_defect_code'])
            if row['official_view_code'] in DEFECT_LABELS:
                codes[group].add(row['official_view_code'])
            if row.get('filename_code') is not None:
                conflicts.add(group)
    return conflicts | {group for group, values in codes.items() if len(values) > 1}


def _materialize(root, views, categories, prelock, prelock_bytes, inputs):
    pairs, details = _select(views, categories)
    paired_rows = [row for pair in pairs for row in pair]
    if len({r['group_id'] for r in paired_rows}) != len(paired_rows):
        raise ValueError('Review must use distinct physical groups across all pairs')
    by_archive = defaultdict(list)
    for row in paired_rows:
        by_archive[row['archive_path']].append(row)
    mates = {v['view_id']: n['view_id'] for pair in pairs for v, n in (pair, pair[::-1])}
    conflicts = _code_conflicts(views)
    images, truth, gaps = {}, {}, []
    (root / 'native').mkdir()
    for path, rows in sorted(by_archive.items()):
        with ZipFile(path) as archive:
            for row in sorted(rows, key=lambda r: archive.getinfo(r['image_member']).header_offset):
                view = row['view_id']
                image, mask = _record_native(root, archive, row)
                targets, missing, counts = labels(row, mask, conflicting_group=row['group_id'] in conflicts)
                image.update(role=REVIEW_ROLE, source_role=SOURCE_ROLE, quadrant_mask_pixels=counts,
                             area_bin=_area_bin(row) if row['visibility'] == 'visible' else None,
                             overlaps_s0_design=False)
                images[view], truth[view] = image, targets
                gaps.extend({'view_id': view, 'kind': kind, 'reason': reason} for kind, reason in sorted(missing.items()))
    questions = make_questions(truth, set(), seed=SEED)
    native = {view: row['native_image'] for view, row in images.items()}
    controls, control_gaps = make_controls(questions, mates, native, seed=SEED)
    products = {
        'design_images.jsonl': _images(images, paired_rows),
        'design_pairs.jsonl': _pair_records(pairs),
        'questions.jsonl': questions,
        'question_gaps.jsonl': gaps,
        'model_requests.jsonl': (model_request(q, native[q['view_id']]) for q in questions),
        'controls.jsonl': controls,
        'control_requests.jsonl': (model_request(q, q['native_image']) for q in controls),
        'control_gaps.jsonl': control_gaps,
    }
    for name, rows in products.items():
        _write_jsonl(root, name, rows)
    (root / 'prelock.json').write_bytes(prelock_bytes)
    count = len(pairs)
    target = CATEGORY_COUNT * PAIR_LIMIT
    summary = {
        'schema': 'realiad-automatic-questions-v1', 'role': REVIEW_ROLE, 'source_role': SOURCE_ROLE,
        'dataset_revision': REVISION, 'seed': SEED, 'inputs': inputs,
        'selectors': prelock['spec']['selectors'], 'hypothesis_ids': [r['id'] for r in prelock['spec']['hypotheses']],
        'prelock_sha256': sha256(prelock_bytes).hexdigest(), 'code_sha256': prelock['protocol']['code_sha256'],
        'design_pairs': count, 'review_pairs': count, 'visible_images': count, 'normal_images': count,
        'target_pairs': target, 'pair_shortfall': target - count, 'per_category': details,
        'letter_counts': {REVIEW_ROLE: _letter_counts(questions, set())['design']},
        'question_counts': dict(Counter(q['kind'] for q in questions)),
        'question_gaps': dict(Counter(f"{q['kind']}:{q['reason']}" for q in gaps)),
        'control_counts': dict(Counter(f"{q['variant']}:{q['kind']}" for q in controls)),
        'control_gaps': dict(Counter(f"{q['variant']}:{q['kind']}:{q['reason']}" for q in control_gaps)),
        'joint_metric_status': 'missing-structure-ground-truth',
        'files': {name: _digest(root / name) for name in (*products, 'prelock.json')},
    }
    (root / 'summary.json').write_bytes(_canonical(summary))
    return summary


def sample(prelock_path, expected, output):
    payload = _locked_bytes(prelock_path, expected)
    prelock = json.loads(payload)
    if (prelock.get('schema') != PRELOCK_SCHEMA or prelock.get('protocol') != _protocol()
            or _canonical(prelock) != payload):
        raise ValueError('Require the canonical prelock and unchanged review protocol')
    spec = _spec(prelock['spec'], prelock_path.resolve().parent)
    if spec != prelock['spec']:
        raise ValueError('Prelock must contain resolved frozen evidence paths')
    data = _prerequisites(spec)
    output = _new_path(output, spec, data)
    categories = data['training_categories']
    catalog = Path(spec['data_lock']['path']).with_name(CATALOG_NAME)
    catalog_sha = data['files'][CATALOG_NAME]
    views = _confirmation_views(catalog, catalog_sha, set(categories))
    inputs = {ref['path']: ref['sha256'] for ref in (spec['data_lock'], *spec['artifacts'].values())}
    inputs[str(catalog)] = catalog_sha
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.realiad-review-', dir=output.parent) as tmp:
        staging = Path(tmp) / 'cohort'
        staging.mkdir()
        summary = _materialize(staging, views, categories, prelock, payload, inputs)
        staging.rename(output)
    return {'summary_sha256': _digest(output / 'summary.json'),
            **{key: summary[key] for key in ('review_pairs', 'visible_images', 'normal_images', 'pair_shortfall')}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    lock = commands.add_parser('prelock', help='verify existing evidence and publish the preregistration')
    lock.add_argument('--spec', type=Path, required=True)
    lock.add_argument('--output', type=Path, required=True)
    review = commands.add_parser('sample', help='sample using the independently recorded prelock SHA-256')
    review.add_argument('--prelock', type=Path, required=True)
    review.add_argument('--prelock-sha256', required=True)
    review.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'prelock':
        result = {'prelock_sha256': freeze_prelock(args.spec, args.output)}
    else:
        result = sample(args.prelock, args.prelock_sha256, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
