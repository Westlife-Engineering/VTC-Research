"""One source of truth for inference, scoring, timing and holdout access."""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json

from .data import A2_DEVELOPMENT, A2_CONFIRMATION, REAL_CATEGORIES
from .geometry import ARMS, geometry

FIRST = ('sheet_metal', 'fabric', 'bottle_cap')
DEV = FIRST + tuple(sorted((A2_DEVELOPMENT | REAL_CATEGORIES) - set(FIRST)))
CONFIRM = tuple(sorted(A2_CONFIRMATION | REAL_CATEGORIES))
STAGES = {'P1': FIRST, 'P2a': FIRST, 'P2b': DEV, 'P3': CONFIRM}
PRIMARY = ('L', 'M', 'H', 'U')
LAYERS = (8, 16, 24, 32, 'merger')
MODES = ('vision', 'first', 'generate')


def digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def shape(width, height, arm):
    meta = geometry(width, height, arm)
    record = asdict(meta)
    record['grid_thw'] = [1, *meta.grid_shape(14)]
    record['patches'] = 4 * meta.rows
    for stride in (14, 28):
        coverage = meta.valid_fractions(stride)
        record[str(stride)] = dict(mixed=int(((coverage > 0) & (coverage < 1)).sum()),
                                   padding=int((coverage == 0).sum()), valid=int((coverage > 0).sum()),
                                   x_fraction=coverage[0].tolist(), y_fraction=coverage[:, 0].tolist())
    return record


def sample_order(row):
    return row['rank_sha256'], row['lighting'] != 'standard', row['image_member'] or row['image_path']


def timer_subset(queries):
    result = []
    for label in (0, 1):
        seen = set()
        for row in sorted(queries, key=sample_order):
            if row['label'] == label and row['group'] not in seen:
                seen.add(row['group'])
                result.append(row)
                if len(seen) == 8:
                    break
    return result


@dataclass(frozen=True)
class Treatment:
    arm: str
    reference: str = 'M'
    role: str = 'ref'

    def key(self, layer):
        return f'{self.arm}.{self.reference}.{self.role}.{layer}'


def treatments(stage, category, square, available):
    full = stage in ('P2b', 'P3')
    arms = list(PRIMARY)
    if category == 'sheet_metal' or (full and not square):
        arms.append('S')
    if full:
        arms.extend(('Half', 'N'))
    cases = [Treatment(a) for a in arms]
    cases.extend([Treatment('H', 'H'), Treatment('U', 'H')])
    if category == 'sheet_metal':
        cases.extend([Treatment('S', 'S'), Treatment('M', 'S')])
    if full:
        cases.extend(Treatment(a, a) for a in ('L', 'S', 'N') if a in arms)
    if stage == 'P2b':
        cases.extend(Treatment(a, 'M', r) for r in ('ref2', 'ref3') if r in available for a in ('M', 'H'))
    return list(dict.fromkeys(cases))


def plan(rows, stage, category):
    if category not in STAGES[stage]:
        raise ValueError('Category outside stage')
    pool = sorted((r for r in rows if r['category'] == category), key=sample_order)
    refs = {r['role']: r for r in pool if r['role'].startswith('ref')}
    cal = [r for r in pool if r['role'] == 'cal']
    split = 'confirm' if stage == 'P3' else 'dev'
    queries = [r for r in pool if r['role'] == split]
    if 'ref' not in refs or not queries:
        raise ValueError(f'Missing support or queries: {category}')
    if stage == 'P1':
        negative = next(r for r in queries if not r['label'])
        positive = next((r for r in queries if r['tiny']), None) or next(r for r in queries if r['label'])
        queries = [negative, positive]
    square = all(r['width'] == r['height'] for r in (*cal, *queries, *refs.values()))
    cases = treatments(stage, category, square, refs)
    full = stage in ('P2b', 'P3')
    language = list(PRIMARY) + (['S'] if category == 'sheet_metal' else [])
    return dict(stage=stage, dataset=queries[0]['dataset'], category=category,
                queries=[r['id'] for r in queries], cal=[r['id'] for r in cal],
                refs={role: row['id'] for role, row in refs.items()},
                missing_references=sorted({'ref2', 'ref3'} - refs.keys()),
                layers=list(LAYERS) if full else [16], cases=[asdict(c) for c in cases],
                language=language if full else [], square_alias=square,
                timed=[r['id'] for r in timer_subset(queries)])


def resolve(rows):
    by_stage = {s: {c: plan(rows, s, c) for c in cats} for s, cats in STAGES.items()}
    dimensions = Counter((r['width'], r['height']) for r in rows)
    shapes = {f'{w}x{h}': {a: shape(w, h, a) for a in ARMS} for w, h in sorted(dimensions)}
    return dict(stages=by_stage, shapes=shapes, seed=42, repetitions=4, warmup=5, resamples=2000,
                batch=1, dtype='bfloat16', backend='sdpa', tf32=False, patch=14, merge=28,
                score='FP32 cosine distance, top ceil(1%), block 1024', tolerance=0.02,
                tiny_fraction=0.0025, fpr_target=0.05, eos_limit=8, yes=9454, no=2753)


def verify_gate(stage, previous, lock, protocol_sha, source_sha):
    """A P3 run requires a finished development decision bound to this exact matrix."""
    order = list(STAGES)
    index = order.index(stage)
    if not index:
        return
    if not previous or previous.get('stage') != order[index - 1] or previous.get('status') != 'passed':
        raise ValueError(f'Previous stage is missing or incomplete for {stage}')
    if previous['protocol_sha'] != protocol_sha or previous['source_sha'] != source_sha:
        raise ValueError('Protocol or code changed across stages')
    if stage == 'P3':
        if not lock or digest(lock) != previous.get('lock_sha') or lock['selected'] not in ('L', 'M', 'H'):
            raise ValueError('Missing or altered development lock')
        if lock['protocol_sha'] != protocol_sha or lock['source_sha'] != source_sha:
            raise ValueError('Lock does not match campaign')
