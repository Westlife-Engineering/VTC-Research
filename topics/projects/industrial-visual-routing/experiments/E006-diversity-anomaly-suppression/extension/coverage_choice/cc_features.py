"""Extract paired, signed F155 and P16 selection geometry without running Qwen."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from common6 import DS, R, digest, encode, keyset, p, require, run_dir


HERE = Path(__file__).resolve().parent
XR = R / 'extension'
OUT = XR / 'coverage_choice/features'
ACTIONS = ('X_OO_8_FR', 'X_OO_8_FO')
SIDE, BUDGET = 24, 192
CELLS = SIDE ** 2
PREFIXES = (24, 48, 96, 144, BUDGET)
FEATURE_NAMES = (*('swap_' + str(k) for k in PREFIXES), 'order_hamming_192',
                 'delta_nn_mean', 'delta_density_r2', 'delta_grid_occupancy',
                 'delta_cover_mean', 'delta_cover_p95', 'exchange_distance')
COUNTS = {
    ('cal', 'VisA'): 6932, ('cal', 'MVTec'): 2908, ('cal', 'KSDD2'): 1668,
    ('test', 'VisA'): 2162, ('test', 'MVTec'): 1725, ('test', 'KSDD2'): 1004,
    ('normal', 'VisA'): 384, ('normal', 'MVTec'): 460, ('normal', 'KSDD2'): 32,
}
F155 = '343da2a82bc6c7ddf6cd50f96e3c099b7b17d16de26dc35983739e8270e46144'
P16 = 'cf34701e7f2fa2f7fc4d1bbc7e381944b94543e308ae9e42dec66234e7f601d2'
RELEASES = {
    'extra-cal-VisA': 'dd2aaee2c54fb5f9d8a3f1728577d73e3e5da37d465558ece124236e2a6a03a0',
    'extra-cal-MVTec': '4a7d219d775f376b9c714f57136a82dda955a80ccafaae5bd93d3e24ebf05411',
    'extra-cal-KSDD2': '405a1b0ae6fc14bdb26652a6aa703c3da1003efffc925a270e93c04bed95d310',
    'extra-test-VisA': 'd80f83f27c5ee7c6e79119baa12af23f1409e4e9b0ebe30b742db440e6651dc0',
    'extra-test-MVTec': '60ee291093d409e7b9345c7b414bfc80aa529ebb5563d089de78d9639c5a0b49',
    'extra-test-KSDD2': '56093055b5423a4a449f5f2289b252d1db5118a1ac293369f53602ed91412844',
    'expanded-normal-full': 'ec2af69365be8a82b428a87eeb897c7705dc3b92f3be62199ee9843200d3a574',
    'expanded-normal-pilot': 'c307a7b372a4064decdd8cf910a68ae30499e582dd94b0fe9c3fa44ecdadb9aa',
}
META_FIELDS = ('source', 'split', 'id', 'category', 'group_id', 'sha256', 'pixel_sha', 'revision')
ROW_FIELDS = META_FIELDS[:5]
Y, X = np.divmod(np.arange(CELLS, dtype=np.int16), SIDE)
COARSE = (Y // 3) * 8 + X // 3
DIST = np.sqrt(((Y[:, None] - Y) ** 2 + (X[:, None] - X) ** 2).astype(np.float64))
DIAGONAL = np.sqrt(2.) * (SIDE - 1)


class Row(NamedTuple):
    sample: dict
    receipt: dict
    folder: Path
    phase: str
    stamp: str
    bank: dict
    ancestor: dict


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_signed(path, expected, evidence):
    data = path.read_bytes()
    require(sha(data) == expected, f'signed bytes changed: {path}')
    evidence[str(path.relative_to(R))] = expected
    return json.loads(data)


def read_index(tag, expected, evidence):
    folder = run_dir(tag)
    require(folder.parent == R / 'runs', f'wrong run registry: {tag}')
    receipt = read_signed(folder / 'accepted.json', expected, evidence)
    require(receipt['run'] == folder.name, f'wrong acceptance run: {tag}')
    index = read_signed(folder / 'index.json', receipt['index_sha256'], evidence)
    return folder, receipt, index


def source_rows(evidence):
    """Build row requests in signed cohort order from identity-only manifest fields."""
    from contract6 import bank_source

    factor = read_signed(XR / 'manifest.json', F155, evidence)
    normal = read_signed(XR / 'expanded_normal/protocol.json', P16, evidence)
    f, n = factor['spec'], normal['spec']
    require(digest(f) == factor['stamp'] == n['inputs']['factorial']
            and digest(n) == normal['stamp'] and f['parent_stamp'] == n['inputs']['original'],
            'incompatible F155 and P16 locks')
    specs = {row[-1]: row[:-1] for row in f['factorial']}
    require(specs[ACTIONS[0]] == ['base', 'base', 8, 'fixed', 'rank']
            and specs[ACTIONS[1]] == ['base', 'base', 8, 'fixed', 'base'],
            'coverage factorial arms changed')
    lock_bytes = p.LOCK.read_bytes()
    require(sha(lock_bytes) == p.LOCK_SHA, 'asset lock changed')
    assets = json.loads(lock_bytes)['data']
    manifest = {}
    for ds in DS:
        source = read_signed(R / 'inputs' / (ds + '.json'), assets[ds]['sha256'], evidence)
        manifest[ds] = {s['id']: {k: s[k] for k in META_FIELDS} for s in source}
        require(len(manifest[ds]) == len(source) and all(s['source'] == ds for s in source),
                f'wrong manifest identity {ds}')

    banks, references = {}, {}
    locked_banks = n['inputs']['banks']
    for product, locked in locked_banks.items():
        ds, category = product.split('/')
        folder, metadata = bank_source(ds, category, n['inputs']['original'])
        require(metadata == locked['metadata'], f'unsigned bank for {product}')
        bank = read_signed(folder / 'bank.json', metadata, evidence)
        refs = [manifest[ds][row['id']] for row in bank['order']]
        require(bank['dataset'] == ds and bank['product'] == category
                and bank['sha256'] == locked['bank'] and bank['keyset'] == locked['keys'] == keyset(refs)
                and all(s['category'] == category and s['split'] == 'dev'
                        and s['sha256'] == b['image'] and s['group_id'] == b['group_id']
                        for s, b in zip(refs, bank['order'], strict=True)), f'bank order changed {product}')
        banks[ds, category], references[ds, category] = bank, refs

    partitions, orders = {}, {}
    for phase in ('cal', 'test'):
        for ds in DS:
            key = phase, ds
            tag = phase + '-' + ds
            name = 'extra-' + tag
            folder, receipt, index = read_index(name, RELEASES[name], evidence)
            base, parent, parent_idx = read_index(tag, f['prior'][tag], evidence)
            query = sorted((s for s in manifest[ds].values() if s['split'] == phase),
                           key=lambda s: (s['category'], *p.rank(s)))
            order = keyset(query)
            require(receipt['experiment'] == factor['stamp'] and parent['stamp'] == f['parent_stamp']
                    and receipt['phase'] == parent['phase'] == phase and receipt['dataset'] == ds
                    and parent['datasets'] == [ds] and receipt['parent'] == base.name
                    and receipt['images'] == parent['images'] == len(query) == COUNTS[key]
                    and receipt['order'] == parent['order'] == f['inputs'][tag] == order
                    and receipt['arms'] == f['all'] and set(ACTIONS) <= set(f['grid'])
                    and set(index) == set(parent_idx) == {s['id'] for s in query},
                    f'F155 signed cohort changed {tag}')
            partitions[key] = [
                Row(s, index[s['id']], folder, phase, factor['stamp'],
                    banks[ds, s['category']],
                    dict(parent_row=parent_idx[s['id']]['sha'], parent_run=base.name))
                for s in query
            ]
            orders[key] = order

    full, full_receipt, full_index = read_index('expanded-normal-full', RELEASES['expanded-normal-full'], evidence)
    pilot, pilot_receipt, pilot_index = read_index('expanded-normal-pilot', RELEASES['expanded-normal-pilot'], evidence)
    parent_marks = n['inputs']['accepted']
    _, _, one = read_index('adaptive-normal-responses', parent_marks['adaptive-normal-responses'], evidence)
    _, _, five = read_index('challenge-normal-all', parent_marks['challenge-normal-all'], evidence)
    require(n['pilot'] == ['MVTec', 'toothbrush', 0, 2]
            and set(ACTIONS) <= set(n['fresh']), 'wrong P16 pilot or actions')
    ordered = []
    keys = []
    for ds in DS:
        items = []
        for product in sorted(k for k in references if k[0] == ds):
            bank, refs = banks[product], references[product]
            for held, s in enumerate(refs):
                name = f'{ds}/{s["category"]}/{held}'
                keys.append(name)
                item = full_index[name]
                is_pilot = product == ('MVTec', 'toothbrush') and held < 2
                require(not is_pilot or pilot_index[name] == item, f'P16 pilot link changed {name}')
                require(item['held'] == held and item['image'] == s['sha256']
                        and item['p1'] == one[name] and item['p5'] == five[name],
                        f'wrong P16 held image or ancestry {name}')
                remaining = refs[:held] + refs[held + 1:]
                checks = dict(
                    held=held, membership=keyset(remaining), template=remaining[0]['id'],
                    excluded=dict(id=s['id'], group_id=s['group_id'],
                                  merger_rows=[held * CELLS, (held + 1) * CELLS],
                                  block_rows=[held * 4 * CELLS, (held + 1) * 4 * CELLS]),
                    missing=item['missing'], sources=dict(p1=one[name]['sha'], p5=five[name]['sha']),
                )
                items.append(Row(s, item['fresh'], pilot if is_pilot else full,
                                 'pilot' if is_pilot else 'full', normal['stamp'], bank, checks))
        key = 'normal', ds
        require(len(items) == COUNTS[key], f'P16 dataset count changed {ds}')
        partitions[key] = items
        orders[key] = keyset([r.sample for r in items])
        ordered.extend(items)
    require(len(ordered) == 876 and len(set(keys)) == len(keys) == len(full_index)
            and set(keys) == set(full_index) == set(one) == set(five)
            and set(pilot_index) == {'MVTec/toothbrush/0', 'MVTec/toothbrush/1'},
            'P16 full and pilot scope changed')
    for phase, receipt, rows, size in (
        ('full', full_receipt, ordered, 876),
        ('pilot', pilot_receipt, [r for r in ordered if r.phase == 'pilot'], 2),
    ):
        order = keyset([r.sample for r in rows])
        require(receipt['phase'] == phase and receipt['experiment'] == normal['stamp']
                and receipt['images'] == len(rows) == size
                and receipt['order'] == order and receipt['arms'] == n['endpoints'],
                f'wrong P16 {phase} acceptance')
        require(phase != 'full' or order == n['rows'], 'P16 locked full order changed')
    return partitions, orders


@lru_cache(maxsize=8)
def positions(prefix, suffix):
    """Original three-axis Qwen positions for one 24 × 24 merger image."""
    text_start = np.tile(np.arange(prefix, dtype='<i8'), (3, 1))
    image = np.stack((np.zeros_like(Y), Y, X)).astype('<i8') + prefix
    text_end = np.tile(np.arange(prefix + SIDE, prefix + SIDE + suffix, dtype='<i8'), (3, 1))
    return np.concatenate((text_start, image, text_end), axis=1)


def entry_indices(reply, full_pos, prefix):
    selected, order = reply['selected'], reply['selection_order']
    length = 37 + BUDGET
    require(len(selected) == len(order) == BUDGET
            and all(type(v) is int and 0 <= v < CELLS for v in selected + order)
            and selected == sorted(set(selected)) == sorted(order)
            and reply['layer_lengths'] == [length] * 28
            and reply['kv_shape'] == [1, 4, length, 128]
            and reply['kv_bytes'] == 28 * 2 * 4 * length * 128 * 2,
            'invalid 192-row visual entry')
    idx = np.asarray(selected, dtype=np.int16)
    keep = np.r_[np.arange(prefix), idx + prefix, np.arange(prefix + CELLS, full_pos.shape[1])]
    require(reply['position_hash'] == sha(full_pos[:, keep].tobytes()), 'compressed position hash changed')
    return idx, np.asarray(order, dtype=np.int16)


def spatial_values(fr_idx, fo_idx, fr_order, fo_order):
    """Apply fixed geometry measures to the two sets and their causal pick order."""
    fr_rank = np.full(CELLS, BUDGET, dtype=np.int16)
    fo_rank = fr_rank.copy()
    fr_rank[fr_order] = fo_rank[fo_order] = np.arange(BUDGET, dtype=np.int16)
    joint_prefix = np.bincount(np.maximum(fr_rank, fo_rank), minlength=BUDGET + 1).cumsum()
    swaps = [k - joint_prefix[k - 1] for k in PREFIXES]

    geometry = []
    for idx in (fr_idx, fo_idx):
        cover = DIST[idx].min(axis=0)
        pair = DIST[np.ix_(idx, idx)].copy()
        np.fill_diagonal(pair, np.inf)
        geometry.append(np.array([
            pair.min(axis=1).mean() / DIAGONAL,
            (pair <= 2.).sum(axis=1).mean(),
            np.count_nonzero(np.bincount(COARSE[idx], minlength=64)) / 64.,
            cover.mean() / DIAGONAL,
            np.quantile(cover, .95) / DIAGONAL,
        ]))
    exchange = 0.
    if swaps[-1]:
        fr_only = fr_idx[fo_rank[fr_idx] == BUDGET]
        fo_only = fo_idx[fr_rank[fo_idx] == BUDGET]
        pair = DIST[np.ix_(fr_only, fo_only)]
        exchange = (pair.min(axis=0).mean() + pair.min(axis=1).mean()) / (2. * DIAGONAL)
    return np.asarray([*swaps, np.count_nonzero(fr_order != fo_order),
                       *(geometry[1] - geometry[0]), exchange], dtype=np.float64)


def extract(request):
    s, ref, folder, phase, stamp, bank, ancestor = request
    path = Path(ref['path'])
    require(path.resolve().is_relative_to(folder / 'jobs'), f'receipt outside its accepted run: {path}')
    packed = path.read_bytes()
    require(len(packed) == ref['nbytes'] and sha(packed) == ref['sha'],
            f'raw image receipt hash changed: {path}')
    raw = json.loads(gzip.decompress(packed))
    require(raw['id'] == ref['id'] and raw['fingerprint'] == ref['fingerprint']
            and all(raw[k] == s[k] for k in ROW_FIELDS) and raw['image'] == s['sha256']
            and raw['run'] == folder.name and raw['phase'] == phase and raw['experiment'] == stamp
            and raw['bank'] == bank['bank_hash'] and raw['library'] == bank['sha256']
            and all(raw[k] == v for k, v in ancestor.items()), f'wrong raw identity: {path}')
    mapping = raw['mapping']
    if 'held' in ancestor:
        bank_row = bank['order'][ancestor['held']]
        require(all(mapping[k] == bank_row[k] for k in ('input_hash', 'visual_hash', 'position_hash')),
                f'P16 held visual mapping changed: {path}')
    visual = np.flatnonzero(np.asarray(mapping['input_ids']) == 151655)
    require(mapping['grid'] == [[1, 48, 48]] and len(mapping['input_ids']) == CELLS + 37
            and visual.size == CELLS and visual[-1] - visual[0] == CELLS - 1,
            f'wrong Qwen visual geometry: {path}')
    prefix = int(visual[0])
    full_pos = positions(prefix, 37 - prefix)
    require(sha(full_pos.tobytes()) == mapping['position_hash'], f'wrong full position hash: {path}')
    (fr_idx, fr_order), (fo_idx, fo_order) = (
        entry_indices(raw['outputs'][action], full_pos, prefix) for action in ACTIONS
    )
    values = spatial_values(fr_idx, fo_idx, fr_order, fo_order)
    return fr_idx, fo_idx, fr_order, fo_order, values


def packed_arrays(keys, requests, results):
    samples = [r.sample for r in requests]
    fr_idx, fo_idx, fr_order, fo_order, values = (np.stack(column) for column in zip(*results, strict=True))
    return dict(
        feature_names=np.asarray(FEATURE_NAMES), phase=np.asarray([p for p, _ in keys]),
        dataset=np.asarray([d for _, d in keys]), ids=np.asarray([s['id'] for s in samples]),
        groups=np.asarray([s['group_id'] for s in samples]), category=np.asarray([s['category'] for s in samples]),
        image_sha256=np.asarray([s['sha256'] for s in samples]),
        held=np.asarray([r.ancestor.get('held', -1) for r in requests], dtype=np.int16),
        fr_idx=fr_idx, fo_idx=fo_idx, fr_order=fr_order, fo_order=fo_order, values=values,
    )


def subset(arrays, phase, dataset, expected=None):
    """Select a partition in signed row order and optionally verify downstream IDs and groups."""
    require((phase, dataset) in COUNTS, 'unknown P52 phase or dataset')
    mask = (arrays['phase'] == phase) & (arrays['dataset'] == dataset)
    part = {k: a if k == 'feature_names' else a[mask] for k, a in arrays.items()}
    require(len(part['ids']) == COUNTS[phase, dataset], f'incomplete {phase}/{dataset} feature rows')
    if expected is not None:
        require(list(zip(part['ids'], part['groups'])) == [(s['id'], s['group_id']) for s in expected],
                f'P52 {phase}/{dataset} downstream image or group order changed')
    return part


def load_features(out=OUT):
    """Authenticate and load the published NPZ into ordinary NumPy arrays."""
    summary = json.loads((out / 'summary.json').read_bytes())
    payload = (out / 'features.npz').read_bytes()
    require(sha(payload) == summary['npz_sha256']
            and summary['script_sha256'] == sha(Path(__file__).read_bytes()),
            'published P52 feature payload or source changed')
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        arrays = dict(archive)
    require(tuple(arrays['feature_names']) == FEATURE_NAMES, 'P52 feature column order changed')
    return arrays


def build(workers, check_only):
    evidence = {}
    partitions, orders = source_rows(evidence)
    keys, requests, results = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, rows in partitions.items():
            if check_only:
                sample = [rows[0], rows[-1]]
                if key == ('normal', 'MVTec'):
                    sample.append(next(r for r in rows if r.phase == 'pilot'))
                require(all(np.isfinite(result[-1]).all() for result in pool.map(extract, sample)),
                        f'nonfinite features for {key}')
                print('sampled', *key, len(rows), 'rows', len(sample), flush=True)
                continue
            features = list(pool.map(extract, rows, chunksize=32))
            keys.extend([key] * len(rows))
            requests.extend(rows)
            results.extend(features)
            print('extracted', *key, len(rows), flush=True)
    if check_only:
        return
    arrays = packed_arrays(keys, requests, results)
    require(np.isfinite(arrays['values']).all(), 'nonfinite P52 feature')
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    payload = stream.getvalue()
    summary = dict(
        schema=1, script_sha256=sha(Path(__file__).read_bytes()), npz_sha256=sha(payload),
        actions=list(ACTIONS), budget=BUDGET, grid=[SIDE, SIDE], prefix_budgets=list(PREFIXES),
        asset_lock=dict(path=str(p.LOCK), sha256=p.LOCK_SHA),
        feature_names=list(FEATURE_NAMES), reference_receipts=evidence, rows=len(requests), partitions=[],
    )
    for key, rows in partitions.items():
        part = subset(arrays, *key, expected=[r.sample for r in rows])
        names = part['category']
        summary['partitions'].append(dict(
            phase=key[0], dataset=key[1], images=len(rows), groups=len(set(part['groups'])),
            order_sha256=orders[key], product_counts=dict(Counter(names)),
            feature_min=part['values'].min(axis=0).tolist(),
            feature_median=np.median(part['values'], axis=0).tolist(),
            feature_max=part['values'].max(axis=0).tolist(),
        ))
    return payload, encode(summary) + b'\n'


def publish_features(payload, verify=False):
    expected = dict(zip(('features.npz', 'summary.json'), payload, strict=True))
    if not verify and not OUT.exists():
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=R / 'tmp', prefix='coverage-choice-features-') as tmp:
            ready = Path(tmp) / 'features'
            ready.mkdir()
            for name, data in expected.items():
                path = ready / name
                path.write_bytes(data)
                path.chmod(0o400)
            try:
                os.rename(ready, OUT)
            except OSError:
                if not OUT.is_dir():
                    raise
    require(all((OUT / name).read_bytes() == data for name, data in expected.items()),
            'P52 published result differs from rebuilt bytes')
    print('verified features', OUT, sha(expected['features.npz']), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='rebuild and compare the published files')
    mode.add_argument('--smoke', action='store_true', help='authenticate all receipts and sample a few rows')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error('--workers must be in [1, 16]')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source E006 runtime.sh for CPU extraction')
    if args.verify:
        require((OUT / 'summary.json').is_file(), 'published features required for --verify')
    payload = build(args.workers, args.smoke)
    if not args.smoke:
        publish_features(payload, args.verify)
