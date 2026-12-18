"""Reconstruct the signed P8 D1 comparison with P16 GPU matrices, on CPU."""

import argparse
import csv
from itertools import product
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
import torch

import en_audit
import en_d1
import en_plan as plan
from analysis6 import checked_csv, tabulate
from common6 import R, digest, hashfile, keyset, load, require, run_dir
from contract6 import bank_source, read_row, unpack
from features6 import normalize, tensor_hash
from scales.d1_check import rebuild as p8

ARM, K, CELLS, BUDGET = p8.ARM, p8.K, p8.CELLS, p8.BUDGET
TOP = 20
OUT = plan.DIR / 'results' / 'd1'
MAX_BYTES = 5_000_000


def differences(order, ref, name):
    return {f'{name}_{k}': v for k, v in p8.difference(order, ref).items()}


def pair_cases(anchors):
    """Match the frozen P8 design. Controls are used once, with ties going to lower index."""
    pairs = {}
    used = set()
    for key in sorted(anchors):
        if anchors[key]['same_set'] == '0':
            candidates = [k for k, a in anchors.items()
                          if k[:2] == key[:2] and a['same_set'] == '1' and k not in used]
            require(bool(candidates), f'missing P8 control for {key}')
            control = min(candidates, key=lambda k: (abs(k[2] - key[2]), k[2]))
            pairs[key] = control
            used.add(control)
    return pairs


def all_p8_rows(anchors, case_scan, p1_index):
    path = R / 'runs' / p8.DENSE_ID / 'scan.csv'
    scan = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if (row['family'], row['neighbors']) != ('D1', str(K)):
                continue
            key = p8.identity(row)
            require(key not in scan and key in anchors, f'unexpected P8 D1 scan row {key}')
            a, prior = anchors[key], p1_index[key_text(key)]
            require(row['id'] == a['id'] == prior['id']
                    and row['row_sha256'] == a['row_sha256'] == prior['sha']
                    and row['n_bank'] == a['n_bank'] and row['sample'] == a['sample']
                    and len(row['order_sha256']) == 64, f'P8 and P1 archive binding {key}')
            scan[key] = row
    require(scan.keys() == anchors.keys() and all(scan[k] == v for k, v in case_scan.items()),
            'incomplete P8 D1 scan')
    return scan


def key_text(key):
    return f'{key[0]}/{key[1]}/{key[2]}'


def clipped_list(seq):
    return ' '.join(str(int(x)) for x in seq)


def p16_join(phase):
    accepted, index, _ = en_audit.read_join(phase)
    folder = R / 'runs' / accepted['run']
    path = folder / 'jobs.json'
    require(hashfile(path) == accepted['jobs_sha256'], f'changed P16 {phase} jobs')
    return accepted, index, load(path)


def archived_order(row):
    entry = row['outputs'][ARM]
    order = np.asarray(entry['selection_order'], dtype=np.int64)
    require(order.shape == (BUDGET,) and len(np.unique(order)) == BUDGET
            and 0 <= order.min() <= order.max() < CELLS and sorted(order) == entry['selected'],
            'invalid P1 D1 selection')
    return order


def signed_rows(key, refs, p1, p1_index, joins, phase):
    ds, cat, held = key
    sample = refs[held]
    name = key_text(key)
    item = joins[phase][1][name]
    origin = 'pilot' if (ds, cat) == plan.SHORT and held < plan.PILOT[3] else 'full'
    accepted, idx, jobs = joins[origin]
    source = item['fresh']
    p1_rec = p1_index[name]
    require(item == idx[name] and item['p1'] == p1_rec and item['held'] == held
            and item['image'] == sample['sha256'], f'P16 receipt ancestry {name}')
    first = held - held % plan.CHUNK
    job_key = plan.job_key(origin, ds, cat, first)
    job = jobs[job_key]
    raw_path = Path(source['path'])
    require(raw_path.parent.parent == R / 'runs' / accepted['run'] / 'jobs' / job_key[:-5]
            and raw_path.name == f'{held - first:04d}.json.gz'
            and load(raw_path.with_name(raw_path.name + '.ok')) == source
            and source['fingerprint'] == digest(job), f'P16 raw shard binding {name}')
    prior, fresh = read_row(p1_rec), read_row(source)
    remaining = refs[:held] + refs[held + 1:]
    library = p1['products'][f'{ds}/{cat}']['library']
    require(prior['run'] == p1['run'] and prior['experiment'] == p1['stamp']
            and fresh['run'] == accepted['run'] and fresh['experiment'] == accepted['experiment']
            and fresh['phase'] == origin and prior['excluded'] == fresh['held'] == held
            and fresh['excluded'] == dict(id=sample['id'], group_id=sample['group_id'],
                                         merger_rows=[held * CELLS, (held + 1) * CELLS],
                                         block_rows=[held * 2304, (held + 1) * 2304])
            and prior['template'] == fresh['template'] == remaining[0]['id']
            and prior['membership'] == fresh['membership'] == keyset(remaining)
            and prior['image'] == fresh['image'] == sample['sha256']
            and prior['library'] == fresh['library'] == job['reference']['bank'] == library
            and prior['mapping'] == fresh['mapping']
            and fresh['sources'] == dict(p1=p1_rec['sha'], p5=item['p5']['sha'])
            and all(prior[k] == fresh[k] == sample[k] for k in en_audit.SAME_INPUT)
            and ARM not in fresh['outputs'], f'P1 and P16 input or answer provenance {name}')
    a0 = unpack(prior['maps']['a0'])
    evidence = fresh['evidence']
    require(prior['maps']['a0'] == evidence['maps']['a0'] and a0.dtype == np.float32,
            f'shared FP32 A0 changed {name}')
    gpu = en_d1.arrays(evidence, len(remaining))
    gram, base, _ = p8.routes._image_scores(gpu['gram'], a0)
    rerun, _, steps = p8.selection(gram, base, a0, gpu['residual_10'])
    archived = archived_order(prior)
    require(np.array_equal(rerun, archived)
            and steps == fresh['diagnostics'][ARM]['rank_scale_fallback_steps'],
            f'P16 matrices fail to reconstruct the signed P1 path {name}')
    return prior, fresh, archived, rerun, a0, gpu


def cohort_row(key, case, a, s, p1_rec, fresh_rec, prior, fresh, archived, rerun):
    order_sha = p8._order_hash(rerun)
    same_order = int(order_sha == s['order_sha256'])
    require(same_order == int(a['same_order']) and
            int(a['same_set']) == (int(a['different_cells']) == 0), f'P8 anchor mismatch {key}')
    return dict(key=key_text(key), dataset=key[0], category=key[1], library_index=key[2],
                id=prior['id'], image_sha256=prior['image'], bank_sha256=prior['library'],
                p1_row=str(Path(p1_rec['path']).relative_to(R)), p1_row_sha256=p1_rec['sha'],
                p16_row=str(Path(fresh_rec['path']).relative_to(R)), p16_row_sha256=fresh_rec['sha'],
                p16_origin=fresh['phase'], p8_order_sha256=s['order_sha256'],
                p1_order_sha256=p8._order_hash(archived), p16_order_sha256=order_sha,
                p1_selected_sha256=p8._order_hash(np.sort(archived)),
                p16_selected_sha256=p8._order_hash(np.sort(rerun)),
                p16_vs_p8_same_order=same_order, p16_vs_p8_same_set=int(a['same_set']),
                p16_vs_p8_different_cells=int(a['different_cells']),
                p16_vs_p8_first_different_step=int(a['first_different_step'] or 0) or None,
                p8_case=case, **differences(rerun, archived, 'p16_vs_p1'))


def load_merger(ds, cat, refs, design, library):
    folder, sha = bank_source(ds, cat, design['archive'])
    meta = load(folder / 'bank.json')
    path = folder / 'bank.safetensors'
    require(hashfile(folder / 'bank.json') == sha and hashfile(path) == meta['sha256'] == library
            and meta['protocol'] == design['archive']
            and meta['keyset'] == keyset(refs) == design['cohorts'][f'{ds}/{cat}']
            and all((m['id'], m['group_id'], m['image']) == (s['id'], s['group_id'], s['sha256'])
                    for m, s in zip(meta['order'], refs, strict=True)), 'wrong frozen BF16 bank')
    with safe_open(str(path), framework='pt', device='cpu') as features:
        raw = features.get_tensor('merger')
        require(raw.dtype == torch.bfloat16 and tensor_hash(raw) == meta['tensors']['merger']['sha'],
                'changed frozen BF16 merger')
        unit = normalize(raw).view(len(refs), CELLS, -1)
    return unit, meta


def matrix_metrics(cpu, gpu):
    delta = np.abs(cpu.astype(np.float64) - gpu)
    where = np.unravel_index(delta.argmax(), delta.shape)
    return dict(max_abs=float(delta[where]), rms=float(np.sqrt(np.square(delta).mean())),
                differing_values=int(np.count_nonzero(delta)), row=int(where[0]), col=int(where[1]),
                cpu_value=float(cpu[where]), gpu_value=float(gpu[where]))


def neighbor_changes(cpu, gpu, count):
    left, right = cpu[:, :count], gpu[:, :count]
    order = left != right
    missing = ~np.any(left[:, :, None] == right[:, None, :], axis=2)
    return order, missing


def bank_row(index, refs, held):
    i, cell = divmod(int(index), CELLS)
    i += i >= held
    return dict(row=int(index), library_index=i, cell=cell, id=refs[i]['id'])


def neighbor_evidence(key, refs, held, cpu_ids, cpu_dist, gpu, cpu_at_gpu, picks):
    rows, metrics, sites = [], {}, {}
    for count in (K, TOP):
        order, missing = neighbor_changes(cpu_ids, gpu['indices'], count)
        metrics.update({f'top{count}_query_order_differences': int(order.any(axis=1).sum()),
                        f'top{count}_query_set_differences': int(missing.any(axis=1).sum()),
                        f'top{count}_replaced_rows': int(missing.sum())})
        gpu_only = neighbor_changes(gpu['indices'], cpu_ids, count)[1]
        for label, mask in (('first_order', order), ('first_cpu_only', missing), ('first_gpu_only', gpu_only)):
            cells = np.argwhere(mask)
            if len(cells):
                sites[f'top{count}_{label}'] = tuple(map(int, cells[0]))
    for side, cell in picks.items():
        sites[f'first_pick_{side}_at_k'] = int(cell), K - 1
    for label, (cell, rank) in sites.items():
        # Include the exact differing rank and the k=10 boundary alongside it.
        for j in sorted({rank, K - 1, K}):
            ci, gi = cpu_ids[cell, j], gpu['indices'][cell, j]
            gpu_rank = np.flatnonzero(gpu['indices'][cell] == ci)
            cpu_rank = np.flatnonzero(cpu_ids[cell] == gi)
            row = dict(key=key, site=label, query_cell=cell, reported_rank=rank + 1, rank=j + 1,
                       cpu_distance=float(cpu_dist[cell, j]), gpu_distance=float(gpu['nearest'][cell, j]),
                       cpu_distance_of_gpu_row=float(cpu_at_gpu[cell, j]),
                       cpu_rank_of_gpu_row=int(cpu_rank[0]) + 1 if len(cpu_rank) else None,
                       gpu_distance_of_cpu_row=float(gpu['nearest'][cell, gpu_rank[0]]) if len(gpu_rank) else None,
                       gpu_rank_of_cpu_row=int(gpu_rank[0]) + 1 if len(gpu_rank) else None)
            for side, index in (('cpu', ci), ('gpu', gi)):
                row.update({f'{side}_{k}': v for k, v in bank_row(index, refs, held).items()})
            rows.append(row)
    metrics['top20_same_id_distance_max_abs'] = float(np.max(np.abs(
        gpu['nearest'].astype(np.float64) - cpu_at_gpu)))
    return metrics, rows


def swapped_paths(key, grams, residuals, anomalies, cpu, gpu):
    rows = []
    first = p8.difference(cpu, gpu)['first_different_step']
    picks = dict(p8=cpu[first - 1], p16=gpu[first - 1]) if first else {}
    prefix = cpu[:first - 1] if first else None
    for (g, (gram, base)), (r, residual), (a, a0) in product(grams.items(), residuals.items(), anomalies.items()):
        order, pivots, steps = p8.selection(gram, base, a0, residual)
        row = dict(key=key, gram=g, residual=r, a0=a, order_sha256=p8._order_hash(order),
                   order=clipped_list(order), rank_scale_fallback_steps=steps,
                   **differences(order, cpu, 'vs_p8'), **differences(order, gpu, 'vs_p16'))
        if first:
            t = p8.trace(base, residual, a0, prefix, picks['p8'], picks['p16'],
                         bound=(g, r, a) == ('p8_cpu', 'p8_cpu', 'shared_gpu'))
            if np.array_equal(order[:first - 1], prefix):
                require(t['best'] == order[first - 1] and t['top2_gap'] >= 0,
                        f'C++ pick disagrees with common-prefix calculation {key}')
                winner_priority = p8.priority(base, residual, a0, prefix)[4].max()
                require(winner_priority == pivots[first - 1], f'C++ pivot differs {key}')
            row.update(common_prefix_length=first - 1, common_prefix_next_cell=t['best'],
                       p8_minus_p16_priority=t['gap'], top2_priority_gap=t['top2_gap'],
                       priority_top_ties=t['top_ties'], first_rank_fallback=t['rank_scale_fallback'],
                       distance_perturbation_lower_bound=t['distance_perturbation_lower_bound'])
            for field in ('residual_rank', 'residual_distance', 'base_distance', 'mapped_diversity',
                          'anomaly', 'priority'):
                row[f'p8_pick_{field}'], row[f'p16_pick_{field}'] = t[field]
        rows.append(row)
    return rows, picks


def replay(row, refs, unit, prior, fresh, a0, gpu, archived, rerun, anchor, scan):
    name, held = row['key'], row['library_index']
    x, bank = unit[held], p8.remove_image(unit, held)
    require(len(bank) == int(anchor['n_bank']) == int(scan['n_bank']), f'bank width {name}')
    gram, base, _ = p8.routes._image_scores(x @ x.T, a0)
    distances = (x @ bank.T).clamp_(-1, 1).neg_().add_(1)
    values, indices = torch.sort(distances, dim=1, stable=True)
    cpu_ids = indices[:, :TOP].clone().numpy()
    cpu_dist = values[:, :TOP].clone().numpy()
    cpu_at_gpu = np.take_along_axis(distances.numpy(), gpu['indices'], axis=1)
    del distances, values
    def residual_for_prefix():
        center = p8.density.prefix_means.accelerated(bank.numpy(), indices.numpy(), (K,), p8.ordered_centers)[K]
        return p8.residual_path(x, torch.from_numpy(center))

    res, cells = residual_for_prefix()
    indices[:, :K] = torch.from_numpy(gpu['indices'][:, :K].copy())
    fixed, fixed_cells = residual_for_prefix()
    del indices
    st = p8.routes._trajectory(gram, base, a0, k=BUDGET)[0]
    cpu, _, steps = p8.selection(gram, base, a0, res)
    cpu_a0 = np.ascontiguousarray(cpu_dist[:, 0])
    a0_error = float(np.abs(cpu_a0 - a0).max())
    require(p8._order_hash(cpu) == scan['order_sha256'] and a0_error == float(anchor['max_cpu_a0_error'])
            and cells == int(scan['small_residual_fallback_cells'])
            and steps == int(scan['rank_scale_fallback_steps'])
            and all(('' if v is None else str(v)) == anchor[k]
                    for k, v in p8.difference(cpu, archived).items())
            and np.array_equal(st, prior['outputs']['ST']['selection_order']),
            f'CPU replay does not reproduce P8 evidence {name}')
    gpu_gram, gpu_base, _ = p8.routes._image_scores(gpu['gram'], a0)
    swaps, picks = swapped_paths(name, dict(p8_cpu=(gram, base), p16_gpu=(gpu_gram, gpu_base)),
                                  dict(p8_cpu=res, p16_gpu=gpu['residual_10'], cpu_fixed_p16_neighbors=fixed),
                                  dict(shared_gpu=a0, cpu_nearest=cpu_a0), cpu, rerun)
    counts, neighbors = neighbor_evidence(name, refs, held, cpu_ids, cpu_dist, gpu, cpu_at_gpu, picks)
    details = dict(key=name, p8_case=row['p8_case'], p8_order=clipped_list(cpu),
                   p1_order=clipped_list(archived), p16_order=clipped_list(rerun),
                   p8_selected_sha256=p8._order_hash(np.sort(cpu)),
                   p8_only_cells=clipped_list(np.setdiff1d(cpu, rerun, assume_unique=True)),
                   p16_only_cells=clipped_list(np.setdiff1d(rerun, cpu, assume_unique=True)),
                   first_p8_pick=picks.get('p8'), first_p16_pick=picks.get('p16'),
                   p8_a0_max_abs=a0_error, p8_small_residual_fallback_cells=cells,
                   p16_small_residual_fallback_cells=fresh['diagnostics'][ARM]['small_residual_fallback_cells'],
                   fixed_p16_neighbors_small_residual_fallback_cells=fixed_cells, **counts)
    for label, left, right in (
        ('gram', gram, gpu_gram), ('base_distance', base, gpu_base),
        ('residual_distance', res, gpu['residual_10']),
        ('residual_gram_from_distance', np.float32(1) - res, np.float32(1) - gpu['residual_10']),
        ('fixed_neighbors_residual_vs_p16', fixed, gpu['residual_10']),
        ('fixed_neighbors_residual_vs_p8', fixed, res),
    ):
        details.update({f'{label}_{k}': v for k, v in matrix_metrics(left, right).items()})
    for label, array in (('gram', gram), ('residual_10', res), ('indices', cpu_ids), ('nearest', cpu_dist)):
        details[f'p8_cpu_{label}_sha256'] = tensor_hash(torch.from_numpy(array))
        details[f'p16_gpu_{label}_sha256'] = fresh['evidence']['d1'][label]['sha256']
    return details, swaps, neighbors


def summary(cohort):
    groups = {('all', 'all'): cohort}
    for row in cohort:
        ds, cat = row['dataset'], row['category']
        for group in ((ds, 'all'), (ds, cat)):
            groups.setdefault(group, []).append(row)
    return [dict(dataset=ds, category=cat, images=len(rows),
                 **{f'{test}_{metric}': sum(row[f'{test}_{metric}'] for row in rows)
                    for test in ('p16_vs_p1', 'p16_vs_p8')
                    for metric in ('same_order', 'same_set', 'different_cells')})
            for (ds, cat), rows in groups.items()]


def source_records(joins):
    folders = dict(p8=R / 'runs' / p8.DENSE_ID, p1=R / 'runs' / p8.GPU_ID,
                   **{f'p16_{phase}': R / 'runs' / join[0]['run'] for phase, join in joins.items()})
    artifacts = dict(p8=('accepted.json', 'anchors.csv', 'scan.csv'),
                     p1=('accepted.json', 'index.json'))
    for phase in joins:
        artifacts[f'p16_{phase}'] = ('accepted.json', 'index.json', 'scores.npy', 'jobs.json')
    return [dict(source=source, run=folder.name, path=str((folder / name).relative_to(R)),
                 sha256=hashfile(folder / name))
            for source, folder in folders.items() for name in artifacts[source]]


@torch.inference_mode()
def analyze(phase):
    design, p1, p1_index, anchors, case_scan, cases = p8.input_rows()
    require(run_dir(plan.p1.TAG).name == p8.GPU_ID, 'P8 compared a different P1 run')
    require(design['torch'] == str(torch.__version__) and design['numpy'] == np.__version__
            and design['threads'] == torch.get_num_threads(), 'CPU runtime differs from P8')
    scan = all_p8_rows(anchors, case_scan, p1_index)
    pairs = pair_cases(anchors)
    require(len(pairs) == 17 and cases == {**dict.fromkeys(pairs, 'discordant'),
                                         **dict.fromkeys(pairs.values(), 'control')}, 'P8 matched sample changed')
    joins = {'pilot': p16_join('pilot')}
    if phase == 'full':
        joins['full'] = p16_join('full')
    sources = source_records(joins)
    population = [(s['source'], s['category'], h) for s, h in plan.identities(phase)]
    if phase == 'full':
        require(set(population) == set(anchors) and len(population) == 876, 'P16 population differs from P8')
    tables = dict(cohort=[], replay=[], swaps=[], neighbors=[])
    groups = plan.groups()
    bank, bank_key = None, None
    for n, key in enumerate(population, 1):
        ds, cat, held = key
        refs = groups[ds, cat]
        prior, fresh, old, new, a0, gpu = signed_rows(key, refs, p1, p1_index, joins, phase)
        record = cohort_row(key, cases.get(key), anchors[key], scan[key], p1_index[key_text(key)],
                            joins[phase][1][key_text(key)]['fresh'], prior, fresh, old, new)
        tables['cohort'].append(record)
        if key in cases or phase == 'pilot':
            if bank_key != (ds, cat):
                bank = None
                bank, meta = load_merger(ds, cat, refs, design, prior['library'])
                bank_key = ds, cat
            require(all(prior['mapping'][k] == meta['order'][held][k]
                        for k in ('input_hash', 'visual_hash', 'position_hash')), f'frozen input mapping {key}')
            details, swaps, neighbors = replay(record, refs, bank, prior, fresh, a0, gpu, old, new,
                                               anchors[key], scan[key])
            tables['replay'].append(details)
            tables['swaps'].extend(swaps)
            tables['neighbors'].extend(neighbors)
            print('CPU replay', key_text(key), 'P16 order matches P8', record['p16_vs_p8_same_order'],
                  'top10 changed query sets', details['top10_query_set_differences'], flush=True)
        if n % 100 == 0:
            print('signed P16 rows verified', n, len(population), flush=True)
    if phase == 'full':
        require(len(tables['replay']) == 34 and len(tables['swaps']) == 34 * 12, 'incomplete P8 detail')
        tables['pairs'] = [dict(discordant=key_text(k), control=key_text(v),
                                library_index_gap=abs(k[2] - v[2])) for k, v in pairs.items()]
    require(source_records(joins) == sources, 'signed evidence changed during replay')
    tables['sources'] = sources
    tables['summary'] = summary(tables['cohort'])
    tables['runtime'] = [dict(arm=ARM, phase=phase, machine=platform.machine(),
                              host=platform.node(), torch=str(torch.__version__), numpy=np.__version__,
                              threads=torch.get_num_threads(), replay_sha256=hashfile(Path(__file__)),
                              historical_rebuild_sha256=hashfile(Path(p8.__file__)),
                              p16_lock_sha256=hashfile(plan.LOCK),
                              native_routes_sha256=design['kernel'], native_prefix_sha256=design['native_sum'])]
    print('cohort totals', tables['summary'][0], flush=True)
    return tables


def publish(tables, out, verify=False):
    require(all(len(tabulate(rows)) < MAX_BYTES for rows in tables.values()), 'D1 table exceeds 5 MB')
    for name, rows in tables.items():
        path = out / f'{name}.csv'
        if not verify and not path.exists():
            out.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix='.d1-', dir=out) as staging:
                staged = Path(staging) / path.name
                checked_csv(staged, rows)
                try:
                    os.link(staged, path)
                except FileExistsError:
                    pass
        print(name, checked_csv(path, rows, verify=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check-pilot', 'run', 'verify'))
    action = parser.parse_args().action
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source runtime.sh for CPU-only work')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    tables = analyze('pilot' if action == 'check-pilot' else 'full')
    if action != 'check-pilot':
        publish(tables, OUT, verify=action == 'verify')


if __name__ == '__main__':
    main()
