"""Derive P21 statistics from completed, signed draw batches."""
import argparse
from hashlib import sha256
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
import time

import numpy as np

import center as s
import center_run as cr
from analysis6 import tabulate
from common6 import ROOT, csv_rows, digest, encode, hashfile, load, require, run_dir
import draw_run

METRICS = s.rs.METRICS
RAW = s.rs.RAW
KINDS = ('L', 'W', 'B', 'R', 'A', 'AP192')
CONTRASTS = ('B-L', 'W-R', 'R-L', 'W-B', 'W-L', 'A-AP192', 'normal', 'other', 'interaction')
INTERVAL = ('point', 'low', 'high', 'joint_low', 'joint_high')
NORMAL = ('n_low', 'n_high', 'mean_low', 'mean_high', 'p95_low', 'p95_high',
          'mean_difference', 'p95_difference', 'paired_difference_std')
NORMAL_METRICS = NORMAL[-3:]
OMISSION_ARMS = ('W', 'B', 'R', 'A', 'L')
REFERENCES = ('L', 'AP192')
PRESSURE = s.EXT / 'pressure/results/grid'
OUT = s.OUT / 'stats'
CACHE = s.R / 'extension/centering/statistics'
SCHEMA = 1
CSV_LIMIT = 5_000_000
CSV_ROWS = 8000
POINT_TOL = 1.e-12


class SignedBatches:
    """Access batch columns in paired draw order without concatenating the full matrices."""

    def __init__(self, folder, rec, config):
        self.width = len(config['arms'])
        self.reps = config['repetitions']
        self.categories = tuple(rec['categories'])
        self.draws = {}
        self.products = np.empty((len(self.categories), len(RAW), self.width))
        blocks = s.rs.pieces(self.width, config['block'])
        require(set(rec['batches']) == {str(a) for a, _ in blocks}, 'incomplete draw receipts')
        self.starts = np.empty(self.width, dtype=np.intp)
        version = digest(config)
        for a, b in blocks:
            path = folder / 'batches' / f'{a:05}'
            signed = path / 'accepted.json'
            meta = load(signed)
            require(hashfile(signed) == rec['batches'][str(a)] and
                    set(meta['arrays']) == {'draws', 'summary'}, f'draw receipt mismatch {a}')
            key = digest([version, a, b, *config['arms'][a:b]])
            draws, products = s.rs.load_part(path, key, True)
            require(draws.shape == (len(METRICS), self.reps + 1, b-a) and
                    meta['shape'] == list(draws.shape) and
                    products.shape == (len(self.categories), len(RAW), b-a) and
                    draws.dtype == products.dtype == np.dtype('float64') and
                    np.isfinite(products).all(), f'bad draw batch {a}')
            self.draws[a] = draws
            self.products[:, :, a:b] = products
            self.starts[a:b] = a

    def points(self):
        result = np.concatenate([batch[:, 0] for batch in self.draws.values()], axis=1)
        require(np.isfinite(result).all(), 'missing original point estimates')
        return result

    def gather(self, metric, cols):
        cols = np.asarray(cols)
        require(cols.ndim == 1 and np.all((cols >= -1) & (cols < self.width)), 'invalid columns')
        out = np.full((self.reps + 1, len(cols)), np.nan)
        sel = cols >= 0
        where = np.flatnonzero(sel)
        starts = self.starts[cols[sel]]
        for start in np.unique(starts):
            pos = where[starts == start]
            block = self.draws[start][metric][:, cols[pos] - start]
            require(np.isfinite(block).all(), f'missing signed values in batch {start}')
            out[:, pos] = block
        return out


def signed_batches(d, columns, stamp):
    raw_dir = run_dir(cr.raw(d))
    raw_rec = load(raw_dir / 'accepted.json')
    raw_cfg = raw_dir / 'config.json'
    raw_config = load(raw_cfg)
    cal_path = raw_dir / 'calibration.json'
    cal = load(cal_path)
    columns_id = digest(list(columns))
    tags = [s.NORMAL, *(tag for phase in ('cal', 'test') for tag in s.parents(phase, d))]
    require(raw_rec['run'] == raw_dir.name == raw_config['run']
            and raw_config['tag'] == cr.raw(d)
            and raw_config['parents'] == [run_dir(tag).name for tag in tags]
            and raw_config['scope'] == dict(stamp=stamp, columns=columns_id, dataset=d)
            and raw_rec['stamp'] == cal['stamp'] == stamp
            and raw_rec['arms'] == columns_id
            and raw_rec['config'] == hashfile(raw_cfg)
            and raw_rec['calibration'] == hashfile(cal_path), 'P21 raw/calibration binding')
    cut_path = raw_dir / 'cuts.npy'
    cuts = np.load(cut_path, mmap_mode='r', allow_pickle=False)
    require(hashfile(cut_path) == cal['sha'] and cuts.dtype == np.float64
            and cuts.shape == (len(cal['categories']), len(columns))
            and np.isfinite(cuts).all(), 'P21 observed cuts')

    tag = cr.draw(d)
    folder = run_dir(tag)
    draw_path = folder / 'accepted.json'
    rec = load(draw_path)
    config = s.rs.versioned(d, columns, stamp, [cr.raw(d)])
    draw_cfg = folder / 'config.json'
    registration = load(draw_cfg)
    require(rec['config'] == config and rec['thresholds'] == cal['digest']
            and rec['categories'] == cal['categories'] == sorted(set(cal['categories']))
            and rec['run'] == folder.name == registration['run']
            and registration['tag'] == tag
            and rec['registered'] == hashfile(draw_cfg)
            and registration['parents'] == [raw_dir.name]
            and registration['scope'] == dict(design=config, coordinator=hashfile(draw_run.__file__)),
            'P21 draw/calibration binding')
    sources = [s.LOCK, raw_dir / 'accepted.json', raw_cfg, cal_path, cut_path, draw_cfg, draw_path,
               run_dir(s.NORMAL) / 'accepted.json']
    return SignedBatches(folder, rec, config), cuts, sources


def switch_columns(columns, fields, policy):
    """Build the L/W/B/R/A/AP192 source map with -1 for absent derived arms."""
    ids = {a: i for i, a in enumerate(columns)}
    require(len(ids) == len(columns) and len(set(fields)) == len(fields), 'duplicate columns')
    ix = np.asarray([[ids[policy[a]['low']], ids[a], ids.get('B_'+a, -1),
                      ids.get('R_'+a, -1), ids.get('A_'+a, -1), ids['AP192']]
                     for a in fields], dtype=np.intp)
    require(np.array_equal(ix[:, 2] == -1, ix[:, 3] == -1) and
            np.array_equal(ix[:, 2] == -1, ix[:, 4] == -1), 'inconsistent proxy availability')
    return ix


def derived_values(values):
    """Apply the score decomposition separately to each observed/bootstrapped metric."""
    l, w, b, r, a, ap192 = values
    bl, wr, rl, wb = b-l, w-r, r-l, w-b
    wl = w-l
    normal, other = .5*(bl+wr), .5*(rl+wb)
    full = np.isfinite(normal)
    require(np.allclose((normal+other)[full], wl[full], rtol=0, atol=1.e-12),
            'metric decomposition is not additive')
    return bl, wr, rl, wb, wl, a-ap192, normal, other, wr-bl


def contrast_intervals(batches, ix, chunk=192):
    """Accumulate the centered-error maximum over every available switch in each family."""
    n = len(ix)
    stats = np.full((len(METRICS), len(CONTRASTS), n, len(INTERVAL)), np.nan)
    maxima = np.zeros((len(METRICS), len(CONTRASTS), batches.reps))
    covered = np.zeros((len(METRICS), len(CONTRASTS)), dtype=np.intp)
    for k, metric in enumerate(METRICS):
        for start, stop in s.rs.pieces(n, chunk):
            columns = ix[start:stop]
            wanted, inv = np.unique(columns, return_inverse=True)
            scores = batches.gather(k, wanted)
            mapped = scores[:, inv.reshape(columns.shape)].transpose(2, 0, 1)
            for j, delta in enumerate(derived_values(mapped)):
                use = np.flatnonzero(np.isfinite(delta[0]))
                require(np.isfinite(delta[:, use]).all(), 'incomplete individual draws')
                if not len(use):
                    continue
                delta = delta[:, use]
                at = start + use
                covered[k, j] += len(at)
                stats[k, j, at, 0] = delta[0]
                stats[k, j, at, 1:3] = np.quantile(delta[1:], (.025, .975), axis=0).T
                err = np.max(np.abs(delta[1:]-delta[0]), axis=1)
                np.maximum(maxima[k, j], err, out=maxima[k, j])
        print('intervals', metric, n, flush=True)
    radius = np.quantile(maxima, .95, axis=2)
    radius[covered == 0] = np.nan
    stats[:, :, :, 3] = stats[:, :, :, 0] - radius[:, :, None]
    stats[:, :, :, 4] = stats[:, :, :, 0] + radius[:, :, None]
    expected = np.full(len(CONTRASTS), int((ix[:, 2] >= 0).sum()))
    expected[CONTRASTS.index('W-L')] = n
    require(np.array_equal(covered, np.broadcast_to(expected, covered.shape)), 'wrong family size')
    return stats, radius, covered


def pool_products(products):
    """Recover the six point metrics at the original cuts on any nonempty product subset."""
    require(len(products) > 0, 'empty product subset')
    p = {name: products[:, i, :] for i, name in enumerate(RAW)}
    values = {k: p[k].sum(0) for k in ('micro_tp', 'fp', 'tp')}
    values.update({k: p[k].mean(0) for k in ('auroc', 'ap')})
    observed = p['normal'] > 0
    values['micro_at_05'] = np.where(observed, p['micro_tp_at_05'], 0).sum(0) / np.where(
        observed, p['micro'], 0).sum(0)
    return np.stack([values[k] for k in METRICS])


def win_flags(d, lhs, rhs, tolerance):
    """P22's original-answer rule, also applied to the omission diagnostics."""
    if d == 'KSDD2':
        j = METRICS.index('ap')
        return lhs[j] > rhs[j]
    m, f, u = (METRICS.index(k) for k in ('micro_tp', 'fp', 'auroc'))
    return (lhs[m] > rhs[m]) & (lhs[f] <= rhs[f]) & (lhs[u] >= rhs[u] - tolerance)


def omissions(d, product, point, ix, tolerance):
    expect = pool_products(product)
    require(np.array_equal(expect[:3], point[:3]) and
            np.allclose(expect[3:], point[3:], rtol=0, atol=POINT_TOL),
            'original estimates disagree with product totals')
    choices = ix[:, [KINDS.index(k) for k in OMISSION_ARMS]]
    refs = ix[:, [KINDS.index(k) for k in REFERENCES]]
    valid = choices >= 0

    def compare(z):
        a = z[:, np.maximum(choices, 0)][:, :, :, None]
        b = z[:, refs][:, :, None, :]
        return np.where(valid[:, :, None], win_flags(d, a, b, tolerance), -1).astype(np.int8)

    full = compare(point)
    n = len(product) if len(product) > 1 else 0
    omitted = np.empty((n, *point.shape))
    flags = np.empty((n, *full.shape), dtype=np.int8)
    for j in range(n):
        omitted[j] = pool_products(np.delete(product, j, axis=0))
        flags[j] = compare(omitted[j])
    return omitted, flags, full


def normal_diagnostics(matrix, low, high):
    a, b = matrix[:, low], matrix[:, high]
    valid_a, valid_b = np.isfinite(a).all(0), np.isfinite(b).all(0)
    n_a, n_b = np.isfinite(a).sum(0), np.isfinite(b).sum(0)
    require(np.array_equal(n_a, valid_a * len(matrix)) and
            np.array_equal(n_b, valid_b * len(matrix)), 'partial normal support')
    lo, hi = a.mean(0), b.mean(0)
    p_lo, p_hi = np.quantile(a, .95, axis=0), np.quantile(b, .95, axis=0)
    return np.stack((n_a, n_b, lo, hi, p_lo, p_hi, hi-lo, p_hi-p_lo, (b-a).std(0)))


def normal_values(d, categories):
    bank = s.library()
    require(set(categories) == {cat for ds, cat in bank if ds == d}, 'normal product coverage')
    samples, metadata = [], []
    for cat in categories:
        matrix, aliases = bank[d, cat]
        result = normal_diagnostics(matrix, s.NAMES['low'], s.NAMES['high'])
        missing = np.flatnonzero(np.isnan(result[-3]))
        expected = [i for i, a in enumerate(s.FIELDS) if a in s.ABSENT] if (
            d, cat) == ('MVTec', 'toothbrush') else []
        require(np.array_equal(missing, expected), 'unexpected normal absence')
        samples.append(result)
        metadata.append(dict(dataset=d, category=cat, n=len(matrix),
                             normal_low=s.STATIC[aliases[0]], normal_high=s.STATIC[aliases[1]],
                             missing_switches=len(missing)))
    detail = np.stack(samples)
    return detail, detail[:, -len(NORMAL_METRICS):].mean(0), metadata


def pressure_check(d, columns, point, flags):
    """Recover and check P22's per-dataset masks and source point estimates."""
    lock_path = s.R / 'extension/pressure/grid.json'
    lock = load(lock_path)
    require(digest(lock['spec']) == lock['stamp'] and tuple(lock['spec']['names']) == s.REF,
            'P22 roster binding')
    tolerance = lock['spec']['tolerance']
    raw_path = run_dir('pressure-grid-'+d) / 'accepted.json'
    assess_path = run_dir('pressure-assess-'+d) / 'accepted.json'
    require(load(raw_path)['stamp'] == load(assess_path)['config']['stamp'] == lock['stamp'],
            'P22 dataset binding')
    wanted = {}
    index = {a: i for i, a in enumerate(columns)}
    field_rows = {a: i for i, a in enumerate(s.FIELDS)}
    field_titles = {}
    for a in s.FIELDS:
        title = ('P4__' if a.startswith('CT') else 'P8__') + a
        wanted[title] = index[a]
        field_titles[a] = title
    wanted.update({'P8__'+a: index[b] for a, b in s.OVERLAP.items()})
    wanted.update({'P4__'+a: index[a] for a in s.ALIAS})
    wanted.update({a: index[a] for a in s.REF})
    require(len(wanted) == len(s.FIELDS)+len(s.OVERLAP)+len(s.ALIAS)+len(s.REF),
            'P22 label collision')

    def read(paths):
        rows = {}
        for path in paths:
            for row in csv_rows(path):
                a = row['arm']
                if a in wanted:
                    require(a not in rows, f'duplicate P22 row {a}')
                    rows[a] = row
        require(set(wanted) == set(rows), 'incomplete P22 matches')
        return rows

    quality_files = sorted((PRESSURE / d).glob('quality_[0-9][0-9].csv'))
    detail_files = sorted((PRESSURE / d).glob('check_[0-9][0-9].csv'))
    joint_files = sorted(PRESSURE.glob('comparison_[0-9][0-9].csv'))
    ties = PRESSURE / 'ties.csv'
    sources = [lock_path, raw_path, assess_path, *quality_files, *detail_files, *joint_files]
    if d == 'KSDD2':
        check_ties = csv_rows(ties)
        require(tuple(r['control'] for r in check_ties) == s.REF and
                all(int(r['different']) == 0 for r in check_ties), 'P22 AP exact tie audit changed')
        sources.append(ties)
    q, detail, joint = read(quality_files), read(detail_files), read(joint_files)
    refs = point[:, [index[a] for a in s.REF]]
    max_diff = np.zeros(len(METRICS))
    verified_masks = {}
    for a, i in wanted.items():
        raw, extra, all_ds = q[a], detail[a], joint[a]
        require(raw['index'] == extra['index'] == all_ds['index'], f'P22 point index {a}')
        before = np.asarray([float((extra if k == 'micro_at_05' else raw)[k]) for k in METRICS])
        diff = abs(point[:, i]-before)
        require((diff[:3] == 0).all() and (diff[3:] < POINT_TOL).all(), f'P22 point drift {a}')
        max_diff = np.maximum(max_diff, diff)
        win = win_flags(d, point[:, i:i+1], refs, tolerance)
        mask = ''.join('1' if v else '0' for v in win)
        require(mask == raw['mask'] and len(all_ds['mask']) == len(s.REF) and
                all(v == '0' or u == '1' for u, v in zip(mask, all_ds['mask'], strict=True)),
                f'P22 comparator mask drift {a}')
        verified_masks[a] = (mask, all_ds['mask'])

    for a, b in s.OVERLAP.items():
        require(verified_masks['P8__'+a] == verified_masks[field_titles[b]], f'P22 overlap drift {a}')
    rows = []
    for a, title in field_titles.items():
        mask, joint_mask = verified_masks[title]
        if len(flags):
            w_ap = flags[:, field_rows[a], OMISSION_ARMS.index('W'), REFERENCES.index('AP192')]
            require(np.count_nonzero(w_ap == 1) == int(detail[title]['AP192_omit']),
                    f'P22 W/AP192 product omission drift {a}')
        rows.append(dict(dataset=d, arm=a, p22_arm=title, mask=mask, wins=mask.count('1'),
                         wins12=mask[:12].count('1'), wins_new=mask[12:].count('1'),
                         p22_joint_mask=joint_mask))
    return rows, dict(labels=len(wanted), tolerance=tolerance,
                      max_point_abs_diff=dict(zip(METRICS, max_diff, strict=True))), sources


def omission_rows(d, fields, flags, full):
    counts = (flags == 1).sum(0)
    for i, a in enumerate(fields):
        row = dict(dataset=d, arm=a, product_omissions=len(flags))
        for j, name in enumerate(OMISSION_ARMS):
            for k, ref in enumerate(REFERENCES):
                flag = int(full[i, j, k])
                key = name+'_vs_'+ref
                row[key] = None if flag == -1 else flag
                row[key+'_omitted_wins'] = int(counts[i, j, k]) if flag >= 0 and len(flags) else None
        yield row


def store(path, write, verify):
    """Validate immutable results, using a same-directory temporary file for new artifacts."""
    if verify:
        class HashWriter:
            def __init__(self):
                self.digest = sha256()

            def write(self, data):
                self.digest.update(data)
                return len(data)

        stream = HashWriter()
        write(stream)
        expected = stream.digest.hexdigest()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'.') as stream:
            write(stream)
            stream.flush()
            expected = hashfile(stream.name)
            if not path.exists():
                os.chmod(stream.name, 0o400)
                try:
                    os.link(stream.name, path)
                except FileExistsError:
                    pass
    require(hashfile(path) == expected, f'changed output {path}')
    return expected


def write_csv(path, rows, verify):
    raw = tabulate(rows)
    require(len(raw) < CSV_LIMIT, f'CSV size limit: {path}')
    return dict(rows=len(rows), bytes=len(raw), sha256=store(path, lambda f: f.write(raw), verify))


def csv_slices(out, name, rows, verify):
    return {f'{name}_{i//CSV_ROWS:02}.csv':
            write_csv(out / f'{name}_{i//CSV_ROWS:02}.csv', rows[i:i+CSV_ROWS], verify)
            for i in range(0, len(rows), CSV_ROWS)}


def source_locator(path):
    return str(Path(path).resolve().relative_to(ROOT))


def run(d, verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    start = time.monotonic()
    stamp = cr.check()
    columns = s.columns(d)
    ix = switch_columns(columns, s.FIELDS, s.POLICY)
    missing = [s.FIELDS[i] for i in np.flatnonzero(ix[:, KINDS.index('B')] < 0)]
    require(missing == (list(s.ABSENT) if d == 'MVTec' else []), 'P21 missing switch inventory')
    batch, cuts, sources = signed_batches(d, columns, stamp)
    point = batch.points()
    tolerance = load(s.R / 'extension/pressure/grid.json')['spec']['tolerance']
    omitted, flags, full = omissions(d, batch.products, point, ix, tolerance)
    wins, pressure, p22_sources = pressure_check(d, columns, point, flags)
    require(pressure['tolerance'] == tolerance, 'P22 tolerance changed')
    normal, normal_point, normal_meta = normal_values(d, batch.categories)
    print('verified inputs', d, len(columns), len(batch.categories), round(time.monotonic()-start, 2),
          flush=True)
    stats, radius, family = contrast_intervals(batch, ix)
    out, cache = OUT / d, CACHE / d
    arrays = {
        'points.npy': (point, ('metric', 'column')),
        'products.npy': (batch.products, ('product', 'raw_metric', 'column')),
        'cuts.npy': (cuts, ('product', 'column')),
        'switch_columns.npy': (ix, ('switch', 'kind')),
        'contrasts.npy': (stats, ('metric', 'contrast', 'switch', 'interval')),
        'normal_products.npy': (normal, ('product', 'normal_measure', 'switch')),
        'normal_points.npy': (normal_point, ('normal_metric', 'switch')),
        'omitted.npy': (omitted, ('omitted_product', 'metric', 'column')),
        'omit_wins.npy': (flags, ('omitted_product', 'switch', 'omission_arm', 'reference')),
        'full_wins.npy': (full, ('switch', 'omission_arm', 'reference')),
    }
    bins = {}
    for name, (array, axes) in arrays.items():
        path = cache / name
        bins[name] = dict(path=source_locator(path), dtype=array.dtype.str, shape=list(array.shape),
                          axes=list(axes), sha256=store(path, lambda f: np.save(
                              f, array, allow_pickle=False), verify))
    band_rows = [dict(dataset=d, metric=k, contrast=j, radius=radius[i, t],
                      family=int(family[i,t]), missing=len(s.FIELDS)-int(family[i,t]), reps=batch.reps)
                 for i, k in enumerate(METRICS) for t, j in enumerate(CONTRASTS)]
    table = {'bands.csv': write_csv(out / 'bands.csv', band_rows, verify),
             'normal_products.csv': write_csv(out / 'normal_products.csv', normal_meta, verify)}
    index = {a: i for i, a in enumerate(columns)}
    static_rows = [dict(dataset=d, arm=a, **dict(zip(METRICS, point[:, index[a]], strict=True)))
                   for a in s.STATIC]
    table['static.csv'] = write_csv(out / 'static.csv', static_rows, verify)
    table.update(csv_slices(out, 'wins', wins, verify))
    table.update(csv_slices(out, 'omissions', list(omission_rows(d, s.FIELDS, flags, full)), verify))
    signatures = {source_locator(p): hashfile(p) for p in (*sources, *p22_sources,
                                                            Path(__file__), s.HERE / 'STATS.md')}
    info = dict(schema=SCHEMA, dataset=d, stamp=stamp, seed=s.rs.SEED, draws=batch.reps,
                pressure=pressure, missing=missing, inputs=signatures, arrays=bins, tables=table,
                axes=dict(metric=list(METRICS), raw_metric=list(RAW), column=list(columns),
                          switch=list(s.FIELDS), kind=list(KINDS), product=list(batch.categories),
                          contrast=list(CONTRASTS), interval=list(INTERVAL), control=list(s.REF),
                          normal_measure=list(NORMAL), normal_metric=list(NORMAL_METRICS),
                          omitted_product=list(batch.categories) if len(omitted) else [],
                          omission_arm=list(OMISSION_ARMS), reference=list(REFERENCES)))
    raw = encode(info) + b'\n'
    print('statistics', d, store(out / 'accepted.json', lambda f: f.write(raw), verify),
          'seconds', round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=s.DS)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    s.install()
    run(args.dataset, args.verify)
