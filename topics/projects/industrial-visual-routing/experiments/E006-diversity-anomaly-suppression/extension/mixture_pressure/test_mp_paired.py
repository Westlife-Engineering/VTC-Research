"""Independent draw comparison and bounded end-to-end P39 witness."""
import sys
import unittest

import numpy as np

import mp_points as points
from mp_bootstrap import boot, joint
from mp_outcomes import native
from mp_shared import mixture, prepare_cpu
from mp_points import DS, K, NR, REF, draw, hashfile, ix, load, paired, pos, pp, require, run_dir


def python_masks(d, ids, tables, den):
    groups = len(tables)
    count = (ids.shape[1] - len(REF)) // NR
    raw = joint.gather(tables, ids, den)
    if d == K:
        a, = raw
        scores = a.astype(np.float64)
        alt = scores[len(REF):, 1:].reshape(count, NR, -1)
        best = scores[:len(REF), 1:].max(axis=0)
        vs24 = alt > best
        over = alt[:, :1] > alt
        under = alt > alt[:, :1]
    else:
        det, fp, auc = raw
        cols = [value[len(REF):, 1:].reshape(count, NR, -1) for value in (det, fp, auc)]
        control = (det[:len(REF), 1:].max(0), fp[:len(REF), 1:].min(0), auc[:len(REF), 1:].max(0))
        w = tuple(val[:, :1] for val in cols)

        def wins(a, b):
            return (a[0] > b[0]) & (a[1] <= b[1]) & (a[2] - b[2] >= -1e-14)

        vs24, over, under = wins(cols, control), wins(w, cols), wins(cols, w)
    require(groups in (1, 12, 15), 'P43 witness products')
    return {k: np.packbits(v, axis=2) for k, v in zip(paired.BYTES, (vs24, over, under), strict=True)}


def source_draw_blocks(d, product, ids):
    """Retrieve only P39's signed product blocks touched by this small witness."""
    summary, _ = mixture.read(())
    source = mixture.tm_replay.boot
    folder = run_dir(source.tag(d))
    accepted = folder / 'accepted.json'
    require(hashfile(accepted) == summary['sources']['bootstrap:' + d]['sha256'], 'P39 bootstrap receipt')
    rec = load(accepted)
    den_file = folder / 'roc_denominator.npy'
    require(hashfile(den_file) == rec['den'], 'P39 denominator signature')
    den = np.load(den_file, allow_pickle=False)
    out = np.empty((len(ids), draw.DRAWS), dtype=np.float64 if d == K else np.uint32)
    for block, active in pp.groups(ids // source.WIDTH):
        first = block * source.WIDTH
        key = source.relative(product, first)
        path = folder / key
        receipt = path.with_suffix('.json')
        proof = load(receipt)
        require(hashfile(receipt) == rec['blocks'][key] and proof['key']['first'] == first
                and proof['key']['category'] == product, 'P39 product draw tile')
        old = draw.reopen(path.parent, {path.name: proof['data']})[path.name]
        out[active] = old[ids[active] - first]
    return out, den[product]


def prior_smoke():
    prepare_cpu()
    x = pos.generate(smoke=True)
    loc = x['loc']
    print('P43 selected P39 positions', loc[:, 1:].tolist(), flush=True)
    datasets = {}
    boot.alerts.prepare()
    joint.prepare()
    for d in DS:
        print('P43 witness', d, flush=True)
        _, _, _, parts = ix.library(d)
        _, parent = ix.source(d, x, len(parts))
        _, prior_tables = mixture.tm_points.check(d)
        states = draw.state_order(parts)
        den = []
        tables = []
        points_by_product = []
        index = []
        maximum = np.zeros(len(points.native.DETAIL))
        j = DS.index(d)
        offset = 0 if j == 0 else x['ends'][2 * j - 1]
        for i, (part, state) in enumerate(zip(parts, states, strict=True)):
            ref, roles, book, _ = ix.product(part, x, offset)
            code = np.r_[ref, roles.ravel()]
            w = np.r_[ref, roles[:, 0]]
            old = parent['index'][i]
            original = np.r_[old[:len(REF)], old[len(REF) + loc[x['owner'], 1]]]
            ix.verify_w(part, w, book, original, parent[f'code{i:02d}'], d + ' ' + part.category)
            raw = points.native.ProductPoints.prepare(part).evaluate(book)
            maximum = np.maximum(maximum, points.verify_w(raw, w, prior_tables[i], original, part.category))
            weights = boot.alerts.weights(part, state)
            estimates = (boot.precision.compute(part, book, weights[1]) if d == K else
                         boot.alerts.compute(part, book, weights))
            source, expected_den = source_draw_blocks(d, i, original)
            np.testing.assert_array_equal(weights[3], expected_den)
            np.testing.assert_array_equal(estimates[w].view(np.uint8), source.view(np.uint8))
            index.append(code)
            points_by_product.append(raw)
            tables.append([estimates])
            den.append(weights[3])
        index = np.stack(index)
        den = np.stack(den)
        pointers = joint.expand_ptr(tables)
        refs = paired.references(d, index, tables, den)
        roles = index[:, len(REF):].T.reshape(len(x['owner']), NR, len(parts))
        out = native.evaluate(np.ascontiguousarray(roles), pointers, den, refs)
        slots = x['p39_slots'][x['owner'], j]
        expected = paired.historic(d, slots)
        rates = x['rates'][x['owner'], j]
        paired.validate(out, expected, rates, d)
        for name, mask in python_masks(d, index, tables, den).items():
            np.testing.assert_array_equal(out[name], mask)
        w_stats = joint.evaluate(np.ascontiguousarray(roles[:, 0].T), pointers, den, refs)
        for k in ('mask', 'counts', 'against'):
            np.testing.assert_array_equal(w_stats[k], expected[k])
        refs, omit = points.native.refs(points_by_product, index, pos.h.hf.DEN[d], d != K)
        local = np.stack([tab[idx] for tab, idx in zip(points_by_product, roles.transpose(2, 0, 1), strict=True)])
        datasets[d] = points.batch(d, local, refs, omit)
        observed = datasets[d]['observed'][:, :, [0, 1, 8 if d == K else 7]]
        target = slice(2, 3) if d == K else slice(None)
        np.testing.assert_allclose(observed[:, :, target], out['observ'][:, :, target], rtol=0., atol=1e-14)
        print('accepted witness', d, 'products', len(parts), 'rates', rates.tolist(),
              'max point delta', maximum.max(), flush=True)
    flags = points.drop_flags(x, datasets)
    print('P43 omission flags', flags.astype(int).tolist(), flush=True)


class Paired(unittest.TestCase):
    def test_ap_draws_exclude_observed_and_keep_direction(self):
        prepare_cpu()
        rng = np.random.default_rng(432)
        table = rng.integers(0, 19, (30, draw.DRAWS)).astype(np.float64) / 20
        ids = np.r_[np.arange(24), np.tile([24, 25, 26, 27, 28], 2)].astype(np.uint32)[None]
        den = np.ones((1, draw.DRAWS), np.int32)
        tables = [[table]]
        ref = joint.reference(joint.gather(tables, ids[:, :len(REF)], den))
        active = ids[:, len(REF):].T.reshape(2, 5, 1)
        out = native.evaluate(np.ascontiguousarray(active), joint.expand_ptr(tables), den, ref)
        scores = table[active[..., 0], 1:]
        expected = scores > table[:len(REF), 1:].max(0)
        np.testing.assert_array_equal(out['vs24'], np.packbits(expected, axis=2))
        np.testing.assert_array_equal(out['over'], np.packbits(scores[:, :1] > scores, axis=2))
        np.testing.assert_array_equal(out['under'], np.packbits(scores > scores[:, :1], axis=2))
        np.testing.assert_array_equal(out['observ'][:, :, 2], table[active[..., 0], 0])


if __name__ == '__main__':
    if sys.argv[1:] == ['--prior']:
        prior_smoke()
    else:
        unittest.main()
