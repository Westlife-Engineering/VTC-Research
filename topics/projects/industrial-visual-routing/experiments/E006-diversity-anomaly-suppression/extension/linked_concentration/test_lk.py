"""P58 fixed-threshold routing, scope, and bounded historical checks."""
import os
import sys
import unittest

import numpy as np

import lk_grid as u
import lk_probe as probe
from ua_probe import lane


def expected(low_risk, cp, up, kind, cut, scores):
    """Direct image routing independent of the two preselected scan columns."""
    low_cut = u.CENTER if kind == 'low_fixed' else cut
    high_cut = u.CENTER if kind == 'high_fixed' else cut
    lower_lr = cp >= low_cut
    if kind == 'reverse':
        lower_lr = ~lower_lr
    elif kind in ('LR', 'FO'):
        lower_lr = np.full(len(cp), kind == 'LR', bool)
    upper = np.where(up, scores[u.base.UPPER[1]], scores[u.base.UPPER[0]])
    high = np.where(cp >= high_cut, upper, scores[u.BACKGROUNDS[0]])
    return np.where(low_risk, np.where(lower_lr, *(scores[k] for k in u.base.LOWER)), high)


class RoutingTest(unittest.TestCase):
    def test_scope_and_signed_coordinate_layout(self):
        self.assertEqual(u.ACTIONS.shape, (108, 3))
        self.assertEqual(u.TOTAL, 1770984)
        labels = u.labels()
        for i, ((z, t), upper, kind) in enumerate(u.DIRECTIONS):
            row = labels[i]
            self.assertEqual((row['signal'], row['t'], row['up_id'], row['kind']), (z, t, upper, kind))
            self.assertEqual(i, (u.PRIMARY.index((z, t)) * 3 + upper) * 6 + u.KINDS.index(kind))
        self.assertEqual(probe.prior_count(u.RISK[0]), 192)

    def test_all_rules_at_adjacent_fp64_and_infinite_gates(self):
        cp = np.repeat([.4, np.nextafter(u.CENTER, 0.), u.CENTER, np.nextafter(u.CENTER, 1.), .5], 6)
        z = np.tile([-1., 0., 0., 2., 2., 2.], 5)
        scores = {arm: np.full(len(cp), i, np.float64) for i, arm in enumerate(u.base.ENDPOINTS)}
        prefixes = np.zeros((len(cp), 192), np.int16)
        prefixes[:, 95] = np.tile([2, 2, 3, 3, 4, 4], 5)
        prefixes[:, 179] = np.tile([3, 4, 3, 4, 3, 4], 5)
        use_fo = u.choose(prefixes)
        risks = {name: z + t for name, t in u.PRIMARY}
        columns = u.route_columns(scores, risks, cp, use_fo)
        for cut in (cp.min(), *np.unique(cp), np.inf):
            for ((signal, t), up_id, kind), (a, b, _) in zip(u.DIRECTIONS, u.TRIPLES, strict=True):
                found = np.where(cp >= cut, columns[b], columns[a])
                literal = expected(risks[signal] < t, cp, use_fo[up_id], kind, cut, scores)
                np.testing.assert_array_equal(found.view(np.uint64), literal.view(np.uint64))

    def test_local_axis_maps_exact_ge_predicates(self):
        blocks = {pair: np.array([[.3, .4, .5 + i / 100]]) for i, pair in enumerate(u.SPLITS)}
        shared, local, index = u.rd.grid(blocks, 0)
        for (_, d), values in blocks.items():
            np.testing.assert_array_equal(values.T >= shared, values.T >= local[d][index[d]])


def example():
    """Read and recompute one primary-risk slice of 32 shared P53 gates."""
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    prior = u.histories()
    data = u.prepare(prior)
    key = u.RISK[0]
    full, local, index = u.rd.grid(data.risk, 0)
    signal = 'TM0177'
    records = tuple(x for x in probe.overlaps(key) if x.signal == signal)
    chosen = sorted({x.line for x in records})
    states = sorted({probe.state_at(full, x.cut) for x in records})
    shared = full[states]
    original_axes = u.cc.histories()[2]
    visual_parent = u.prefix.observed()
    for ph, d in u.SPLITS:
        x = dict(zip(u.base.COLUMNS, u.base.score_source().scores[ph, d].T, strict=True))
        cp = data.risk[ph, d][0]
        ordered = u.visual.subset(visual_parent, ph, d, u.base.cohort(d, ph)[1])
        prefix = ordered['prefix']
        choices = (np.zeros(len(cp), bool), prefix[:, 95] >= 3, prefix[:, 179] >= 4)
        columns = data.bank.scores[ph, d]
        for ((z, t), up_id, kind), (low, high, _) in zip(u.DIRECTIONS, u.ACTIONS, strict=True):
            for cut in (full[0], u.CENTER, np.inf):
                found = np.where(cp >= cut, columns[:, high], columns[:, low])
                literal = expected(original_axes[f'{z}-{ph}-{d}'] < t, cp, choices[up_id], kind, cut, x)
                u.require(u.mixture.same_bits(found, literal), 'P58 direct signed single-answer routing')
    Library, reduce = u.branch_grid._kernel(tuple(u.TRIPLES[i] for i in chosen), u.ENDPOINTS)
    source = {d: {cat: dict(part, c=tuple(data.masks[ph, d][ids, 0] for ph, ids in
                                          zip(('cal', 'test'), part['indices'], strict=True)))
                  for cat, part in data.bank.parts[d].items()} for d in u.DS}
    grid = shared, local, {d: index[d][states] for d in u.DS}
    native = source, {key: {pair: v[0] for pair, v in data.risk.items()}}, {key: grid}, data.bank.refs, data.bank.exact
    libraries = {d: Library(native, key, d) for d in u.DS}
    for d, lib in libraries.items():
        u.require(lib.update(1) == len(source[d]), 'P58 selected native product coverage')
    row = reduce(libraries, shared, 0)
    historical = u.p53.read(prior, (signal, 0, u.normal.WIDTH))
    for item in records:
        now = lane(row, 0, chosen.index(item.line), len(shared), len(chosen), 0)
        old = lane(historical, item.old_mask, item.old_line, u.normal.STATE_COUNT, len(u.normal.TRIPLES), 0)
        state = states.index(probe.state_at(full, item.cut))
        probe.check_point(now, state, old, item.old_state, f'smoke {signal}/{item.line}/{item.cut}')
    print('P58 native smoke', len(full), 'states', len(records), 'P53 gates', len(row['state']),
          'complete points on bounded native slice', flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--example']:
        example()
    else:
        unittest.main()
