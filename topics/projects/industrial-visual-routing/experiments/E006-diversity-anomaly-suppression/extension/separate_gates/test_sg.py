"""Exhaustive synthetic checks of P63 score preservation and restorations."""
from hashlib import sha256

import numpy as np

import sg_data as s
import sg_run as run


def synthetic():
    rng = np.random.default_rng(63)
    cp = np.array([.431, .433, s.BOUNDARIES['high'], .435, .435, .436, .438,
                   s.BOUNDARIES['low'], .439, .439, .441])
    axis = np.unique(np.r_[cp, s.CENTER, .44])
    high_rows = [0, 2, 4, 5, 8, 10]
    risks = np.zeros((2, len(cp)))
    risks[:, high_rows] = 2
    concentrated = rng.random(len(cp)) >= .5
    witnesses = {'high': dict(product_index=0, product_row=2, joint_row=2),
                 'low': dict(product_index=1, product_row=2, joint_row=7)}
    witnesses['high']['contexts'] = [{'restored': 'A5_side_3'}] * 2
    witnesses['low']['contexts'] = [{'restored': 'X_RO_2_LR'}] * 2
    parts = []
    for i, seq in enumerate((np.arange(5), np.arange(5, len(cp)))):
        values = rng.integers(0, 5, size=(len(seq), len(s.lk_index.COLUMNS))).astype(np.float64)
        for side, (a, b) in {'high': (s.COLUMNS[4], s.COLUMNS[2]), 'low': s.COLUMNS[1::-1]}.items():
            if witnesses[side]['product_index'] == i:
                values[2, [a, b]] = [21, -21]
                concentrated[seq[2]] = False
        reps = s.lk_index.fold.canonical(values)
        parts.append(s.lk_index.fold.Product(str(i), seq, 0, values, reps, None, [], [], {}))
    data = s.Inputs(parts, risks, cp, concentrated, axis, np.arange(len(axis)), witnesses)
    require = s.require
    for g, (_, threshold) in enumerate(s.CONTEXTS):
        base = s.code_grid(data, g, 'none')
        for mode in s.MODES:
            low_map, high_map, vectors, ids = s.code_grid(data, g, mode)
            if mode != 'none':
                run.verify_restore(data, g, mode, base, (low_map, high_map, vectors, ids))
            unique = set()
            for u, lower in enumerate(axis):
                for v, upper in enumerate(axis):
                    scores = []
                    for j, part in enumerate(parts):
                        col = list(s.COLUMNS)
                        seq = part.seq
                        low = risks[g, seq] < threshold
                        routed = np.where(low, np.where(cp[seq] < lower, col[1], col[0]),
                                          np.where(cp[seq] < upper, col[4],
                                                   np.where(concentrated[seq], col[3], col[2])))
                        for side, w in witnesses.items():
                            if mode in (side, 'both') and j == w['product_index']:
                                routed[w['product_row']] = s.lk_index.COLUMNS.index(w['contexts'][g]['restored'])
                        expected = part.values[np.arange(len(seq)), routed]
                        got = part.recover(vectors[j][ids[j, low_map[u], high_map[v]]])
                        require(np.array_equal(expected.view('u8'), got.view('u8')), 'exact brute-force score grid')
                        scores.append(expected.tobytes())
                    unique.add(sha256(b''.join(scores)).digest())
            require(len(unique) == (low_map.max()+1)*(high_map.max()+1), 'only unique dataset scores')
    empty, first = s.gate(axis, cp[:0], np.zeros(0, 'u1'), np.zeros(0, 'u1'))
    require(empty.shape == (1, 0) and first.tolist() == [0], 'empty branch')
    require(s.window_indices(axis, (.432, .437)).tolist() == list(range(1, 7)),
            'closed endpoints map to first state >= endpoint')
    print('P63 exhaustive synthetic gate, tie, score and restore checks passed', flush=True)


if __name__ == '__main__':
    synthetic()
