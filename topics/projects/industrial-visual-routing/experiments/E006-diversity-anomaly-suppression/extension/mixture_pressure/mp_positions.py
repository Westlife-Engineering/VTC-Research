"""P43 exact P39 majority coordinates and reversible P35 branch bitmaps."""
from argparse import ArgumentParser
from functools import lru_cache

import numpy as np

from mp_shared import HERE, R, ROOT, mixture, prepare_cpu, reuse, structure
from sp_positions import (AUTH, DS, K, LABELS, M, ORDER, REF, TRIPLES, V, allocate, digest,
                          draw, h, hashfile, keyset, load, pp, require, run_dir, s)

OUT = HERE / 'results'
TAG = 'mixture-pressure-paths'
STUDIES = ('P39',)
COUNT = (136139,)
ACTION_COUNTS = {2: 130537, 6: 5600, 7: 2}
BACKGROUND = tuple(ACTION_COUNTS)
SCAN = mixture.tm_run
DESIGN = mixture.t
RISK = DESIGN.RISK
LEVELS = DESIGN.LEVELS
CP = DESIGN.CP
PARENT = mixture.DEST / 'accepted.json'
FIELDS = ('loc', 'cuts', 'rates', 'slot', 'owner', 'line', 'mask', 'ends', 'alternate',
          'state', 't_bounds', 'cp_bounds', 'p39_slots', 'p39_score')
SOURCE_FIELDS = ('loc', 'best24_min', 'slots', 'score', 'risk_cuts', 'risk_cut_offsets',
                 'cp_levels', 'cp_bounds', *('counts_' + d for d in DS))
FILES = ('PLAN.md', 'mp_positions.py', 'mp_shared.py', 'test_mp_positions.py',
         '../structure_pressure/sp_positions.py', '../tail_mixture/tm_results.py',
         '../tail_mixture/tm_run.py', '../operations/axis_draw.py', '../authority.py')


def spec():
    return dict(code={name: hashfile(HERE / name) for name in FILES},
                parents={'P39_summary': hashfile(PARENT),
                         'P39_scan': hashfile(run_dir(SCAN.TAG) / 'accepted.json')},
                authorization=AUTH, roles=list(LABELS), counts=list(COUNT),
                studies=list(STUDIES), reference=list(REF), fields=list(FIELDS),
                axes=['study', 'position', 'risk', 'cp', 'line', 'drop_fp', 'drop_both'],
                order=list(map(list, ORDER)), cp=list(LEVELS), boundary='open lower, closed upper',
                action_counts={str(k): n for k, n in ACTION_COUNTS.items()}, alternate_action=7)


def parent_population():
    record, arrays = mixture.read(SOURCE_FIELDS)
    settings = record['settings']
    require(record['mode'] == 'paired' and settings['draws'] == 2000
            and settings['datasets'] == list(DS) and settings['references'] == list(REF)
            and settings['risks'] == list(RISK) and settings['cp_labels'] == list(LEVELS)
            and settings['actions'] == h.labels() and settings['paired_fields'][0] == 'best24',
            'P39 summary layout')
    source = arrays['loc']
    minimum = arrays['best24_min']
    slots = arrays['slots']
    require(source.shape == (len(minimum), 5) and source.dtype == np.uint16
            and slots.shape == (len(source), len(DS)) and slots.dtype == np.uint32
            and len(arrays['score']) == len(source), 'P39 summary join')
    for first, stop in mixture.blocks(len(source)):
        values = [arrays['counts_' + d][slots[first:stop, j], 0] for j, d in enumerate(DS)]
        require(np.array_equal(np.minimum.reduce(values), minimum[first:stop]), 'P39 minimum rates')
    ids = np.flatnonzero(minimum > 1000)
    selected = source[ids]
    counts = dict(zip(*np.unique(selected[:, 1], return_counts=True), strict=True))
    require(len(ids) == record['summary']['majority'] == COUNT[0]
            and counts == ACTION_COUNTS and np.all(selected[:, 4] <= selected[:, 3]),
            'P43 complete strict-majority population')
    return ids, arrays


def decode(ids, arrays):
    coordinates = arrays['loc'][ids].astype(np.int32)
    gate, line, state, fp, both = coordinates.T
    risk, cp = np.divmod(gate, len(LEVELS))
    loc = np.column_stack((np.zeros(len(ids), np.int32), ids, risk, cp, line, fp, both)).astype(np.int32)
    offsets = arrays['risk_cut_offsets']
    require(np.all((risk >= 0) & (risk + 1 < len(offsets)))
            and np.all(state < offsets[risk + 1] - offsets[risk]), 'P39 risk states')
    levels = arrays['cp_levels']
    require(np.array_equal(levels, LEVELS), 'P39 CP31 levels')
    cut = offsets[risk] + state
    closed = arrays['risk_cuts'][cut]
    opened = np.where(state != 0, arrays['risk_cuts'][cut - 1], -np.inf)
    cp_bounds = arrays['cp_bounds'][cp]
    require(np.isfinite(closed).all() and np.all(opened < closed)
            and np.all((levels[cp] > cp_bounds[:, 0]) & (levels[cp] <= cp_bounds[:, 1])),
            'P43 threshold boundaries')
    slots = arrays['slots'][ids]
    rates = np.column_stack([arrays['counts_' + d][slots[:, j], 0] for j, d in enumerate(DS)])
    require(np.all(rates > 1000) and np.all(rates <= 2000), 'P43 strict majority by library')
    return dict(loc=loc, cuts=np.column_stack((closed, levels[cp])), rates=rates.astype(np.uint16),
                state=state, t_bounds=np.column_stack((opened, closed)), cp_bounds=cp_bounds,
                p39_slots=slots, p39_score=arrays['score'][ids])


@lru_cache(maxsize=1)
def grid():
    return SCAN.open_grid()


def visual(rows, arrays):
    base, _, axes = grid()
    inputs = load(base / 'inputs.json')['datasets']
    parent = DESIGN.parent.open_grid()
    cp_axis = parent[2][CP]
    cp_labels = arrays['cp_levels']
    state = np.searchsorted(cp_axis, cp_labels)
    require(np.array_equal(axes[CP], cp_labels) and np.array_equal(
        np.column_stack((np.r_[-np.inf, cp_axis][state], cp_axis[state])), arrays['cp_bounds']),
        'P39 CP31 real grid')
    cp = []
    lengths = []
    for phase, dataset in ORDER:
        cohort = h.g.cohort(dataset, phase)[1]
        require(keyset(cohort) == inputs[dataset][phase], 'P39 split order')
        field = axes[f'{CP}-{phase}-{dataset}']
        require(field.shape == (len(cohort),) and np.isfinite(field).all(), 'P39 CP31 observations')
        cp.append(field)
        lengths.append(len(field))
    risks = {}
    for j in np.unique(rows['loc'][:, 2]):
        name = RISK[j]
        a, b = arrays['risk_cut_offsets'][j:j + 2]
        require(np.array_equal(axes[name], arrays['risk_cuts'][a:b]), f'P39 risk grid {name}')
        blocks = [axes[f'{name}-{phase}-{d}'] for phase, d in ORDER]
        require(all(len(v) == n for v, n in zip(blocks, lengths, strict=True)), 'P39 risk phase lengths')
        risks[j] = np.concatenate(blocks)
    return risks, np.concatenate(cp), np.cumsum(lengths)


def encode_routes(loc, cuts, risks, cp):
    # P35 uses the concentration column as part of a grouping key. All P43
    # labels threshold the same CP31 input and retain distinct cuts in `cuts`.
    grouped = loc.copy()
    grouped[:, 3] = 0
    return structure.encode_routes(grouped, cuts, risks, cp[None, :])


def smoke_ids(ids, arrays):
    line = arrays['loc'][ids, 1]
    return np.sort(np.concatenate([ids[line == k][np.linspace(0, n - 1, min(2, n), dtype=int)]
                                   for k, n in ACTION_COUNTS.items()]))


def generate(*, smoke=False):
    ids, arrays = parent_population()
    selected = smoke_ids(ids, arrays) if smoke else ids
    rows = decode(selected, arrays)
    risks, cp, ends = visual(rows, arrays)
    slot, owner, line, mask = encode_routes(rows['loc'], rows['cuts'], risks, cp)
    require(np.array_equal(rows['rates'][owner][slot], rows['rates'])
            and np.array_equal(rows['loc'][owner, 5:][slot], rows['loc'][:, 5:])
            and np.array_equal(rows['p39_slots'][owner][slot], rows['p39_slots'])
            and np.array_equal(rows['p39_score'][owner][slot], rows['p39_score']),
            'P43 exact route equivalence')
    high, upper = pp.POPCOUNT[mask].sum(2).T
    require(np.all(high < ends[-1]) and np.all(upper > 0) and np.all(high > upper),
            'P43 all three W arms active across phases')
    return dict(rows, slot=slot, owner=owner, line=line, mask=mask, ends=ends, alternate=line == 7)


def evidence():
    return [run_dir(k).name for k in (SCAN.TAG, DESIGN.h.TAG)]


# The P35 receipt schema is preserved for downstream consumers.
_scope = dict(vars(structure), __name__=__name__, TAG=TAG, spec=spec, generate=generate,
              evidence=evidence, signals=DESIGN)
run = reuse(structure.run, _scope)
read = reuse(structure.read, _scope)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    prepare_cpu()
    ROOT.mkdir(exist_ok=True, parents=True)
    run(args.verify)
