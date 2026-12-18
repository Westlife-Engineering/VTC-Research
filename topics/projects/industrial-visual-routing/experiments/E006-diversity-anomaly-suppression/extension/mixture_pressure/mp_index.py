"""P43 route-role score codebooks and exact P39 W score recovery."""
from argparse import ArgumentParser
import fcntl
import time

import numpy as np

import mp_positions as pos
from mp_shared import HERE, ROOT, mixture, prepare_cpu, reuse
import sp_index as original
from mp_positions import (AUTH, BACKGROUND, DS, LABELS, REF, TRIPLES, allocate, digest, draw,
                          hashfile, load, require, run_dir, s)
from sp_index import COLUMNS, NR, WIN, fold, local_paths, pp, prior

LOCK = ROOT / 'index.json'
ALTERNATE_WIN = (*WIN[:2], WIN[3], WIN[2])
ADJUST = tuple(dict.fromkeys((*original.ADJUST, (TRIPLES[7][0], WIN[3]),
                             (WIN[0], WIN[3]), (WIN[2], WIN[3]))))
FILES = ('mp_index.py', 'test_mp_index.py', 'mp_shared.py', '../structure_pressure/sp_index.py',
         *(k for k in original.FILES if k.startswith('../')))


def tag(d):
    return 'mixture-pressure-index-' + d


# The P35 mapping treats WIN[2] as the route's own B and WIN[3] as its
# alternative. Keep both named roles and phase-specific variants identical.
_scope = dict(vars(original), __name__=__name__, __file__=__file__, pos=pos, ROOT=ROOT,
              HERE=HERE, LOCK=LOCK, FILES=FILES, ADJUST=ADJUST, BACKGROUND=BACKGROUND, tag=tag)
_mapping = reuse(original.mapping, _scope)
_mapping_5 = reuse(original.mapping, dict(_scope, WIN=ALTERNATE_WIN))


def mapping(line):
    return (_mapping_5 if line == 7 else _mapping)(line)


_scope['mapping'] = mapping
library = reuse(original.library, _scope)
product = reuse(original.product, _scope)
_shared_spec = reuse(original.spec, _scope)


def spec():
    design = _shared_spec()
    design['dependencies'] = {d: hashfile(run_dir(mixture.ix.tag(d)) / 'accepted.json') for d in DS}
    design['alternate'] = {str(k): list(WIN[2:] if k != 7 else ALTERNATE_WIN[2:]) for k in BACKGROUND}
    design['equivalence'] = 'bitwise FP64 products, then each role and all 19 roles per library'
    return design


_scope['spec'] = spec
check = reuse(original.check, _scope)
_scope['check'] = check
seal = reuse(original.seal, _scope)
read_index = reuse(original.read_index, _scope)


def source(d, positions, count):
    """Open the original index and validate the P39 summary's selected slots."""
    keys = ('index', 'slots', *(f'code{i:02d}' for i in range(count)))
    record, parent = mixture.ix.read_index(d, keys)
    require(record['run'] == run_dir(mixture.ix.tag(d)).name
            and np.array_equal(parent['slots'][positions['loc'][:, 1]],
                               positions['p39_slots'][:, DS.index(d)]), 'P39 index slot alignment')
    return record, parent


def verify_w(part, decoded, book, expected, source_book, category):
    """Prove exact FP64 identity of selected W columns and all reference columns."""
    cols = np.arange(len(part.seq))
    for first, stop in mixture.blocks(len(decoded), 1024):
        actual = part.values[cols, book[decoded[first:stop]]]
        old = part.values[cols, source_book[expected[first:stop]]]
        require(np.array_equal(actual.view(np.uint64), old.view(np.uint64)),
                'P39 W and reference raw score identity ' + category)


def score_groups(index):
    """Group paths by all products within each role, then by all roles together."""
    by_role = index[:, len(REF):].reshape(len(index), -1, NR)
    score = np.column_stack([mixture.ix.reduce_columns(by_role[:, :, j])[1] for j in range(NR)])
    owner, slot = mixture.ix.reduce_columns(score.T)
    return score, owner, slot


def build(d, verify):
    start = time.monotonic()
    stamp = check()
    paths, x = pos.read(('owner', 'line', 'ends', 'mask', 'loc', 'p39_slots'))
    cal, test, _, parts = library(d)
    old, parent = source(d, x, len(parts))
    categories = [part.category for part in parts]
    require((old['cal'], old['test'], old['categories']) == (cal.sha256, test.sha256, categories),
            'P43 P39 cohort order and original controls')
    folder = run_dir(tag(d)) if verify else allocate(
        tag(d), [paths['run'], old['run'], run_dir(s.NORMAL).name], stamp=stamp, dataset=d)
    n = paths['paths']
    ds = DS.index(d)
    cut = 2 * ds
    offset = 0 if cut == 0 else int(x['ends'][cut - 1])
    require(len(cal.samples) == x['ends'][cut] - offset
            and len(test.samples) == x['ends'][cut + 1] - x['ends'][cut], 'P43 local offsets')
    original_position = x['loc'][x['owner'], 1]
    index = np.empty((len(parts), len(REF) + n * NR), np.uint32)
    sizes, actions, hashes = [], [], {}
    for k, part in enumerate(parts):
        refs, result, table, actions_seen = product(part, x, offset)
        index[k, :len(REF)] = refs
        index[k, len(REF):] = result.ravel()
        key = f'code{k:02d}'
        parent_index = parent['index'][k]
        verify_w(part, np.r_[refs, result[:, 0]], table,
                 np.r_[parent_index[:len(REF)], parent_index[len(REF) + original_position]],
                 parent[key], d + ' ' + part.category)
        hashes[key] = s.rs.stable_array(folder / (key + '.npy'), table, verify)
        sizes.append(len(table))
        actions.append(actions_seen)
        part.table.clear()
        print('product', d, part.category, actions_seen, len(table), round(time.monotonic() - start, 1), flush=True)
    score, owner, slot = score_groups(index)
    parent_slot = x['p39_slots'][x['owner'], ds]
    w_owner, _ = mixture.ix.reduce_columns(parent_slot[None, :])
    require(np.array_equal(score[:, 0], mixture.ix.reduce_columns(parent_slot[None, :])[1])
            and len(w_owner) == len(np.unique(score[:, 0])), 'P43 W library partition matches P39')
    for name, value in dict(index=index, score=score, owners=owner, slots=slot).items():
        hashes[name] = s.rs.stable_array(folder / (name + '.npy'), value, verify)
    record = dict(stamp=stamp, run=folder.name, config=hashfile(folder / 'config.json'), dataset=d,
                  cal=cal.sha256, test=test.sha256, categories=categories, paths=n, roles=list(LABELS),
                  shapes=sizes, actions=actions, unique=len(owner), files=hashes)
    require(stamp == check(), 'P43 index source changed')
    s.rs.fixed(folder / 'accepted.json', record, verify)
    print('accepted', d, verify, sum(sizes), len(owner), round(time.monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('seal', *DS))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    prepare_cpu()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'seal':
            seal(args.verify)
        else:
            build(args.action, args.verify)
