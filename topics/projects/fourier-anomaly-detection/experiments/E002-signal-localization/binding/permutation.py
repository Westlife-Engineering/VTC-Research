"""Reference-specific outer-ring assignments and cyclic controls. See PERMUTATION.md."""
from __future__ import annotations

import torch

from explore import context as ctx
from signalops.spectral import Spectral


# Keep the original precomputed bank layout and costs, including the unused C field.
prepare = ctx.prepare
FIELDS = ctx.FIELDS
DISTANCES = ('T', 'Z', 'R', 'TZ', 'TR')


def _specs():
    specs = {}
    for k in (4, 16):
        prefix = f'K{k}ctx'
        variants = ('T', 'F', 'Rand')
        names = [prefix + mode + v for mode in ('Same', 'Ring') for v in variants]
        for name in names:
            spec = ctx.SPECS[name]
            specs[name] = dict(k=k, setup=spec['setup'].copy(),
                               controls=[m for m in spec['controls'] if m in names])
        for s in range(1, k):
            for v in variants:
                ring = prefix + 'Ring' + v
                name = f'K{k}perm{v}{s:02d}'
                setup = dict(
                    specs[ring]['setup'], version='binding_v1', method=f'Perm{v}{s:02d}',
                    parent=ring, shift=s, correspondence='cyclic_outer_ring',
                    pairing='reference i reads the center selected for (i + shift) mod n',
                    holdout='remove held group first, preserve order, shift modulo remaining n')
                specs[name] = dict(k=k, controls=[ring, prefix + 'Same' + v], setup=setup)
    return specs


SPECS = _specs()


def _distances(q, bank, index, fields):
    """Use context's per-field RMS and the original order of addition before pooling."""
    keys = set(''.join(fields))
    d = {key: ctx._distance(q[key], bank[key], index) for key in sorted(keys)}
    for pair in ('TZ', 'TR'):
        if pair in fields:
            d[pair] = d['T'] + d[pair[1]]
    return d


def _comparisons(bound, permuted, changed):
    """One count for every window × reference pair, before pooling or spatial fill."""
    other = torch.stack([permuted[key] for key in DISTANCES])
    counts = torch.stack([(bound < other).flatten(1).sum(1),
                          (bound == other).flatten(1).sum(1),
                          (bound > other).flatten(1).sum(1)], dim=1)
    return torch.cat([changed.sum().reshape(1), counts.flatten()])


def _report(diag, index, count, source, comparisons):
    # Keep all reductions on the tensor device until all requested shifts are complete.
    ring = torch.stack([(index != source).sum(), (count == 0).sum(), count.sum(dtype=torch.long)])
    nonzero, empty, cells, *values = torch.cat([ring, *comparisons.values()]).tolist()
    pairs = index.numel()
    diag.update(ring_pairs=pairs, ring_nonzero=nonzero, ring_empty_windows=empty,
                ring_valid_cells=cells)
    it = iter(values)
    for s in comparisons:
        row = dict(shift=s, effective_shift=s % len(index), pairs=pairs, changed=next(it))
        for key in DISTANCES:
            win, tie, loss = next(it), next(it), next(it)
            if win + tie + loss != pairs or win + loss > row['changed']:
                raise ValueError('Invalid center distances or permutation counts')
            row[key] = dict(win=win, tie=tie, loss=loss)
        diag['shifts'][f'{s:02d}'] = row


@torch.no_grad()
def compute(names: list[str], query: Spectral, refs: list[tuple[torch.Tensor, ...]], *, audit=True):
    """After any holdout, share the original search and independently pool each requested shift."""
    if not names or len(set(names)) != len(names) or any(m not in SPECS for m in names):
        raise ValueError('Expected a non-empty set of distinct registered method names')
    k, n = SPECS[names[0]]['k'], len(refs)
    if any(SPECS[m]['k'] != k for m in names) or n not in {1, k-1, k}:
        raise ValueError('Expected one bank size and K, K-1 or one reference')
    shape = tuple(query.rgb.shape[-2:])
    if any(len(row) != len(FIELDS) or any(t.device != query.rgb.device or t.dtype != torch.float32
                                         for t in row) for row in refs):
        raise ValueError('Reference features must be FP32 tensors on the query device')
    if audit and any(tuple(hw) != shape for hw in torch.stack([row[0] for row in refs]).tolist()):
        raise ValueError('Map reference RGB to the query size before prepare()')

    # None is the original location, 0 the original binding. Positive keys are nominal
    # shifts, including the last one that reduces to the identity on a leave-one-out bank.
    groups = {}
    for name in names:
        setup = SPECS[name]['setup']
        s = None if setup['correspondence'] == 'zero' else setup.get('shift', 0)
        groups.setdefault(s, {})[name] = setup['fields']
    shifts = sorted(s for s in groups if s)
    compare = audit and bool(shifts)
    need = set(''.join(field for group in groups.values() for field in group.values()))
    if compare:
        need.update('TZR')
    if 0 in groups or shifts:
        need.add('cells')
    q = ctx._features(query, need)
    bank = {key: torch.stack([row[i] for row in refs])
            for i, key in enumerate(FIELDS) if key in need}
    maps = {}
    diag = dict(references=n, nominal_k=k, windows=q['T'].numel())
    if audit:
        diag['shifts'] = {}

    def emit(s, index):
        group = groups.get(s, {})
        fields = DISTANCES if compare and s is not None else set(group.values())
        distances = _distances(q, bank, index, fields)
        for name, field in group.items():
            score = ctx._score(distances[field])
            maps[name] = query.fill(score, ctx.WINDOW).contiguous()
        return distances

    if None in groups:
        emit(None, None)
    if 'cells' in need:
        index, count, source = ctx._match(q['cells'], bank['cells'], shape)
        if 0 in groups or compare:
            aligned = emit(0, index)
            if compare:
                bound = torch.stack([aligned[key] for key in DISTANCES])
            del aligned
        comparisons = {}
        for s in shifts:
            # Rotate indices only. The target bank row i and the query window never move.
            where = index.roll(-(s % n), dims=0)
            permuted = emit(s, where)
            if compare:
                comparisons[s] = _comparisons(bound, permuted, index != where)
            del permuted
        if audit:
            _report(diag, index, count, source, comparisons)
    return {name: maps[name] for name in names}, diag
