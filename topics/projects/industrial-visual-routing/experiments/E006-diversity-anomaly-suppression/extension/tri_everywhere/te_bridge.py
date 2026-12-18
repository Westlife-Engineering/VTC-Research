"""Join P33 points to the signed P29c frontiers and P29 replay labels."""

from hashlib import sha256
import sys

import numpy as np

import te_index as index
import te_extract as extract
from te_index import DS, KEYS, REF, draw, digest, hashfile, load, require, run_dir, t

sys.path.insert(0, str(index.HERE.parent / 'tri_frontier'))
import tf_individual
import tf_profile as frontier
import tf_replay
import tf_stats
import tri_replay as midpoint
import tri_stats
import route_statistics as stats

AXIS = {key: i for i, key in enumerate(KEYS)}
STATES_PER_LINE = 1 << 16  # P29 stores native joint state indices as uint16.
FREQUENCIES = draw.FIELDS
MINIMA = ('min_micro', 'min_fp', 'min_auc')
HEADLINE = ('micro_tp', 'fp', 'auc', 'ap')
FRONTIER_LABELS = 28_029
MIDPOINT_LABELS = {'first': (24, 14), 'complete': (183, 183)}


def signed_table(folder, name, receipt):
    path = folder / name
    require(path.stat().st_size == receipt['bytes'] and hashfile(path) == receipt['sha256'],
            'history table ' + str(path))
    rows = t.csv_rows(path)
    require(len(rows) == receipt['rows'], 'history table census ' + str(path))
    return rows


def catalog_frontier():
    stats_path = tf_stats.DEST / 'accepted.json'
    profile_path = frontier.DEST / 'accepted.json'
    signature = hashfile(stats_path)
    require(signature == tf_individual.ANCHOR, 'P29c accepted summary')
    report = load(stats_path)
    design, stamp = tf_replay.open_design()
    profile = load(profile_path)
    record = profile['design']
    require(design['selection'] == hashfile(profile_path) and report['stamp'] == stamp
            and report['profile'] == profile['stamp'] and report['order'] == list(REF)
            and report['draws'] == draw.REPS, 'P29c summary lineage')
    labels = frontier.table('selections', record['tables'])
    combined = frontier.table('combined', report['tables'])
    require(len(labels) == len(combined) == record['states'] == FRONTIER_LABELS,
            'P29c accepted label count')
    fields = ('cell', 'trial', 'side', 'low', 'upper', 'other', 'state', 't', 'membership', 'route')
    for label, summary in zip(labels, combined, strict=True):
        require(all(label[k] == summary[k] for k in ('case', *fields)),
                'P29c label versus combined summary ' + label['case'])
    require(len({row['case'] for row in labels}) == len(labels), 'P29c unique case IDs')
    with np.load(frontier.DEST / 'paths.npz', allow_pickle=False) as archive:
        native = {d: archive[d] for d in DS}
        minimum = {d: archive[d + '_min'] for d in DS if d != t.K}
    return labels, combined, native, minimum, report, dict(summary=signature,
        profile=hashfile(profile_path), paths=record['paths'], runs=report['sources'],
        best24='reconstructed from signed P29c draw shards, rows 1–2000')


def catalog_midpoint(stage):
    profile_path = midpoint.record(stage)
    stats_path = tri_stats.folder(stage) / 'accepted.json'
    stamp = midpoint.check(stage)
    profile = load(profile_path)
    report = load(stats_path)
    labels, _, names, aliases = midpoint.data(stage)
    summary = signed_table(midpoint.tables(stage), 'overview.csv', report['tables']['overview.csv'])
    total, expected = MIDPOINT_LABELS[stage]
    require(profile['stamp'] == stamp == report['stamp'] and report['repetitions'] == draw.REPS
            and report['channels'] == list(tri_stats.CHANNELS) and report['columns'] == len(names)
            and len(labels) == len(summary) == report['cases'] == total, 'P29 ' + stage + ' summary lineage')
    for label, overview in zip(labels, summary, strict=True):
        require(all(overview[k] == v for k, v in label.items())
                and int(overview['W_full']) == int(label['spare_iso_omit']),
                'P29 ' + stage + ' case versus overview ' + label['case'])
    take = np.flatnonzero([int(row['W_full']) for row in summary])
    require(len(take) == expected, 'P29 ' + stage + ' W_full label count')
    with np.load(midpoint.path(stage) / 'paths.npz', allow_pickle=False) as archive:
        native = {d: archive[d][take] for d in DS}
    return ([labels[i] for i in take], [summary[i] for i in take], native, take, names,
            aliases['W'][take], report, dict(summary=hashfile(stats_path), profile=hashfile(profile_path),
                paths=profile['design']['paths'], best24='signed P29 beats, excluding observed bit 0'))


def positions(labels):
    coords = []
    for row in labels:
        axis = AXIS[row['cell']]
        trial = int(row['row'])
        side = t.LABEL.index(row['side'])
        state = int(row['state'])
        require(0 <= trial < t.COUNT and row['trial'] == f'TR{trial + 1:05d}'
                and t.TRIPLES[trial] == tuple(row[k] for k in ('low', 'upper', 'other'))
                and 0 <= state < STATES_PER_LINE, 'historical point label ' + row['case'])
        coords.append((axis, trial + side * t.COUNT, state))
    return np.asarray(coords, np.int32)


def encode(loc):
    return ((loc[:, 0].astype(np.int64) * (2 * t.COUNT) + loc[:, 1])
            * STATES_PER_LINE + loc[:, 2])


def locate(loc, query):
    """Return P33 indices in queried history order, allowing repeated historical labels."""
    require(loc.ndim == 2 and loc.shape[1] == 5 and loc.dtype.kind in 'iu', 'P33 location shape')
    require(np.all((0 <= loc[:, 0]) & (loc[:, 0] < len(KEYS)))
            and np.all((0 <= loc[:, 1]) & (loc[:, 1] < 2 * t.COUNT))
            and np.all((0 <= loc[:, 2]) & (loc[:, 2] < STATES_PER_LINE)), 'P33 coordinate range')
    packed = encode(loc)
    order = None
    if np.any(packed[1:] <= packed[:-1]):
        order = np.argsort(packed)
        packed = packed[order]
    require(np.all(packed[1:] > packed[:-1]), 'duplicate P33 location')
    probes = encode(query)
    hits = np.searchsorted(packed, probes)
    require(np.all(hits < len(packed)) and np.array_equal(packed[hits], probes),
            'historical label missing from P33')
    return hits if order is None else order[hits]


def metrics(rows, fields, dtype):
    return np.asarray([[r[k] for k in fields] for r in rows], dtype=dtype)


def exact(actual, expected, description):
    require(actual.shape == expected.shape, description + ' shape')
    mismatches = np.flatnonzero(np.any(actual != expected, axis=tuple(range(1, actual.ndim))))
    require(not len(mismatches), f'{description} differs for rows {mismatches[:8].tolist()}')


def readings(actual, expected, integer_columns, description, atol):
    exact(actual[:, :integer_columns], expected[:, :integer_columns], description + ' counts')
    delta = np.abs(actual[:, integer_columns:] - expected[:, integer_columns:])
    require(np.isfinite(delta).all() and delta.max(initial=0) <= atol,
            f'{description} ranks differ by {delta.max(initial=0):.16g}')
    return float(delta.max(initial=0))


def observed(loc, take, labels, native, minimum, source):
    """Read each relevant P33 raw cell once and compare every joined observation."""
    axes = loc[take, 0]
    fields = ('joint', 'line', 'state', *extract.DROP, 'strict', *extract.READOUTS, *extract.MINIMA)
    differences = {d: 0. for d in (*DS, *extract.MINIMA)}
    for axis in np.unique(axes):
        key = KEYS[axis]
        which = np.flatnonzero(axes == axis)
        points = loc[take[which]]
        data = extract.read(key, source, fields)
        coded = data['line'].astype(np.int64) * STATES_PER_LINE + data['state']
        probes = points[:, 1].astype(np.int64) * STATES_PER_LINE + points[:, 2]
        places = np.searchsorted(coded, probes)
        require(np.all(places < len(coded)) and np.array_equal(coded[places], probes),
                'bridge versus accepted P33 coordinates ' + key)
        historical = [labels[i] for i in which]
        threshold = np.asarray([row['t'] for row in historical], np.float64)
        exact(np.searchsorted(data['joint'], threshold), points[:, 2], 'historical threshold ' + key)
        for j, flag in enumerate(extract.DROP):
            exact(data[flag][places], points[:, j + 3], 'P33 flag ' + key + ' ' + flag)
        for flag in (*extract.DROP, 'inside', 'full_U_W2', 'full_all', 'drop_all', 'drop_U_W2'):
            known = np.flatnonzero([flag in row for row in historical])
            if len(known):
                bits = data['strict'][places[known]]
                expected = np.asarray([historical[i][flag] for i in known], np.uint8)
                exact((bits & (1 << extract.engine.EXTRA.index(flag))) != 0, expected,
                      'history flag ' + key + ' ' + flag)
        for d in DS:
            actual = np.column_stack((data[d + '_counts'][places], data[d + '_rank'][places]))
            difference = readings(actual, native[d][which], 7, key + ' native ' + d, t.TOL)
            differences[d] = max(differences[d], difference)
            if d != t.K:
                field = d + '_min'
                difference = readings(data[field][places], minimum[d][which], 2, key + ' minima ' + d,
                                      frontier.ex.DUPLICATE_TOL)
                differences[field] = max(differences[field], difference)
    return differences


def read_frontier_draws(d, columns, names, report):
    """Recover signed historical win masks one registered bootstrap block at a time."""
    tag = tf_replay.tag(d)
    base = run_dir(tag)
    proof = base / 'accepted.json'
    require(hashfile(proof) == report['sources'][tag], 'P29c paired receipt ' + d)
    receipt = load(proof)
    config = stats.versioned(d, names, report['stamp'], [tf_replay.source(d)])
    require(receipt['config'] == config and receipt['run'] == base.name, 'P29c paired config ' + d)
    version = digest(config)
    pieces = stats.pieces(len(names), config['block'])
    require(set(receipt['batches']) == {str(first) for first, _ in pieces}, 'P29c shard coverage ' + d)
    fields = (4,) if d == t.K else (0, 1, 3)
    controls = None
    observed = np.empty((len(columns), len(stats.METRICS)), np.float64)
    counts = np.empty((len(columns), len(FREQUENCIES)), np.int16)
    against = np.empty((len(columns), len(REF)), np.int16)
    masks = np.empty((len(columns), draw.REPS // 8), np.uint8)
    covered = 0
    for first, stop in pieces:
        start, end = np.searchsorted(columns, [first, stop])
        if first and start == end:
            continue
        folder = base / 'batches' / f'{first:05d}'
        require(hashfile(folder / 'accepted.json') == receipt['batches'][str(first)],
                'P29c paired batch ' + d + ' ' + str(first))
        shard, _ = stats.load_part(folder, digest([version, first, stop, *names[first:stop]]), True)
        require(shard.dtype == np.float64 and shard.shape == (len(stats.METRICS), draw.DRAWS, stop - first),
                'P29c paired batch shape ' + d)
        if not first:
            controls = tuple(shard[k, :, :len(REF)].T.copy() for k in fields)
        if start != end:
            local = columns[start:end] - first
            values = tuple(shard[k][:, local].T for k in fields)
            observed[start:end] = shard[:, 0, local].T
            block = draw.compare_all(values, controls, REF)
            for out, value in zip((counts, against, masks), block, strict=True):
                out[start:end] = value
            covered += end - start
    require(covered == len(columns), 'P29c recovered draw count ' + d)
    return observed, counts, against, masks


def known_counts(rows, counts, d):
    for j, key in enumerate(FREQUENCIES[:-1]):
        expected = metrics(rows, (key,), np.int16)[:, 0] if key in rows[0] else np.full(len(rows), -1)
        exact(counts[:, j], expected, d + ' historical ' + key)


def frontier_readout(d, labels, combined, native, minimum, report):
    tag = tf_replay.source(d)
    folder = run_dir(tag)
    proof = folder / 'accepted.json'
    require(report['sources'][tag] == hashfile(proof), 'P29c raw run receipt ' + d)
    record = load(proof)
    names = record['columns']
    path = folder / 'readout.npz'
    require(record['run'] == folder.name and record['stamp'] == report['stamp']
            and record['dataset'] == d and tuple(names[:len(REF)]) == REF
            and len(names) == len(set(names)) and record['archive'] == hashfile(path), 'P29c raw binding ' + d)
    with np.load(path, allow_pickle=False) as archive:
        slots, quality = archive['slots'], archive['quality']
        require(slots.shape == (len(labels),) and archive['full'][slots].all(), 'P29c W_full slots ' + d)
        if d != t.K:
            omissions = archive['omissions'].min(1)
    panel = frontier.table('paired/' + d, report['tables'])
    require([row['arm'] for row in panel] == names and np.all(slots >= len(REF)), 'P29c signed arm order ' + d)
    selected = [panel[i] for i in slots]
    require([r['arm'] for r in selected] == [r[d + '_arm'] for r in combined], 'P29c combined arm ' + d)
    for key in (*HEADLINE, *FREQUENCIES[:-1], *MINIMA):
        if key in selected[0]:
            require(all(row[key] == item[d + '_' + key] for row, item in zip(selected, combined, strict=True)),
                    'P29c combined readout ' + d + ' ' + key)
    readings(quality[slots], native, 7, 'P29c native versus raw replay ' + d, frontier.ex.DUPLICATE_TOL)
    exact(quality, metrics(panel, tri_stats.TRAITS, np.float64), 'P29c signed raw replay ' + d)
    if d != t.K:
        readings(omissions[slots], minimum, 2, 'P29c native versus replay minima ' + d, frontier.ex.DUPLICATE_TOL)
        exact(omissions, metrics(panel, MINIMA, np.float64), 'P29c signed replay minima ' + d)
    columns, undo = np.unique(slots, return_inverse=True)
    original, counts, against, masks = read_frontier_draws(d, columns, names, report)
    readings(original, quality[columns][:, [0, 1, 2, 7, 8, 9]], 3, 'P29c draw 0 ' + d, t.TOL)
    owners = [panel[i] for i in columns]
    known_counts(owners, counts, d)
    exact(against, metrics(owners, tuple('beats_' + k for k in REF), np.int16), 'P29c opponent counts ' + d)
    return counts[undo], against[undo], masks[undo], selected


def unpack_midpoint(beats, valid, take):
    channels = tri_stats.CHANNELS
    require(beats.dtype == np.uint8 and valid.dtype == np.bool_
            and beats.shape == (*valid.shape, (draw.DRAWS + 7) // 8)
            and valid.shape[1] == len(channels), 'P29 beats schema')
    select = list(range(len(REF))) + [channels.index(k) for k in ('best21', 'best24')]
    require(valid[take][:, select].all(), 'P29 comparison validity')
    bits = np.unpackbits(beats[take][:, select], axis=2, bitorder='little')
    require(not bits[:, :, draw.DRAWS:].any() and bits[:, :, 0].all(), 'P29 observed and padding bits')
    require(np.array_equal(bits[:, -1], np.all(bits[:, :len(REF)], axis=1)), 'P29 per-draw intersection')
    return bits[:, :, 1:draw.DRAWS]


def midpoint_readout(d, stage, catalog):
    labels, combined, native, take, names, slots, report, _ = catalog
    origin, _ = midpoint.check_sources(stage, d, report['stamp'], names)
    paired = run_dir(midpoint.tag(stage, d))
    signed = report['input'][d]
    path = tri_stats.folder(stage) / (d + '.npz')
    require(signed['dataset'] == d and signed['source'] == hashfile(origin / 'accepted.json')
            and signed['paired'] == hashfile(paired / 'accepted.json')
            and signed['arrays'] == hashfile(path), 'P29 paired binding ' + stage + ' ' + d)
    rows = signed_table(midpoint.tables(stage), d + '/summary.csv', report['tables'][d + '/summary.csv'])
    selected = [rows[i] for i in take]
    require(all(summary['case'] == row['case'] and summary['arm'] == names[slot] and int(summary['full'])
                for summary, row, slot in zip(selected, labels, slots, strict=True)), 'P29 W_full alignment ' + d)
    for key in (*HEADLINE, 'AP192', 'best24', 'only_fp', *MINIMA):
        if key in selected[0]:
            require(all(row[key] == item[d + '_' + key] for row, item in zip(selected, combined, strict=True)),
                    'P29 overview readout ' + stage + ' ' + d + ' ' + key)
    quality = metrics(selected, tri_stats.TRAITS, np.float64)
    readings(quality, native[d], 7, 'P29 native versus raw replay ' + d, frontier.ex.DUPLICATE_TOL)
    with np.load(origin / 'readout.npz', allow_pickle=False) as archive:
        require(archive['full'][slots].all(), 'P29 raw full intersection ' + d)
        exact(archive['quality'][slots], quality, 'P29 signed raw replay ' + d)
        if d != t.K:
            exact(archive['omissions'][slots].min(1), metrics(selected, MINIMA, np.float64),
                  'P29 signed replay minima ' + d)
    with np.load(path, allow_pickle=False) as archive:
        bits = unpack_midpoint(archive['beats'], archive['valid'], take)
    against = bits[:, :len(REF)].sum(2, dtype=np.int16)
    counts = np.full((len(labels), len(FREQUENCIES)), -1, np.int16)
    for key in FREQUENCIES[:-1]:
        if key in selected[0]:
            counts[:, FREQUENCIES.index(key)] = metrics(selected, (key,), np.int16)[:, 0]
    for key, value in zip(('best24', 'best21', 'AP192'),
                          (bits[:, -1], bits[:, -2], bits[:, REF.index('AP192')]), strict=True):
        hits = value.sum(1, dtype=np.int16)
        exact(counts[:, FREQUENCIES.index(key)], hits, 'P29 ' + stage + ' signed bitmap ' + d + ' ' + key)
        exact(metrics(selected, ('wins_' + key,), np.int16)[:, 0], hits, 'P29 summary bitmap ' + d + ' ' + key)
    exact(against, metrics(selected, tuple('wins_' + k for k in REF), np.int16), 'P29 opponent counts ' + d)
    counts[:, -1] = against.min(1)
    return counts, against, np.packbits(bits[:, -1], axis=1), selected


def compare_readout(readout, selected, reference, title):
    counts, against, masks, _ = reference
    exact(readout['counts'][selected], counts, title + ' count')
    exact(readout['against'][selected], against, title + ' every opponent')
    exact(readout['mask'][selected], masks, title + ' best24 each draw')


def match(loc, slots, readouts):
    """Return P33-order membership flags, one row per historical label, and source receipts."""
    t.install()
    require(loc.shape == (index.TOTAL, 5) and slots.shape == (len(loc), len(DS))
            and slots.dtype.kind in 'iu' and set(readouts) == set(DS), 'P33 bridge input shape')
    _, raw_receipt = extract.check()
    p29c, combined, native, minimum, report, proof = catalog_frontier()
    stages = {stage: catalog_midpoint(stage) for stage in MIDPOINT_LABELS}
    source = {'P29c': proof, **{'P29-' + key: item[-1] for key, item in stages.items()}}
    source['P33'] = dict(extract=hashfile(extract.DEST / 'accepted.json'),
                         index=hashfile(index.LOCK), joint={d: hashfile(run_dir('everywhere-joint-' + d) /
                         'accepted.json') for d in DS})
    histories = {'P29c': p29c, **{'P29-' + key: item[0] for key, item in stages.items()}}
    labels = [row for group in histories.values() for row in group]
    query = positions(labels)
    all_hits = locate(loc, query)
    flags = {}
    rows = []
    begin = 0
    membership = np.asarray([row['membership'] for row in p29c], np.uint32)
    native_all = {d: [native[d]] for d in DS}
    minimum_all = {d: [minimum[d]] for d in DS if d != t.K}
    for scope, group in histories.items():
        end = begin + len(group)
        hits = all_hits[begin:end]
        hit = np.zeros(len(loc), bool)
        hit[hits] = True
        flags[scope] = hit
        source[scope]['labels'] = len(group)
        source[scope]['locations'] = int(hit.sum())
        if scope == 'P29c':
            for j, (kind, rule) in enumerate(frontier.LEVELS):
                mask = np.zeros(len(loc), bool)
                mask[hits[(membership & (1 << j)) != 0]] = True
                flags[f'P29c_{kind}_{rule}'] = mask
        item = [dict(scope=scope, case=label['case'], p33_index=int(pos), cell=label['cell'],
                     line=int(loc[pos, 1]), state=int(loc[pos, 2]), membership=int(label.get('membership', 0)))
                for label, pos in zip(group, hits, strict=True)]
        midpoint_evidence = stages[scope.removeprefix('P29-')] if scope != 'P29c' else None
        for j, d in enumerate(DS):
            if scope == 'P29c':
                old = frontier_readout(d, group, combined, native[d], minimum.get(d), report)
            else:
                old = midpoint_readout(d, scope.removeprefix('P29-'), midpoint_evidence)
                native_all[d].append(midpoint_evidence[2][d])
                if d != t.K:
                    minimum_all[d].append(metrics(old[-1], MINIMA, np.float64))
            registered = slots[hits, j]
            require(np.all((registered >= 0) & (registered < len(readouts[d]['counts']))), 'P33 slot range ' + d)
            compare_readout(readouts[d], registered, old, scope + ' ' + d)
            historical_counts, _, bitmap, historical_quality = old
            for row, slot, values, packed, quality in zip(item, registered, historical_counts, bitmap,
                                                          historical_quality, strict=True):
                row.update({d + '_' + key: int(value) for key, value in zip(FREQUENCIES, values, strict=True)})
                row.update({d + '_' + key: float(quality[key]) for key in HEADLINE})
                row[d + '_slot'] = int(slot)
                row[d + '_best24_sha256'] = sha256(packed.tobytes()).hexdigest()
        for row in item:
            for key in ('best24', 'best21', 'AP192'):
                row['min_' + key] = min(row[d + '_' + key] for d in DS)
        rows.extend(item)
        begin = end
    source['P33']['max_observed_difference'] = observed(loc, all_hits, labels,
        {d: np.vstack(value) for d, value in native_all.items()},
        {d: np.vstack(value) for d, value in minimum_all.items()}, raw_receipt)
    return flags, rows, source
