"""Index the five historical arms, keeping the original files read-only.

Only archived E005 outcomes are opened here. A new test inference always requires
an E006 calibration seal and never looks up a historical score to choose an arm.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sqlite3
import time
import zlib

import evaluate
from common6 import (DS, ENGINE, H5, HISTORY, REV, allocate, cohort, csv_rows, digest, encode,
                     hashfile, keyset, load, p, plan_check, previous, put, require, run_dir,
                     verify_entry)


def tag_for(ds, phase):
    return 'dev' if phase in ('dev', 'smoke') else f'{phase}-{ds}'


def filtered(phase):
    return {(m + '@4' if phase == 'dev' and m in ('ST', 'DY') else m):
            (m, 4. if m in ('ST', 'DY') else 0.) for m in HISTORY}


def read_block(f, phase, labels, sample, bank, fp, ds):
    common = None
    bundle = {}
    for label, (method, weight) in labels.items():
        row = json.loads(next(f))
        require(row['id'] == sample['id'] and row['arm'] == label
                and (row['method'], row['lam']) == (method, weight), 'historical row order')
        if label not in filtered(phase):
            continue
        require(filtered(phase)[label] == (method, weight), 'wrong weight')
        require(row['phase'] == phase == row['split'] == sample['split']
                and row['source'] == ds == sample['source']
                and row['group_id'] == sample['group_id']
                and row['category'] == sample['category']
                and row['image'] == sample['sha256'] and row['gold'] == sample['gold']
                and row['bank_hash'] == bank['bank_hash']
                and row['model_revision'] == REV and row['protocol'] == fp
                and row['scale'] == '7B', 'unmatched historical record')
        k = 576 if method == 'D' else 192
        require((row['n'], row['k']) == (576, k), 'wrong old budget')
        verify_entry(row, k)
        mapping = row['mapping']
        if common is None:
            common = mapping
            require(mapping['grid'] == [[1, 48, 48]] and len(mapping['input_ids']) == 613
                    and mapping['original'] == sample['size'] == mapping['canvas']
                    and mapping['pad'] == [0, 0] and mapping['crop'] == [0, 0] + sample['size']
                    and mapping['position_hash'] == row['position_hash']
                    and all(len(mapping[x]) == 64 for x in ('input_hash', 'visual_hash')),
                    'wrong historical preprocessing')
        require(mapping == common, 'different inputs across arms')
        bundle[method] = {key: row[key] for key in (
            'selected', 'selection_order', 'position_hash', 'generated_ids', 'nt', 'stop',
            'first_id', 'raw', 'yes', 'no', 's', 'layer_lengths', 'kv_shape', 'kv_bytes')
            if key in row}
        if method == 'AN':
            a0 = row['anomaly']
            require(len(a0) == 576 and all(0 <= v <= 2 for v in a0)
                    and sorted(range(576), key=lambda i: -a0[i])[:192] == row['selection_order'],
                    'wrong AN ordering')
        if method in ('ST', 'DY'):
            require(a0 == row['anomaly'], 'wrong historical anomaly map')
    require(tuple(bundle) == HISTORY, 'five required arms')
    return dict(mapping=common, arms=bundle, a0=a0, bank=bank['bank_hash'])


def stage(ds, phase, banks, out):
    tag = tag_for(ds, phase)
    src = previous(tag)
    report_path = src / 'result.json'
    report = load(report_path)
    old = load(p.HERE/'results/runs'/f'{src.name}.json')
    freeze = previous('dev')/'result.json' if phase != 'dev' else None
    labels = p.arms(phase, freeze)
    expected = p.identity(ds, phase, freeze)
    cut_hash = (p.check_cuts(ds, freeze, previous(tag_for(ds, 'cal'))/'result.json')
                if phase == 'test' else None)
    refs, query = cohort(ds, phase)
    require(report['protocol'] == expected and report['calibration_sha256'] == cut_hash
            and old['status'] == 'passed' and old['acceptance']['tag'] == tag
            and old['acceptance']['result_sha256'] == hashfile(report_path)
            and report['labels'] == json.loads(encode(labels))
            and report['images'] == len(query), 'misidentified historical report')
    require(hashfile(previous('dev')/'result.json') == hashfile(p.HERE/'results/freeze.json'),
            'historical freeze')
    scores = {}
    parts = len(report['shards'])
    seen = set()
    by_id = {s['id']: s for s in query}
    raw_bytes = 0
    for name, h in sorted(report['shards'].items()):
        path = src / 'shards' / name
        receipt = load(Path(str(path)+'.done.json'))
        part = receipt['part']
        require(part not in seen and 0 <= part < parts and receipt['parts'] == parts
                and receipt['dataset'] == ds and receipt['phase'] == phase
                and receipt['bytes'] == path.stat().st_size and receipt['sha256'] == h == hashfile(path)
                and receipt['calibration_sha256'] == cut_hash and receipt['protocol'] == expected
                and receipt['backend'] == 'sdpa' and receipt['seed'] == 42 and receipt['batch'] == 1
                and receipt['dtype'] == 'bfloat16' and receipt['engine'] == ENGINE
                and receipt['model_revision'] == REV, 'bad E005 shard or runtime')
        seen.add(part)
        raw_bytes += path.stat().st_size
        for cat, bank in receipt['banks'].items():
            require(bank['bank_hash'] == report['banks'][cat]
                    and bank['shape'] == [576*len(refs[cat]), 3584] and bank['dtype'] == 'torch.bfloat16'
                    and [(s['id'], s['group_id'], s['image']) for s in bank['references']]
                    == [(s['id'], s['group_id'], s['sha256']) for s in refs[cat]]
                    and banks.setdefault(ds+'/'+cat, bank) == bank, 'historical bank drift')
        shard = [s for s in query if int(p.rank(s)[0], 16) % parts == part]
        require(len(shard)*len(labels) == receipt['count'], 'historical shard size')
        with gzip.open(path, 'rb') as f:
            for offset, s in enumerate(shard):
                b = read_block(f, phase, labels, s, receipt['banks'][s['category']], expected, ds)
                b.update(run=src.name, shard=name, first_line=offset*len(labels)+1,
                         source=ds, split=phase, id=s['id'])
                require(s['id'] not in scores, 'duplicate historical key')
                scores[s['id']] = {a: item['s'] for a, item in b['arms'].items()}
                out.execute('INSERT INTO history VALUES (?,?,?,?)',
                            (ds, phase, s['id'], zlib.compress(encode(b), 1)))
            require(f.readline() == b'', 'trailing record')
        out.commit()
    require(scores.keys() == by_id.keys(), 'historical query set')
    info = dict(parent=src.name, raw_bytes=raw_bytes, report_sha=hashfile(report_path),
                shards=report['shards'], rows=5*len(query), images=len(query),
                inputs=keyset(query), protocol=expected, thresholds_sha=cut_hash,
                selected_arms=filtered(phase))
    if phase == 'cal':
        cuts = evaluate.calibrate(by_id, scores)
        require(all(cut == report['cuts'][cat][arm]
                    for cat, group in cuts.items() for arm, cut in group.items()),
                'old cuts differ')
        info['cuts_verified'] = len(cuts)*5
    if phase == 'test':
        cuts = load(previous(tag_for(ds, 'cal'))/'result.json')['cuts']
        metrics = evaluate.summarize(by_id, scores, cuts)['metrics']
        check = {}
        for row in csv_rows(p.HERE/'results/quality.csv'):
            a = row['arm']
            if row['dataset'] != ds or a not in HISTORY:
                continue
            counts = Counter()
            for product in metrics[a]['categories'].values():
                counts.update({k: product[k] for k in ('normal', 'positive', 'micro', 'tp', 'fp', 'micro_tp')})
            require(all(counts[k] == int(row[k]) for k in counts)
                    and metrics[a]['auroc'] == float(row['auroc'])
                    and metrics[a]['categories'] == report['metrics'][a]['categories'],
                    'historical quality table')
            check[a] = counts
        require(len(check) == 5, 'old table missing arms')
        info['integer_checks'] = check
    return info


def make_index():
    stages = [('KSDD2', 'dev')] + [(ds, phase) for phase in ('cal', 'test') for ds in DS]
    base = plan_check()
    folder = allocate('history', [run_dir('preflight').name] +
                      [previous(tag_for(*k)).name for k in stages], base=base, scope='archive-only')
    dest = folder / f'attempt-{len(list(folder.glob("attempt-*")))+1:03d}'
    dest.mkdir()
    print('index', dest, flush=True)
    stamp = time.time()
    database = dest / 'history.sqlite'
    banks, stages_out = {}, {}
    with sqlite3.connect(database) as conn:
        conn.execute('CREATE TABLE history (source TEXT, split TEXT, id TEXT, payload BLOB, '
                     'PRIMARY KEY (source,split,id)) WITHOUT ROWID')
        for ds, phase in stages:
            info = stage(ds, phase, banks, conn)
            stages_out[tag_for(ds, phase)] = info
            print(ds, phase, info['rows'], 'rows', time.time()-stamp, flush=True)
        require(conn.execute('PRAGMA integrity_check').fetchone() == ('ok',), 'history database')
        require(conn.execute('SELECT count(*) FROM history').fetchone() == (17030,), 'history count')
    conn.close()
    require(len(banks) == 28 and sum(len(b['references']) for b in banks.values()) == 876,
            'incomplete history banks')
    database.chmod(0o400)
    put(dest/'banks.json', banks)
    info = dict(base=base, start=stamp, end=time.time(), index_sha=hashfile(database),
                banks_sha=hashfile(dest/'banks.json'), stages=stages_out, script=hashfile(__file__),
                rows=sum(s['rows'] for s in stages_out.values()), path=dest.name)
    require(info['rows'] == 85150, 'old arm count')
    put(folder/'accepted.json', info, pretty=True)
    print('archive accepted', folder.name, info['rows'], info['index_sha'], flush=True)


class Archive:
    def __init__(self, validate=False):
        folder = run_dir('history')
        self.audit = load(folder/'accepted.json')
        self.path = folder / self.audit['path']
        db = self.path/'history.sqlite'
        if validate:
            require(hashfile(db) == self.audit['index_sha'], 'archive index hash')
        require(hashfile(self.path/'banks.json') == self.audit['banks_sha'], 'archive banks hash')
        self.banks = load(self.path/'banks.json')
        self.conn = sqlite3.connect(f'file:{db}?mode=ro&immutable=1', uri=True)

    def get(self, s):
        key = (s['source'], s['split'], s['id'])
        data, = self.conn.execute('SELECT payload FROM history WHERE source=? AND split=? AND id=?',
                                  key).fetchone()
        prev = json.loads(zlib.decompress(data))
        require(tuple(prev[k] for k in ('source','split','id')) == key, 'bad join')
        return prev


if __name__ == '__main__':
    make_index()

