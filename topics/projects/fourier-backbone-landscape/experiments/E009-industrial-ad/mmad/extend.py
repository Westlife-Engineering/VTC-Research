"""Partition the exact E001 manifest against E009's accepted subset. Run in this directory."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import data
from run import dump, lines, sha

EXTRA = ('Defect Description', 'Defect Analysis', 'Object Classification', 'Object Analysis')
ALL = data.TASKS + EXTRA
EXPECTED = dict(zip(EXTRA, (4710, 4782, 3155, 9160)))
BASE = '73fa464086e9fc39dd3840fea65d7f3b61ecf51c'


def read(path):
    return json.loads(Path(path).read_bytes())


def parent():
    cfg = read('resolved.json')
    root = Path(cfg['root'])
    with open('../results/mmad/evidence.csv') as f:
        hashes = {r['path']: r['sha256'] for r in csv.DictReader(f)}
    assert sha(root/'accepted.json') == hashes['accepted.json']
    accepted = read(root/'accepted.json')
    assert accepted['total'] == 196493
    for name, digest in accepted['locks'].items():
        if name not in ('run.py', 'verify.py'):
            assert sha(name) == digest, name
    for file, digest in accepted['sha256'].items():
        assert sha(root/'predictions'/file) == digest == hashes['predictions/'+file]
    return root, cfg


def partition(full, previous):
    old, extra = [], []
    for row in full:
        old_row = data.filter_questions(row)
        if old_row:
            old.append(old_row)
        new = [q for q in row['questions'] if q['task'] in EXTRA]
        assert new and all(q['original_task'] not in data.TASKS for q in new)
        extra.append(dict(row, questions=new))
    assert old == previous
    ids = lambda rows: [q['id'] for r in rows for q in r['questions']]
    a, b, c = map(ids, (old, extra, full))
    assert not set(a).intersection(b) and len(a)+len(b) == len(set(c)) == len(c)
    assert set(a+b) == set(c)
    return extra


def prepare(root):
    old, cfg = parent()
    src, hashes = data._protocol(data.E001_REPO)
    for name, digest in data.E001_HASHES.items():
        assert sha(data.E001_RUN/name) == digest
    full = lines(data.E001_RUN/'manifest.jsonl')
    ann = src.load_annotation(data.DATASET)
    inventory = {r['id']:r for r in lines(data.E001_RUN/'audit/image_inventory.jsonl')}
    previous = lines(old/'manifest.jsonl')
    assert data.build_rows(ann, full, inventory, data.DATASET, src)[0] == previous
    rows = partition(full, previous)
    assert len(rows) == len(set(r['id'] for r in rows)) == 8366
    assert Counter(q['task'] for r in rows for q in r['questions']) == EXPECTED
    smoke = []
    assets = {}
    for r in rows:
        for key, path, h in [('id','image','sha256'), ('reference_id','reference','reference_sha256')]:
            rel = r[key]
            assert str(data.DATASET/'images'/rel) == r[path] and inventory[rel]['sha256'] == r[h]
            assets[rel] = inventory[rel]
    for source in data.SOURCES:
        for status, required in [('normal', EXTRA[2:]), ('abnormal', EXTRA[:2])]:
            smoke.append(next(r for r in rows if r['source']==source and r['status']==status and
                              set(required) == {q['task'] for q in r['questions']}))
    for name, content in [('manifest', rows), ('smoke', smoke)]:
        data._write_immutable(root/(name+'.jsonl'), data._jsonl(content))
    cfg.update(parent=old.name, base=BASE, run_id=root.name, root=str(root),
               start_utc='2026-12-22T13:05:57Z', hard_seconds=21600, disk_gib=30,
               counts=EXPECTED, combined_counts={**cfg['counts'], **EXPECTED},
               full_sha256=data.E001_HASHES['manifest.jsonl'], parent_sha256=sha(old/'accepted.json'),
               smoke_questions=sum(len(r['questions']) for r in smoke),
               manifest_sha256=sha(root/'manifest.jsonl'), smoke_sha256=sha(root/'smoke.jsonl'))
    print('partition verified', len(rows), cfg['counts'], cfg['smoke_questions'], flush=True)
    verified = data._verify_assets(data.DATASET, assets, src)
    lock = dict(cfg=cfg, protocol=hashes, script=sha(__file__), annotation=data.ANNOTATION_SHA,
                assets=data.E001_HASHES, smoke=[r['id'] for r in smoke],
                originals=dict(Counter(q['original_task'] for r in rows for q in r['questions'])))
    dump(root/'data-lock.json', lock)
    dump(root/'data-receipt.json', dict(verified=verified, command=[sys.executable,*sys.argv],
                                      lock_sha256=sha(root/'data-lock.json')))
    dump(root/'extended.json', cfg)
    data._write_immutable(Path('extended.json'), (root/'extended.json').read_bytes())
    print(verified)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]).resolve())
