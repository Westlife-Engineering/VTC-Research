"""Rejoin two disjoint accepted prediction streams, preserving IDs and original bytes."""
from contextlib import ExitStack
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import data
from extend import ALL, parent, partition, read
from run import dump, lines, sha

CFG7 = read('extended.json')
ROOT = Path(CFG7['root'])
FULL = ROOT/'combined'
OUT = Path('../results/mmad7')
AVERAGE = 'MMAD seven-task mean'
COLUMNS = ('detection_pct', 'classification_pct', 'localization_pct', 'description_pct',
           'defect_analysis_pct', 'object_classification_pct', 'object_analysis_pct', 'seven_task_mean_pct')
SLOTS = dict(zip(data.SOURCES, (
    (465, 1226, 1205, 1193, 1213, 1205, 465, 1364),
    (573, 992, 982, 982, 974, 954, 544, 1623),
    (943, 1198, 1190, 1197, 1190, 1163, 935, 2806),
    (1269, 1631, 1311, 1506, 1333, 1460, 1211, 3367))))
IMAGES = dict(zip(data.SOURCES, (1691, 1566, 2141, 2968)))


def join_arm(arm, budget, inputs, out, cohort):
    seen = set()
    counts = Counter()
    for row in cohort:
        fingerprint = None
        for q in row['questions']:
            part = 0 if q['task'] in data.TASKS else 1
            run_id, stream = inputs[part]
            line = next(stream)
            pred = json.loads(line)
            assert pred['id'] == q['id'] and pred['image_id']==row['id'] and q['id'] not in seen
            assert pred['run_id']==run_id and pred['arm']==arm and pred['rows']==budget
            assert pred['status']=='ok' and pred['parsed']==data.parse(pred['raw_response'], q['options'])
            current = tuple(pred[k] for k in ('pixels','selected','visual_hashes'))
            assert fingerprint is None or current==fingerprint, (arm, q['id'])
            fingerprint = current
            counts[run_id] += 1
            seen.add(q['id'])
            out.write(line)
    assert all(not stream.read(1) for _,stream in inputs)
    return counts


def merge():
    old, cfg = parent()
    assert CFG7['parent']==old.name and sha(old/'accepted.json')==CFG7['parent_sha256']
    assert sha(ROOT/'extended.json')==sha('extended.json')
    assert all(cfg[k]==CFG7[k] for k in cfg if k not in
               {'base','root','run_id','manifest_sha256','smoke_sha256','counts'})
    path = data.E001_RUN/'manifest.jsonl'
    assert sha(path)==CFG7['full_sha256']
    full = lines(path)
    assert partition(full,lines(old/'manifest.jsonl')) == lines(ROOT/'manifest.jsonl')
    target = FULL/'predictions'
    target.mkdir(parents=True)
    (FULL/'manifest.jsonl').write_bytes(path.read_bytes())
    receipts = [read(p/'accepted.json') for p in (old,ROOT)]
    report = {}
    for arm, budget in cfg['visual_rows'].items():
        name = arm+'.jsonl'
        with ExitStack() as stack, (target/name).open('xb') as out:
            inputs = []
            for root, receipt in zip((old,ROOT),receipts):
                source = root/'predictions'/name
                assert sha(source)==receipt['sha256'][name]
                inputs.append((root.name, stack.enter_context(source.open('rb'))))
            counts = join_arm(arm, budget, inputs, out, full)
            assert counts == {old.name:17863, ROOT.name:21807}
        report[name] = sha(target/name)
    dump(FULL/'accepted.json', dict(sha256=report, counts=counts, images=len(full), arms=len(report),
                                  requests=11*sum(counts.values()), manifest_sha256=sha(path),
                                  parents={p.name:sha(p/'accepted.json') for p in (old,ROOT)}))


def manifest():
    import stats
    return stats.load_manifest(FULL/'manifest.jsonl', tasks=ALL, slots_by_source=SLOTS,
                               image_counts_by_source=IMAGES)


def reduce():
    import stats
    cohort = manifest()
    pred = stats.load_predictions(cohort, FULL/'predictions')
    contrasts = (*stats.CONTRASTS,
                 *(('C-Z', 'C-'+m, 'Z-'+m) for m in 'FDS'),
                 *(('F vs '+m, z+'-F', z+'-'+m) for m in 'DS' for z in 'ZOC'))
    tables = stats.score_tables(cohort, pred, contrasts=contrasts, average=AVERAGE, columns=COLUMNS)
    assert len(tables['paired_comparison'])==2000 and len(tables['task_results'])==880
    assert all(r['valid_resamples']==2000 for k in ('paired_comparison','task_results') for r in tables[k])
    with open('../results/mmad/task_results.csv') as f:
        original = {(r['source'],r['arm'],r['parser'],r['task']):r for r in csv.DictReader(f)}
    matched = 0
    for r in tables['task_results']:
        if r['task'] in data.TASKS:
            prev = original[r['source'],r['arm'],r['parser'],r['task']]
            assert all(int(prev[k])==r[k] for k in ('correct','invalid','n'))
            assert abs(float(prev['estimate'])-r['estimate']) < 1e-10
            matched += 1
    assert matched==330
    stats.write_csvs(OUT, tables)
    stats.write_json(FULL/'coverage.json', dict(arms=pred.coverage, previous_scores_checked=matched))


def audit():
    import audit as auditor
    result = auditor.inspect(CFG7, FULL, OUT, tasks=ALL, average=AVERAGE, expected=(436370,2000,880))
    dump(FULL/'independent-audit.json', result)
    print(result)


def initial():
    """Alternative anchored parse, for sensitivity only. Compare all original answers."""
    import numpy as np
    import stats
    m=manifest()
    p=stats.load_predictions(m,FULL/'predictions')
    seen=Counter()
    match={(x['arm'],x['id']):x for x in read(ROOT/'multiple.json')}
    new=p.correct.copy()
    for i,a in enumerate(stats.ARM_NAMES):
        for j,(q,r) in enumerate(zip(m.questions, stats.jsonl(FULL/'predictions'/(a+'.jsonl')),strict=True)):
            first=r['raw_response'].strip()[0]
            assert q['id']==r['id'] and first in stats.option_letters(q['options'])
            new[j,0,i]=first==q['answer']
            if first!=r['parsed']:
                assert match[a,q['id']]['initial']==first
                seen[a,q['task']]+=1
    assert sum(seen.values())==read(ROOT/'comparison.json')['initial_different']
    points=lambda y:stats.bootstrap_points(m,y,repetitions=0)[0,0,:,0,:]
    ref=points(p)
    alt=points(stats.Predictions(new,p.invalid,p.coverage))
    rows=[]
    for i,arm in enumerate(stats.ARM_NAMES):
        for j,task in enumerate((*ALL,AVERAGE)):
            take=np.asarray([task==AVERAGE or q['task']==task for q in m.questions])
            prev,now=p.correct[take,0,i],new[take,0,i]
            rows.append(dict(arm=arm,task=task,official_pct=ref[j,i],initial_pct=alt[j,i],
                        delta_pp=alt[j,i]-ref[j,i],wrong_to_right=int((now & ~prev).sum()),
                        right_to_wrong=int((prev & ~now).sum()),
                        changed_letters=seen[arm,task] if task!=AVERAGE else sum(seen[arm,t] for t in ALL)))
    stats.write_csvs(OUT,{'initial_sensitivity':rows})


if __name__ == '__main__':
    dict(merge=merge, stats=reduce, audit=audit, initial=initial)[sys.argv[1]]()
