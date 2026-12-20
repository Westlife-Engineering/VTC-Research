"""Direct paired accuracy against the preselected resolution, retaining two change directions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ivt.spec import put, sha
from real_eval import timed_quality as tq
from real_eval.paired import Reading, paired_transition, roster
from timed_tables import (calibration, load_timed, pinned, quality_set, quality_slices, render, require,
                          resize_timing, retests, slots)


CALIBRATION = 'eb660d48aa8cb7a183412a60aad385328565a39b2aba34bd53ac0eda6513bcb9'
COHORT = '23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256'
QUALITY = 'ff0202086556f14bb093f46c006b1edef1d478eb0c66493e2993a48258af9f61'
HERE = Path(__file__).resolve().parent


def compare(questions, before, after, expected, anchors=None):
    require(before.keys() == after.keys() == expected and expected, 'Unequal candidate and resize coverage')
    measures = dict(quality_slices(tq.quality_summary(before, after, questions)))
    if anchors is not None:
        reference, target = anchors
        require(reference.keys() == target.keys() == measures.keys(), 'Incomplete timed cross-reference')
    for key, entry in measures.items():
        left, right = entry['full'], entry['candidate']
        if anchors is not None:
            require(left == reference[key]['candidate'] and right == target[key]['candidate'],
                    'Replayed quality not equal to published accuracy')
        yield report(key, entry['paired'], left['invalid'], right['invalid'])
    for side in ('all', 'visible', 'normal'):
        ids = sorted(q for q in expected if questions[q].kind == 'binary' and
                     (side == 'all' or questions[q].visibility == side))
        if ids:
            m = paired_transition(ids, questions, lambda q: before[q].period == questions[q].truth,
                                  lambda q: after[q].period == questions[q].truth)
            yield report(('binary',side,'period'), m,
                         *(sum(readings[q].period is None for q in ids) for readings in (before,after)))


def report(key, row, resize_invalid, candidate_invalid):
    require(row['wrong_to_right'] - row['right_to_wrong'] == row['after'] - row['before'] == row['net']
            and row['n'] == sum(row[k] for k in ('wrong_to_right','right_to_wrong','both_wrong','both_right')),
            'Inconsistent resize transition')
    return dict(task=key[0], visibility=key[1], rule=key[2], resize_invalid=resize_invalid,
                candidate_invalid=candidate_invalid, **row)


def original(answers, arm, projection, expected, threshold):
    return {qid: Reading.from_row(answers[qid, 'original', 672, arm, projection], threshold) for qid in expected}


def evaluate(args):
    cohort = tq.Cohort()
    questions, _, scopes = roster(cohort)
    design = scopes['design']
    timed = [stimulus.question_id for s in range(tq.SHARDS)
             for stimulus in tq.requests(cohort,'main',s,'forward')[0]]
    measured = set(timed)
    require(cohort.sha == COHORT and len(design) == 566 and len(timed) == len(measured) == 142
            and measured < design and len({questions[q].piece for q in measured}) == 48,
            'Unexpected design or timing roster')
    choices, plan = calibration(HERE/'results/real-time/cal/summary.json', CALIBRATION, COHORT)
    require(sha(args.provenance) == QUALITY, 'Design quality provenance changed')
    answers, evidence = tq.load_quality([args.run_list], args.provenance, args.calibration, cohort)
    threshold = evidence['threshold']
    inputs = dict(calibration=plan, quality=QUALITY, list_sha256=sha(args.run_list),
                  threshold_sha256=sha(args.calibration), threshold=threshold)
    tables = defaultdict(list)
    stream = args.timescore is not None
    require(stream == bool(args.timed) == bool(args.publication), 'Supply all three timing receipts together')
    if stream:
        m, entries, timing = load_timed(*args.timed)
        ts = Path(args.timescore[0]), args.timescore[1]
        require(m['cohort_sha256'] == COHORT and m['scope'] == 'main' and m['edge'] == 672
                and m['analysis_sha256'] == sha(Path(tq.__file__))
                and json.loads(pinned(*args.timed))['quality_source'] == json.loads(json.dumps(evidence))
                and set(timing) == {ts[1]}, 'Wrong timed-quality receipt')
        public, matches, source = retests(*args.publication, COHORT, timing)
        groups, accepted, _, _, _ = tq.load_timing([ts], cohort, 'main', 672)
        inputs.update(timescore=ts[1], timed=args.timed[1], publication=source)
        cache = {}

        def read(key):
            if key not in cache:
                group, fingerprint = groups[key]
                require(fingerprint == ts[1] and group['complete'], 'Incomplete timing configuration')
                raw = tq.group_pairs(group, accepted, slots('main'))
                readings = tq.reading_maps(raw, threshold, cohort)
                cache[key] = {lane: roles['candidate'] for lane, roles in readings.items()}
            return cache[key]

    for key, choice in sorted(choices.items()):
        target, projection = key
        resize = choice['resize']
        reference = resize, projection
        context = dict(candidate=target, projection=projection, resize=resize)
        # The released 1024 x 1024 images are square. Scale 1 uses the native 672 square Full path in design.
        anchor = 'full' if resize == 'resize-1' else resize
        sources = {arm:original(answers,arm,projection,design,threshold) for arm in (target,anchor)}
        if not stream:
            for sample, ids in (('design', design), ('timed-roster', measured)):
                left, right = ({q:sources[a][q] for q in ids} for a in (anchor,target))
                for row in compare(questions, left, right, ids):
                    tables['quality'].append(dict(**context, sample=sample, design_reference=anchor, **row))
            continue
        info = resize_timing(context | choice, entries[key], entries[reference], timing, public[key], matches)
        status = info['timing_status']
        require(status in ('equal-time', 'different-time', 'cross-card-retest', 'different-timing-schedule'),
                'Retest status not verified')
        for lane in tq.DIRECTIONS:
            check = [dict(quality_slices(quality_set(entries[k],lane))) for k in (reference,key)]
            for row in compare(questions,read(reference)[lane],read(key)[lane],measured,check):
                tables['quality'].append(dict(**context, sample=lane, timing_status=status,
                                              resize_over_target=info['resize_over_target'], **row))
        independent = all(entries[k]['status'] == 'paired-coverage-complete' for k in (key,reference))
        if independent:
            require(entries[reference]['quality_run_arm'] == anchor, 'Unexpected scale-one mapping')
            check = [dict(quality_slices(quality_set(entries[k],'independent'))) for k in (reference,key)]
            left, right = ({q:sources[a][q] for q in measured} for a in (anchor,target))
            list(compare(questions,left,right,measured,check))
        tables['alignment'].append(dict(**context, timing_status=status, resize_over_target=info['resize_over_target'],
                                        both_independent_sources_verified=independent))
    require(len(tables['quality']) == 32*2*18, 'Missing direct quality comparisons')
    return tables, inputs


def publish(args):
    require(__debug__ and not args.output.exists(), 'Assertions and a new output directory required')
    data, inputs = evaluate(args)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp)/'publication'
        out.mkdir()
        proof = dict(schema='e001-resize-pairs-v1', cohort=COHORT, provenance='local-measurement',
                     scope='timing' if args.timescore else 'independent', formal_acceptance='undetermined',
                     sources=inputs, tables={name:render(data,out,name) for name in data},
                     code={str(Path(f).relative_to(HERE)):sha(Path(f)) for f in
                           (__file__, tq.__file__, HERE/'timed_tables.py', HERE/'real_eval/paired.py')})
        put(out/'summary.json', proof)
        out.rename(args.output)
    print(sha(args.output/'summary.json'), proof['scope'], {k:len(v) for k,v in data.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run-list','provenance','calibration','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('timescore','timed','publication'):
        parser.add_argument('--'+name, nargs=2, metavar=('FILE','SHA256'))
    publish(parser.parse_args())
