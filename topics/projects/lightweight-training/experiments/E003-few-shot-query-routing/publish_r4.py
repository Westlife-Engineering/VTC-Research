"""Bridge the CPU R4 reachability diagnostic to exact held-fixed dev1 GPU selections."""
import argparse
import shutil
from pathlib import Path

import engine as e
import quality
from run_record import store


def compare(records, layouts):
    totals = {}
    seen = set()
    for row in records:
        g = row['group_id']
        e.check(g not in seen, 'duplicate CPU workpiece')
        seen.add(g)
        for route in ('r2', 'wide'):
            for k in (16, 64):
                case = row['modes'][route][str(k)]
                choices = {}
                for suffix, label, key in (('', 'r4_free', 'free_score_sha256'),
                                           ('_project', 'r4_projected', 'projected_score_sha256')):
                    a = f'k{k}.r4_{route}{suffix}'
                    layout = layouts[a][g]
                    e.check(layout['view_id'] == row['view_id'], 'different inspection view')
                    t = totals.setdefault(a, dict(workpieces=0, index_changes=0,
                                                   score_hash_changes=0))
                    idx = layout['idx']
                    e.check(len(idx) == k and sorted(set(idx)) == idx, 'invalid top K')
                    t['workpieces'] += 1
                    t['index_changes'] += int(idx != case['idx'][label])
                    t['score_hash_changes'] += int(layout['score_sha'] != case[key])
                    choices[suffix] = set(idx)
                n = len(choices[''] - choices['_project'])
                e.check(n == case['minimum_replacements'], 'different projection distances')
                project = totals[f'k{k}.r4_{route}_project']
                project['replacements'] = project.get('replacements', 0) + n
    e.check(all(t['index_changes'] == 0 for t in totals.values()), 'different top K in GPU QA')
    return seen, totals


def export(audit, qa, dest):
    doc = e.read(audit/'receipt.json')
    e.check(doc['scope'] == 'r4_trained_checkpoint', 'synthetic weights')
    for filename, sha in doc['output_sha256'].items():
        e.check(Path(filename).name == filename and e.digest(audit/filename) == sha,
                'changed reachability output')
    panel = quality.collect([qa])
    e.check((panel.split, panel.seed, panel.reorder, panel.batch) == ('dev1',42,False,3),
            'wrong quality condition')
    path = Path(doc['r4_attempt'])/'worker-0'/'r4'/'r4.json'
    heads = e.read(path)['heads']
    for name, spec in panel.specs.items():
        mode = spec['mode']
        route = mode.split('_')[1]
        model = spec['model']
        e.check(model.get('seed')==42 and model['weights']['step']==384 and
                Path(model['weights']['path']).parent.name=='t1-s42', 'adapter is not seed 42 T1')
        e.check(spec['which']=='AB' and mode.startswith('r4_') and name==f"k{spec['k']}.{mode}"
                and spec['router_head'] == heads[route]['final']
                and spec['router_head']['weights']==doc['r4_weight_sha256'][route], 'wrong R4 model')
    seen, totals = compare(e.lines(audit/'dev1_visible_posthoc.jsonl'), panel.layout)
    e.check(len(seen)==96 and seen=={r['group_id'] for r in panel.rows if r['visibility']=='visible'}
            and len(totals)==8 and set(totals)==set(panel.specs), 'incomplete bridge')
    dest.mkdir(parents=True,exist_ok=False)
    for file in ('summary.csv','comparisons.csv'):
        shutil.copyfile(audit/file, dest/file)
    store(dest/'source.json',dict(source=str(audit), receipt_sha256=e.digest(audit/'receipt.json'),
        cpu_wall_s=doc['wall_s'], quality=str(qa), training=doc['r4_attempt'],
        scores=totals, sources=panel.sources, publisher_sha256=e.digest(Path(__file__)),
        outputs={f.name:e.digest(f) for f in dest.glob('*.csv')}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ('audit', 'qa', 'out'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    export(args.audit, args.qa, args.out)
