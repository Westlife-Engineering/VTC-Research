"""Synthetic controller fixtures live in private temporary folders only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import gzip

import engine as e
import matrix as m
import quality
from study import rotate_options


def fixture(root, seed=42, reorder=False, fault=None, tag='unit', batch=3):
    path=root/'worker-0'
    path.mkdir()
    spec=m.arm(16,tag,dict(native=True))
    name=spec['name']
    job=m.quality_spec('unit','artificial fixture',[spec],1,seed=seed,reorder=reorder,batch=batch)['jobs'][0]
    e.write(root/'source.json',{})
    e.write(root/'config.json',dict(spec=dict(jobs=[job]),manifests={},source_sha=e.digest(root/'source.json')))
    e.write(path/'resolved.json',dict(parent_config=e.digest(root/'config.json'),job=job))
    e.write(root/'dispatch.json',dict(passed=True))
    e.write(path/'dispatch.json',dict(accepted=True))
    manifest=e.MAN/e.file_names('dev1',seed)[1]
    rows=e.panel('dev1',seed)
    if reorder:
        manifest=path/'rotated-main.jsonl'
        with manifest.open('x') as f:
            for row in rows:
                rotate_options(row)
                e.log(f,**{k:v for k,v in row.items() if k!='refs'})
    e.write(path/'done.json',dict(n_arms=1,questions=len(rows)*3,layouts=len(rows),manifest=str(manifest),batch=batch))
    e.write(path/'arms.json',[dict(**spec,head=None,controls={},position='p0',weight=.25)])
    e.write(path/'scores.json',{})
    with (path/'pred.jsonl').open('x') as pf, gzip.open(path/'layouts.jsonl.gz','xt') as lf:
        for i,row in enumerate(rows):
            gid=row['group_id']
            lid=f'{i}-{name}'
            ids=[v[1] for v in row['refs']]
            if i==1 and fault=='router':
                ids.reverse()
            e.log(lf,layout_id=lid,arm=name,group_id=gid,view_id=row['view_id'],router_support_ids=ids,
                  llm_support_ids=row['support_view_ids'],shot=2,idx=list(range(16)),raw='z',
                  score_sha='s',adapted='z',final='z')
            for f in e.SINGLES:
                q=row['questions'][f]
                vals=[int(i==q['target']) for i in range(len(q['letters']))]
                e.log(pf,adapter='E003',route=name,question_id=q['question_id'],group_id=gid,field=f,
                      view_id=row['view_id'],support_view_ids=row['support_view_ids'],target=q['target'],
                      prompt_sha256=e.sha(q['prompt']),pred=q['answer'],first_id=q['target'],
                      option_order=list(reversed(list(q['option_ids'].values()))) if fault=='order' else
                        [q['option_ids'][a] for a in q['letters']],layout_id=lid,kq=16,kr=[16],kextra=0,
                      generated=1,option_token_ids=list(range(len(vals))),logits=vals,spans=[[1,17],[19,35]])
    return name


class QualityTest(unittest.TestCase):
    def test_batch_separation_and_lock(self):
        with TemporaryDirectory() as td:
            one,three=Path(td)/'b1',Path(td)/'b3'
            one.mkdir()
            three.mkdir()
            name=fixture(one,batch=1)
            fixture(three,tag='other')
            panel=quality.collect([one])
            self.assertEqual(panel.batch,1)
            with self.assertRaisesRegex(RuntimeError,'batch size'):
                quality.collect([one,three])
            lock=one/'freeze.json'
            quality.freeze(panel,[name],lock,'batch-size verification')
            self.assertEqual(e.read(lock)['batch'],1)

    def test_dev1_readback_and_locked_condition(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            name=fixture(root,2027,True)
            panel=quality.collect([root])
            result=panel.result(draws=0)
            self.assertEqual(result['arms'][name]['overall']['visible_joint']['numerator'],96)
            lock=root/'freeze.json'
            quality.freeze(panel,[name],lock,'unit test')
            locked=e.read(lock)
            self.assertEqual(locked['support_seed'],2027)
            self.assertTrue(locked['reorder'])
            self.assertEqual(locked['thresholds'],result['thresholds'])
            panel.split='dev2'
            with self.assertRaises(RuntimeError):
                quality.freeze(panel,[name],root/'bad','no refit')
            with self.assertRaises(ValueError):
                panel.result(draws=0)

    def test_detect_wrong_arm_or_support(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            fixture(root,fault='router')
            with self.assertRaisesRegex(RuntimeError,'wrong reference'):
                quality.collect([root])

    def test_detect_order(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            fixture(root,fault='order')
            panel=quality.collect([root])
            with self.assertRaisesRegex(ValueError,'option or prompt drift'):
                panel.result(draws=0)
