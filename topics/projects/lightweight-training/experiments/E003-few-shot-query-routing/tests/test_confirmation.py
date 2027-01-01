import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from confirmation import groups, inspect, roster
from dispatch import check_confirmation, confirmation_code, write
from engine import digest


class Confirmation(TestCase):
    def row(self,tag='baseline'):
        return dict(tag=tag,arms=['a','b'],design=dict(pairs=[['a','b']],groups={},controls=[],coverage=[]),attempts=['20270101T000000Z-gpu41-'+32*'0'+'/attempt-01'],
                    batch=3,support_seed=42,reorder=False,model_seed=42,decision='paired test')

    def test_different_conditions(self):
        example=self.row()
        extra=self.row('other')
        extra['support_seed']=2027
        self.assertEqual(len(roster(dict(conditions=[example,extra],decision='contrast'))),2)
        for items in [[example,example],[dict(example,arms=['a','a'])],[dict(example,attempts=['../x'])]]:
            with self.assertRaises(RuntimeError):
                roster(dict(conditions=items,decision='contrast'))

    def test_missing_and_reversed_design(self):
        item=self.row()
        item['arms']=['a','b','c','d']
        item['design'].update(pairs=[['a','b'],['c','d'],['a','c'],['b','d']],
                              groups=dict(effect=item['arms']))
        plan=dict(conditions=[item],decision='interactions')
        self.assertEqual(roster(plan),[item])
        item['design']['pairs'][0].reverse()
        with self.assertRaisesRegex(RuntimeError,'reversed'):
            roster(plan)
        item['design']['pairs'][0].reverse()
        item['arms'].append('e')
        with self.assertRaisesRegex(RuntimeError,'orphan'):
            roster(plan)
        del item['design']
        with self.assertRaisesRegex(RuntimeError,'missing comparison'):
            roster(plan)

    def test_partition(self):
        arms=[dict(k=64 if i<32 else 16,name=str(i)) for i in range(61)]
        shards=groups(arms,20)
        self.assertEqual(len(shards),4)
        self.assertEqual({a['name'] for rows in shards for a in rows},{a['name'] for a in arms})
        self.assertEqual([sum(a['k']==64 for a in rows) for rows in shards],[8]*4)
        with self.assertRaises(RuntimeError):
            groups(arms+arms[:1],10)

    def test_all_files_bound_even_for_one_shard(self):
        with TemporaryDirectory() as td:
            out=Path(td).resolve()
            data=[self.row(),dict(self.row('another'),batch=1)]
            write(out/'selection.json',dict(conditions=data,decision='test'))
            index={}
            for r in data:
                f=out/(r['tag']+'.json')
                write(f,dict(batch=r['batch'],arms=[dict(name=n) for n in r['arms']],thresholds={n:0.1 for n in r['arms']},reorder=False,support_seed=42))
                index[r['tag']]=dict(arms=2,sha256=digest(f))
            path=out/'index.json'
            write(path,dict(selection=digest(out/'selection.json'),conditions=index,code=confirmation_code()))
            self.assertEqual(inspect(out),data)
            config=dict(confirmation=dict(index=str(path),sha256=digest(path),tag='baseline'),
                        jobs=[dict(module='study',split='dev2',action='evaluate',freeze=str(out/'baseline.json'),
                                   support_seed=42,batch=3,reorder=False,arms=[dict(name='a')],
                                   freeze_hash=index['baseline']['sha256'])])
            check_confirmation(config)
            for change in (dict(arms=[dict(name='a',mode='other')]),dict(batch=1),dict(arms=[]),
                           dict(arms=[dict(name='a')]*2),dict(support_seed=2027),dict(reorder=True)):
                with self.assertRaises(RuntimeError):
                    check_confirmation(dict(config,jobs=[dict(config['jobs'][0],**change)]))
            from unittest.mock import patch
            with patch('dispatch.confirmation_code',return_value={'study.py':'changed'}):
                with self.assertRaises(RuntimeError):
                    check_confirmation(config)
            cache=dict(config,jobs=[dict(splits=['dev2'],action='cache')])
            check_confirmation(cache)
            with self.assertRaises(RuntimeError):
                check_confirmation(dict(config,jobs=config['jobs']+[dict(split='dev1')]))
            (out/'another.json').write_text(json.dumps({}))
            for obj in (cache,config):
                with self.assertRaises(RuntimeError):
                    check_confirmation(obj)
            with self.assertRaises(RuntimeError):
                inspect(out)

    def test_locked_repeat_graph(self):
        from confirmation import repeat_design
        main=self.row('main')
        alt=self.row('support')
        alt['support_seed']=2027
        self.assertEqual(repeat_design([main,alt],'support'),dict(names=['a','b'],pairs=[['a','b']],interactions={}))
        with self.assertRaisesRegex(RuntimeError,'unexpected conditions'):
            repeat_design([main,alt],'options')
        with self.assertRaisesRegex(RuntimeError,'unexpected conditions'):
            repeat_design([alt,main],'support')
        s1,s2=self.row('s43'),self.row('s44')
        s1['model_seed'],s2['model_seed']=43,44
        self.assertEqual(repeat_design([main,s1,s2],'seeds')['pairs'],[['a','b']])
        s2['design']['pairs']=[['b','a']]
        with self.assertRaisesRegex(RuntimeError,'unmatched'):
            repeat_design([main,s1,s2],'seeds')
        with self.assertRaisesRegex(RuntimeError,'group count'):
            repeat_design([main,s1],'seeds')

    def test_joint_factor_contrasts_must_be_signed(self):
        main=dict(self.row(),factor_pairs=[['a','b']])
        roster(dict(decision='fixed factors',conditions=[main]))
        for wrong in ([['a','c']],[['b','a']],[['a','b'],['a','b']]):
            with self.assertRaises(RuntimeError):
                roster(dict(decision='fixed factors',conditions=[dict(main,factor_pairs=wrong)]))

    def test_review_scope_requires_a_signed_edge_in_each_repeat(self):
        rows=[self.row(n) for n in ('main','support','options','s43','s44')]
        for item in rows:
            item['arms']=['k16.a','k16.b']
            item['design']['pairs']=[item['arms']]
        edge=dict(base='k16.a',other='k16.b',family='relation')
        plan=dict(decision='fixed pairs',conditions=rows,deployment_pairs=[edge])
        self.assertEqual(roster(plan),rows)
        rows[-1]['design']['pairs']=[list(reversed(rows[-1]['arms']))]
        with self.assertRaisesRegex(RuntimeError,'deployment review'):
            roster(plan)
        with self.assertRaisesRegex(RuntimeError,'deployment review'):
            roster(dict(plan,conditions=rows[:-1]))

    def test_mirror_uses_frozen_sources_and_thresholds(self):
        from unittest.mock import patch, Mock
        import confirmation as c
        item=self.row('main')
        arms=[dict(name=n) for n in ('a','b')]
        thresholds={'a':1.125,'b':0.25}
        sources=[dict(path='accepted',arms=['a','b'])]
        panel=Mock(specs={r['name']:r for r in arms},sources=sources)
        panel.result.return_value={'thresholds':thresholds}
        with TemporaryDirectory() as tmp, patch.object(c,'inspect',return_value=[item]), \
             patch.object(c,'resolve',return_value=panel), patch.object(c,'gate'), \
             patch.object(c.quality,'report',return_value={'a':1,'b':2}) as save:
            root=Path(tmp)
            write(root/'main.json',dict(arms=arms,sources=sources,thresholds=thresholds))
            out=root/'mirror'
            out.mkdir()
            write(out/'thresholds.json',thresholds)
            self.assertEqual(len(c.mirror(root,'main',out)),2)
            save.assert_called_once_with(panel,out,**item['design'])
            with self.assertRaisesRegex(RuntimeError,'unrecognized'):
                c.mirror(root,'other',out)
            panel.result.return_value={'thresholds':dict(thresholds,b=0.)}
            with self.assertRaisesRegex(RuntimeError,'threshold drift'):
                c.mirror(root,'main',out)
            panel.sources=[]
            with self.assertRaisesRegex(RuntimeError,'source or model'):
                c.mirror(root,'main',out)
            self.assertEqual(save.call_count,1)
        with self.assertRaisesRegex(RuntimeError,'invalid repetition split'):
            c.repeat(None,'seeds',[],None,split='mixed')
