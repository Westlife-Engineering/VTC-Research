import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import quality
import robustness as rb
from test_quality import fixture


class RepeatTest(unittest.TestCase):
    def test_initialization_holds_router_fixed(self):
        from copy import deepcopy
        with TemporaryDirectory() as td:
            a,b=Path(td)/'a',Path(td)/'b'
            a.mkdir()
            b.mkdir()
            u,v=fixture(a,tag='wide_ab'),fixture(b,tag='r2_ab')
            source=quality.collect([a,b])
            panels=[deepcopy(source) for _ in (42,43,44)]
            for seed,panel in enumerate(panels,42):
                for name in (u,v):
                    panel.specs[name]['model']=dict(seed=seed,weights=str(seed))
                    for x in panel.layout[name].values():
                        x['a_sha256']='same'
            self.assertEqual(rb.seeds(panels,[(u,v)])['training_seeds'],[42,43,44])
            panels[1].specs[v]['router_head']=dict(sha256='wrong')
            with self.assertRaisesRegex(RuntimeError,'method drift'):
                rb.seeds(panels,[(u,v)])
            del panels[1].specs[v]['router_head']
            next(iter(panels[2].layout[u].values()))['score_sha']='wrong'
            with self.assertRaisesRegex(RuntimeError,'seed changed'):
                rb.seeds(panels,[(u,v)])

    def test_seed_gains_share_the_denominator(self):
        import numpy as np
        from lt.score import bootstrap,interval
        diff=np.array([[1,1,0,1,-1],[1,0,1,-1,-1],[1,1,1,0,-1]])
        products=np.array(['p','q','p','r','q'])
        obs=rb.paired_seeds(diff,products,2000)
        self.assertEqual([obs[k] for k in ('n','increase_all','decrease_all','increase_ge2',
                                           'decrease_ge2','reversed_sign')],[5,1,1,3,1,1])
        ci=interval(bootstrap(diff.T,products,2000,42).mean(1))
        self.assertAlmostEqual(obs['mean_lo'],ci['lo'])
        self.assertAlmostEqual(obs['mean_hi'],ci['hi'])

    def test_clustered_interaction_matches_reference(self):
        import numpy as np
        from lt.score import bootstrap, interval
        rng=np.random.default_rng(2)
        for n,k in ((1,1),(55,8),(96,26)):
            products=rng.integers(k,size=n)
            delta=rng.integers(-2,3,size=n)
            for draws in (0,2000):
                old=bootstrap(delta[:,None],products,draws,42)
                new=rb._difference(delta,products,draws)
                self.assertEqual(new['ci95'],interval(None if old is None else old[:,0]))

    def test_repeat_has_one_denominator(self):
        cases=[]
        with TemporaryDirectory() as td:
            for i,(seed,reorder) in enumerate(((42,False),(2027,False),(42,True))):
                root=Path(td)/str(i)
                root.mkdir()
                name=fixture(root,seed,reorder)
                p=quality.collect([root])
                for x in p.layout[name].values():
                    x['grid_coords']=[]
                p.specs['copy']=dict(p.specs[name],name='copy')
                p.pred['copy']={key:dict(row,route='copy') for key,row in p.pred[name].items()}
                p.layout['copy']=p.layout[name]
                cases.append(p)
            pair=[(name,'copy')]
            repeat=rb.repeat(cases[0],cases[1],pair,draws=10)
            self.assertEqual(repeat['scopes']['disjoint_1']['n'],176)
            self.assertEqual(repeat['scopes']['disjoint_2']['n'],136)
            self.assertEqual(repeat['pairs'][0]['metrics']['visible_joint']['all']['original']['n'],96)
            repeat=rb.repeat(cases[0],cases[2],pair,by='options',draws=10)
            self.assertEqual(repeat['arms'][name]['consistent']['loc_semantic'],192)
            self.assertEqual(repeat['arms'][name]['consistent']['vis_token'],0)
            with self.assertRaises(RuntimeError):
                rb.repeat(cases[1],cases[2],pair,draws=10)

    def test_disjoint_prefix_includes_llm_support(self):
        from replication import disjoint
        s={which:dict(which=which) for which in ('','A','B','AB','ABCD')}
        for names,expected in [(('','A'),1),(('B','A'),2),(('AB','ABCD'),4)]:
            self.assertEqual(disjoint(s,names),f'disjoint_{expected}')

    def test_support_evidence_receipt(self):
        import csv
        from replication import run
        from engine import read, digest
        with TemporaryDirectory() as td:
            groups=[]
            for seed in (42,2027):
                workers=[]
                for tag in ('wide_ab','r2_ab'):
                    root=Path(td)/f'{seed}-{tag}'
                    root.mkdir()
                    fixture(root,seed,tag=tag)
                    workers.append(root)
                groups.append(workers)
            target=Path(td)/'output'
            run(target,groups,'support',draws=20)
            with (target/'effects.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([r['scope'] for r in rows],['all','disjoint_2'])
            self.assertEqual([r['visible'] for r in rows],['96','68'])
            for name,expected in read(target/'receipt.json')['outputs'].items():
                self.assertEqual(expected,digest(target/name))
