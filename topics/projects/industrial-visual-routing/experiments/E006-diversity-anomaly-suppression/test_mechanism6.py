"""Small, deterministic cross-checks of the descriptive reductions."""
from collections import defaultdict
from unittest.mock import patch
import unittest

import numpy as np

from common6 import ALL, HISTORY, SELECTORS, EXTERNAL, digest, encode
from contract6 import QWEN_NEW, packet
from mechanism6 import PICKS, Study, auroc_rows, fraction_tables, local_scores, order_tables, same_entry
import routes
from test_routes import _full_inputs


class Mechanism(unittest.TestCase):
    def test_rank_auc(self):
        rng=np.random.default_rng(5)
        for n in (2,17,576):
            x=rng.integers(0,10,size=(14,n))
            mask=np.arange(n)%2==1
            cmp=x[:,mask,None]-x[:,None,~mask]
            expected=((cmp>0)+.5*(cmp==0)).mean(axis=(1,2))
            np.testing.assert_array_equal(auroc_rows(x,mask),expected)
            self.assertTrue(np.isnan(auroc_rows(x,mask&False)).all())

    def test_prefix_order_area(self):
        original=np.arange(192)
        swapped=original.copy()
        swapped[10:12]=[11,10]
        skip=original.copy()
        skip[31]=574
        order=np.stack([original,swapped,skip])
        rank,first,overlap,jaccard=order_tables(order,0)
        np.testing.assert_array_equal(first,[193,11,32])
        np.testing.assert_array_equal(overlap[2],[31,63,191])
        np.testing.assert_array_equal(jaccard[1],[1.,1.,1.])
        area,hit,full=fraction_tables(rank,[31,130],[2.,1.])
        np.testing.assert_allclose(area,[[2/3,2/3,1],[2/3,2/3,1],[0,0,1/3]])
        self.assertEqual(hit.sum(),7)
        self.assertEqual(full.sum(),2)
        with self.assertRaisesRegex(ValueError,'repeated'):
            order_tables(np.zeros((1,192),dtype=int),0)

    def test_same_entry(self):
        x=dict(position_hash='equal',s=.5,yes=1.,no=.5,raw='Yes',stop='eos',
               selected=list(range(192)),generated_ids=[9454,7])
        arm={a:dict(x) for a in PICKS}
        self.assertEqual(same_entry(arm),1)
        arm['ST']['s']=.51
        with self.assertRaisesRegex(ValueError,'different'):
            same_entry(arm)

    def test_synthetic_records(self):
        inputs=_full_inputs()
        result=routes.select_routes(**inputs)
        legacy=routes.select_e005(sim=inputs['sim'],a0=inputs['a0'])
        orders={**legacy,**result.orders,**{a:legacy['AN'] for a in EXTERNAL}}
        raw={**result.anomalies,**{a:inputs['a0'].numpy() for a in EXTERNAL}}
        def outputs(arms):
            return {a:dict(position_hash='h',yes=0.,no=0.,s=0.,generated_ids=[1],raw='',
                           stop='eos',selected=sorted(orders[a].tolist()),
                           selection_order=orders[a].tolist()) for a in arms}
        pred=dict(phase='test',mapping={},stamp='synthetic',outputs=outputs(QWEN_NEW),
                 signals={k:packet(v) for k,v in raw.items()},route_diagnostics=result.diagnostics,
                 signal_keys={**result.anomaly_keys,**{a:a for a in EXTERNAL}})
        self.assertTrue(np.isnan(local_scores(pred,[])[3]).all())
        old=dict(arms=outputs(HISTORY),mapping={})
        query=[dict(id=str(i),category='candle',gold=int(i>0),target=[[0,99],[1,3]],micro=i==1)
               for i in range(3)]
        scores=np.zeros((len(query),64))
        cuts={'candle':{a:-1. if a=='ST' else 1. for a in ALL}}
        study=Study('VisA',query,scores,cuts)
        for s in query:
            study.add(s,dict(pred,id=s['id']),dict(old,id=s['id']),dict(sha='test'))
        with patch('mechanism6.verify_history'):
            tables=study.tables()
        self.assertEqual(len(tables['coverage']),3*(1+61*3))
        self.assertEqual(len(tables['selection_order']),5*61*3)
        self.assertTrue(all(r['max_auroc_all_classes']==.5 for r in tables['localization']))
        self.assertEqual(tables['entry_equivalence'][0]['mismatches'],0)
        self.assertTrue(all(r['lost']==1 for r in tables['coverage_transitions']
                             if r['right']=='ST' and r['subset']=='micro'))
        self.assertTrue(all(r['blocks_2x2_mean'] in (144.,None)
                            for r in tables['spatial'] if r['arm']=='KEEP_GRID'))
        for name,rows in tables.items():
            self.assertEqual(len({tuple(r) for r in rows}),1,name)
            encode(rows)


if __name__=='__main__':
    unittest.main()

