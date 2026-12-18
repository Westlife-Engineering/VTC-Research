"""Integration tests for the added grid and its read-only parent on gpu41."""
from contextlib import redirect_stderr
import io
import itertools
import unittest

import numpy as np
import torch

import design
import freeze
import stages
from common6 import ALL, cohort, load, run_dir
from contract6 import items_for, read_row
from inference import distinct_rows
from statistics6 import read_calibration, calibrate


class IntegrationTests(unittest.TestCase):
    def test_full_grid_and_off_aliases(self):
        count=0
        for key in itertools.product(('base','res'),('base','mid','ap'),(2,4,8)):
            for b,c in design.STATES:
                arm=design.CELLS[(*key,b,c)]
                count+=arm in ALL
                spec={**design.NEW,**design.MATCH}[arm]
                self.assertEqual((*key,b,c),tuple(spec[k] for k in ('d','a','lam','b','c')))
        self.assertEqual((90,90,5),(len(design.CELLS),len(set(design.CELLS.values())),count))
        self.assertEqual((13,1395,219),(len(design.SHARED),len(set(design.PAIRS)),len(set(design.COMBINED))))
        self.assertEqual(design.matrix(),(design.DIR/'grid.csv').read_bytes())

    def test_independent_references_and_ties(self):
        query=torch.tensor([[1.,0.],[0.,1.]])
        bank=torch.zeros(13*576,2)
        bank[:,1]=1.
        bank[4*576+7]=bank[4*576+8]=bank[9*576+3]=query[0]
        result=distinct_rows(query,bank)
        self.assertEqual(result[0,:4].tolist(),[4*576+7,9*576+3,0,576])
        self.assertEqual(result[1].tolist(),[i*576 for i in range(12)])
        for row in result:
            self.assertEqual(len(set((row//576).tolist())),12)

    def test_parent_seal_and_scores(self):
        with redirect_stderr(io.StringIO()) as log:
            stamp=freeze.install()
        self.assertIn('Verified 67 files, 37 run references',log.getvalue())
        for phase,ds in freeze.PHASES:
            prior=freeze.original(phase,ds)
            data,scores=stages.parent_scores(prior,stamp)
            index=stages.parent_index(prior,stamp)
            self.assertEqual(len(index),len(data))
            record=read_row(index[data[0]['id']])
            self.assertTrue(set(design.SHARED)-set(ALL[:5])<=set(record['outputs']))
            self.assertTrue({'a0',record['signal_keys']['AN16'],record['signal_keys']['A2_block_24']}
                            <=set(record['signals']))
            if phase=='cal':
                x=np.column_stack((scores,np.tile(scores[:,0:1],(1,155))))
                old=read_calibration(run_dir(prior)/'cuts.json')
                added=calibrate(ds,data,x,arm_ids=design.COMBINED)
                self.assertEqual(len(added.rows),219*len(old.cuts))
                self.assertTrue(all(added.cuts[cat][k]==v for cat,arms in old.cuts.items()
                                    for k,v in arms.items()))

    def test_disjoint_shards(self):
        all_keys=set()
        total=0
        for phase,ds in freeze.PHASES:
            plan=dict(stages.tasks(phase,ds,run_dir(freeze.original(phase,ds)),'dummy',{}))
            self.assertFalse(set(plan)&all_keys)
            all_keys.update(plan)
            groups=[s['id'] for value in plan.values() for s in items_for(value)]
            expected={s['id'] for s in cohort(ds,phase)[1]}
            if phase=='dev':
                expected-={s['id'] for s in cohort(ds,'smoke')[1]}
            self.assertEqual((len(groups),set(groups)),(len(expected),expected))
            total+=len(groups)
        self.assertEqual(total,17030)
