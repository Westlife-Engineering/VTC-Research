import unittest
from itertools import product
import numpy as np

import postfit_position as pp


class PostfitPositionTest(unittest.TestCase):
    def test_paired_transitions(self):
        x,y,z=np.array(list(product([0,1],repeat=3))+[(1,0,1),(1,0,0),(0,0,1),(0,1,1)]).T
        result=pp.decompose(x,y,z)
        self.assertEqual(result['state_101'],2)
        self.assertEqual(result['reversals'],3)
        self.assertEqual(result['on_minus_off'],int((z-y).sum()))
        self.assertEqual(result['off_minus_base'],int((y-x).sum()))
        self.assertEqual(result['on_minus_base'],int((z-x).sum()))
        with self.assertRaises(RuntimeError):
            pp.decompose([0],[2],[1])

    def test_controls_are_evaluation_only(self):
        specs={}
        for _,_,on in pp.triplets():
            kind=on.rsplit('_',1)[-1]
            model=dict(weights=dict(step=96,path=on),seed=42)
            if kind[0]=='p':
                model.update(head=kind)
            specs[on]=dict(name=on,position='p0' if kind[0]=='p' else kind,model=model,
                           which='AB',mode=on.split('_')[1])
        arms=pp.arms(specs)
        self.assertEqual(len(arms),20)
        for arm in arms:
            src=specs[arm['name'].removesuffix('_off')]
            self.assertEqual(arm['model'],src['model'])
            self.assertEqual(arm['position'],'p0')
            if src['model'].get('head'):
                self.assertEqual(arm['controls'],dict(output_mode='zero'))
                self.assertNotIn('controls',src)
