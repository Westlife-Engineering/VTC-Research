"""Check the planned crossed cells without instantiating the backbone or loading held-out results."""
import unittest
from pathlib import Path
import tempfile

import design as d
import matrix as m
import engine as e


class DesignTest(unittest.TestCase):
    def test_full_matrix_and_interactions(self):
        fits={}
        for j in m.initial()['jobs'][:-1]:
            for q in j['runs']:
                fits[q['name']]=dict(spec=q,final={'sha256':'fixture'},path='fixture')
        with tempfile.TemporaryDirectory() as td:
            r3=Path(td)/'heads.json'
            e.write(r3,dict(heads={a:dict(final={}) for a in ('r2','r2_center','wide')}))
            for config in (m.positions(fits),m.crossed(fits,r3_path=r3)):
                for job in config['jobs']:
                    for q in job['runs']:
                        self.assertEqual(q['parent_sha256'],'fixture')
                        self.assertNotIn(q['name'],fits)
                        fits[q['name']]=dict(spec=q,final={},path='fixture')
            self.assertEqual(len(d.trained(fits,'t3')),30)
            for extra in (m.additional_p1(fits),m.head_extension(fits,'p3'),m.head_extension(fits,'p4')):
                for j in extra['jobs']:
                    for q in j['runs']:
                        self.assertNotIn(q['name'],fits)
                        fits[q['name']]=dict(spec=q,final={},path='fixture')
            arms=d.native()+d.shared(fits,r3)+d.transferred(fits)+d.trained(fits,'t3')+d.trained(fits,'t4')
            self.assertEqual(len(d.trained(fits,'t2')),18)
            self.assertEqual(len(d.trained(fits,'t3')),70)
            self.assertEqual(len(d.transferred(fits)),72)
            index={a['name']:a for a in arms}
            self.assertEqual(len(index),len(arms))
            contrasts=d.main_design(index)
            for key in ('pairs','controls','coverage'):
                self.assertEqual(len(contrasts[key]),len(set(contrasts[key])))
            for a,b in contrasts['coverage']:
                self.assertTrue(index[a]['k']==index[b]['k'] and 'pool' not in (index[a]['mode'],index[b]['mode']))
            for k in (16,64):
                for key in ('support_gain','transfer_p2_coords','matched_p2','retrain_2shots'):
                    self.assertIn(f'k{k}.{key}',contrasts['groups'])
                wide=index[f'k{k}.t2_wide_p2_coords']
                self.assertEqual(wide['model'],index[f'k{k}.t2_r2_p2_coords']['model'])
                self.assertEqual(wide['which'],'AB')
            print('arm fixture',len(arms),'contrast fixture',{k:len(v) for k,v in contrasts.items()})
