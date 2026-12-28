"""Synthetic DScale1 checks. No queries or predictions are read."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from lt import scale_inventory as si


class ScaleTest(unittest.TestCase):
    def test_hold_protection(self):
        self.assertTrue(si.HOLD.keys().isdisjoint(si.selection.LOCKS))
        self.assertEqual(set(si.HOLD), {'a6_select','a6_recheck'})
        # Deliberately undecodable tail. A6 is used for identity exclusion only.
        data = b''.join(b'{"group_id":"g%d",\xff\n'%i for i in range(576))
        digest = sha256(data).hexdigest()
        with patch.object(Path, 'read_bytes', return_value=data):
            with self.assertRaisesRegex(ValueError, 'A6 lock'):
                si.holdouts(Path('/unused'))
            with patch.object(si, 'HOLD', {'one':digest}):
                self.assertEqual(len(si.holdouts(Path('/unused'))),576)
            with patch.object(si, 'HOLD', {'one':digest,'two':digest}):
                with self.assertRaisesRegex(ValueError, 'A6 duplicate'):
                    si.holdouts(Path('/unused'))

    def test_max_distinct(self):
        # Exhaust all assignments of the dual-state objects.
        for n,v,i,b in product(range(6),repeat=4):
            brute = max(min(n,(v+k)//2,i+b-k) for k in range(b+1))
            self.assertEqual(si.capacity(dict(N=n,V=v,I=i,VI=b)),brute)

    def test_masks_skip_excluded(self):
        rows = {c:dict(camera=c,visibility=s) for c,s in
                enumerate(('normal','excluded','visible'))}
        with patch.object(si.base,'labels',side_effect=[('ok',),None]) as labels:
            actual = si.valid_views(rows)
            self.assertEqual([a.args[0]['camera'] for a in labels.call_args_list],[0,2])
            self.assertEqual(si.state_key(actual),'N')

    def test_second_camera(self):
        r = dict(group_id='a',view_id='a1',category='p',camera='C1',visibility='visible',
                 code='AK',loc='upper-left',support_group_ids=['ref'])
        groups = {'ref':{'C2':dict(visibility='normal',category='p',role='train',group_id='ref')}}
        rows = [('visible','AK'),('visible','PS'),('invisible','AK')]
        for vis,code in rows:
            alt = dict(r,camera='C2',view_id='a2',visibility=vis)
            good = {'a':[(alt,(code,'upper-right'))]}
            result = si.second_camera([r],groups,good)
            self.assertEqual(result['objects']['visible'],int(vis=='visible' and code=='AK'))
        with self.assertRaises(KeyError):
            si.second_camera([r],{}, {'a':[(dict(alt,visibility='visible'),('AK','upper-right'))]})

    def test_flow(self):
        prefix = [dict(category='p',camera='C1'),dict(category='p',camera='C2')]
        choices = ['normal']*2+['visible']*4+['invisible']*2
        good = {i:[(dict(category='p',visibility=s,camera=c),None) for c in si.base.CAMERAS]
                for i,s in enumerate(choices)}
        pools = dict(unused=set(range(7)),route={7})
        out = si.allocation(prefix,good,pools,['unused','route'],10)
        self.assertEqual(out['min_reused'],1)
        self.assertEqual(out['cell_range'],[2,2])
        self.assertTrue(out['exact_rotating_cells'])
        self.assertFalse(si.allocation(prefix,good,pools,['unused'],10)['feasible_equal_products'])

    def test_repeat(self):
        rows = [dict(category='p',camera='C1',group_id=i,view_id=i,support_group_ids=['s'],
                     support_view_ids=['ref'],visibility='visible',mask_pixels=1,code='HS',
                     loc='lower-left',questions={f:dict(question_id=(i,f),prompt=f,answer='A',
                                                         semantic_answer=f) for f in si.FIELDS})
                for i in range(24)]
        with patch.object(si.base,'validate_rows'):
            x = si.exposure(rows,4)
        self.assertEqual((x['objects'],x['view_route_pairs'],x['question_ids']),(24,24,72))
        self.assertEqual((x['presentations'],x['labels'],x['updates']),(96,288,12))
        self.assertEqual(x['prompts'],Counter(vis=1,type=1,loc=1))
        self.assertEqual(x['coverage']['joint']['max'],24)
