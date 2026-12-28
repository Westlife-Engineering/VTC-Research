import unittest
from lt.dispatch import combine


class Handoff(unittest.TestCase):
    def test_merge_independent_limits(self):
        a=dict(batch='first',common=dict(action='train',panels=['A'],k=64),
               jobs=[dict(label='x',k=16),dict(label='y')],reserve_gib=14)
        b=dict(batch='second',jobs=[dict(label='z',panels=['B'],action='eval')])
        joined=combine([a,b])
        self.assertIs(combine([a]),a)
        self.assertEqual(joined['reserve_gib'],46)
        self.assertEqual(joined['jobs'][0],dict(label='x',action='train',panels=['A'],k=16))
        self.assertEqual(joined['jobs'][1]['k'],64)
        self.assertNotIn('k',joined['jobs'][2])
        self.assertEqual(joined['jobs'][2]['panels'],['B'])
        self.assertEqual(a['jobs'][0],dict(label='x',k=16))

    def test_no_double_label_or_mixed_timing(self):
        x=dict(batch='A',jobs=[dict(label='a',action='eval')])
        y=dict(batch='B',jobs=[dict(label='b',action='timing')])
        for inputs in ([x,x],[x,y],[y,x],[]):
            with self.assertRaises(AssertionError):
                combine(inputs)
