"""Synthetic checks only. No assets or GPU access."""
from collections import Counter
from hashlib import sha256
from string import ascii_uppercase
import unittest

from lt import scale_difficulty as audit


def example():
    gid = 'brick/NG/AK/S1'
    view = gid+'/one_C1_a.jpg'
    facts = {view:['AK','upper-left',[6,4,0,0],None]}
    row = dict(view_id=view, object_id=gid, group_id=gid, camera='C1', category='brick',
               role='train', support_role='train', code='AK', loc='upper-left', visibility='visible',
               quadrant_counts=[6,4,0,0], mask_pixels=10, positive_sibling=None, questions={})
    for t,truth in zip(audit.TASKS,('Yes','AK','upper-left')):
        opts = dict(zip(ascii_uppercase,sorted(audit.OPTIONS[t])))
        menu = {a:audit.OPTIONS[t][v] for a,v in opts.items()}
        target = list(opts.values()).index(truth)
        row['questions'][t] = dict(question_id=sha256(f'42/v1/{view}/{t}'.encode()).hexdigest(),
                                   target=target, option_ids=opts, options=menu, semantic_answer=truth,
                                   answer=ascii_uppercase[target], letters=list(opts),
                                   prompt='q\n'+''.join(f'{a}. {s}\n' for a,s in menu.items())+'end')
    return row,facts


class Difficulty(unittest.TestCase):
    def test_label_and_mask(self):
        r,f = example()
        audit.validate_row(r,f)
        r['questions']['loc']['target'] = -1
        with self.assertRaises(AssertionError):
            audit.validate_row(r,f)
        r,f = example()
        f[r['view_id']][2] = r['quadrant_counts'] = [5,5,0,0]
        with self.assertRaises(AssertionError):
            audit.validate_row(r,f)

    def test_prompt_uses_letters(self):
        r,f = example()
        q = r['questions']['type']
        q['prompt'] = q['prompt'].replace('Pit','Scratch')
        with self.assertRaises(AssertionError):
            audit.validate_row(r,f)

    def test_tv_and_tie(self):
        self.assertEqual(audit.tv(Counter(a=2,b=2),Counter(a=7)),.5)
        rows = [dict(category='a',yes=x) for x in (True,False)]
        self.assertFalse(audit.majority(rows)['a'])
        self.assertTrue(audit.majority(rows+rows[:1])['a'])

    def test_size_bins(self):
        def rows(areas,base):
            return [dict(mask_pixels=x, yes=True, m512=[x+base]*3, t320=[base]*3) for x in areas]
        a = [512,513,1025,2049,4097]
        d = audit.decompose(rows(a+[512],2),rows(a,1))
        self.assertEqual([x['n'] for _,x in d['new']],[2,1,1,1,1])
        self.assertAlmostEqual(d['m512']['within'],1)
        self.assertAlmostEqual(d['m512']['mix'],(sum(a)+512)/6-sum(a)/5)
        self.assertAlmostEqual(d['t320']['mix'],0)

    def test_flow_demands(self):
        stock = {(arm,lane,state,c):20 for arm in ('prefix','new') for lane in audit.ROUTES
                 for state in audit.STATES for c in range(24)}
        _,best = audit.balance(stock,True)
        self.assertEqual(best,dict(replayed=0,excess=0))
        used,forced = audit.balance(stock,True,audit.REPEATS)
        self.assertEqual(forced,dict(replayed=622,excess=0))
        for i,lane in enumerate(audit.ROUTES):
            for s in audit.STATES:
                self.assertEqual(sum(used['prefix',lane,s,c] for c in range(24)),audit.REPEATS[s][i])

    def test_constrained_control(self):
        old = {('global','normal','a'):1, ('global','visible','b'):1}
        stock = {('global',s,p,'C1'):1 for s in ('normal','visible') for p in 'ab'}
        self.assertEqual(audit.camera_bound(old,stock,{'a':True,'b':False}),2)
        del stock['global','visible','a','C1']
        self.assertEqual(audit.camera_bound(old,stock,{'a':True,'b':False}),0)


if __name__ == '__main__':
    unittest.main()
