"""Synthetic DScale5 pairing checks without a dataset, model or predictions."""
from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import patch

from lt import large_views as lv


def example():
    def row(gid, state, cam):
        view = f'{gid}-{cam}'
        return dict(group_id=gid, view_id=view, camera=cam, category='a', visibility=state,
                    code='HS' if state == 'visible' else 'none', loc='upper-left',
                    supports=[cam], support_group_ids=['fixed'], support_view_ids=['ref-'+cam],
                    support_sha256s=['hash-'+cam],
                    questions={f: dict(prompt='q', option_ids=dict(A='x', B='y'),
                                       question_id=view+f, answer='A', semantic_answer='x')
                               for f in lv.base.FIELDS})

    statuses = ('normal', 'visible', 'invisible', 'visible') * 6
    prefix = [row(i, s, 'C1') for i, s in enumerate(statuses)]
    camera = [row(i, s, 'C2') for i, s in enumerate(statuses)]
    normal = [row(i+30 if s == 'normal' else i, s, 'C2') for i, s in enumerate(statuses)]
    return prefix, dict(zip(lv.NAMES, [deepcopy(prefix), camera, normal]))


@patch.object(lv, 'N', 24)
class LargeViewsTest(unittest.TestCase):
    def setUp(self):
        self.prefix, self.arms = example()
        self.fresh = set(range(30, 54))

    def validate(self, arms, reserved=None):
        lv.validate(arms, self.prefix, self.fresh, reserved or set())

    def test_paired(self):
        self.validate(self.arms)

    def test_historical_camera(self):
        with self.assertRaisesRegex(ValueError, 'exposed'):
            self.validate(self.arms, {'1-C2'})
        r = self.prefix[1]
        candidates = [(dict(r, camera=c, view_id='1-'+c), ('HS', 'upper-left')) for c in ('C2', 'C3')]
        self.assertEqual(lv.strict_candidates([r], {1: candidates}, {'1-C2'}), {0: candidates[1:]})

    def test_normal_isolation_matching(self):
        for k, v in [('group_id', 0), ('group_id', 90), ('category', 'b'), ('camera', 'C3'),
                     ('support_view_ids', ['other']), ('supports', ['other']), ('code', 'PS')]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                changed = deepcopy(self.arms)
                changed[lv.NAMES[2]][0][k] = v
                self.validate(changed)

    def test_full_menu(self):
        for field in lv.base.FIELDS:
            for k in ('prompt', 'answer', 'semantic_answer', 'question_id'):
                with self.subTest(field=field, key=k), self.assertRaisesRegex(ValueError, 'question drift'):
                    changed = deepcopy(self.arms)
                    q = changed[lv.NAMES[2]][0]['questions'][field]
                    q[k] = changed[lv.NAMES[1]][0]['questions'][field][k] if k == 'question_id' else 'wrong'
                    self.validate(changed)

    def test_positive_unchanged(self):
        self.arms[lv.NAMES[2]][1]['loc'] = 'lower-right'
        with self.assertRaisesRegex(ValueError, 'abnormal row drift'):
            self.validate(self.arms)

    def test_route_preserved(self):
        for rows in self.arms.values():
            rows[0], rows[4] = rows[4], rows[0]
        with self.assertRaisesRegex(ValueError, 'replay or route'):
            self.validate(self.arms)

    def test_no_replacement_fallback(self):
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            lv.replace_normals([(self.prefix[0], None)], set(), {}, {})

    def test_selection_and_order(self):
        prefix = self.prefix + [dict(r, category='b', group_id=r['group_id']+24) for r in self.prefix]
        indices = lv.balanced(prefix, range(48), 24)
        self.assertEqual(Counter(prefix[i]['category'] for i in indices), {'a': 12, 'b': 12})
        order = lv.schedule(prefix, indices, 0)
        self.assertEqual(set(indices), set(order))
        self.assertTrue(all(i%3 == j%3 for j, i in enumerate(order)))
        for j in range(0, len(order), 8):
            self.assertEqual(Counter(prefix[i]['visibility'] for i in order[j:j+8]),
                             dict(normal=2, visible=4, invisible=2))
