import unittest

from publish_r4 import compare


def fixture():
    layouts = {}
    row = dict(group_id='g', view_id='view', modes={'r2': {}, 'wide': {}})
    for route in row['modes']:
        for k in (16, 64):
            case = dict(idx={}, minimum_replacements=1,
                        free_score_sha256='x', projected_score_sha256='x')
            for j, (suffix, label) in enumerate((('', 'r4_free'), ('_project', 'r4_projected'))):
                a = f'k{k}.r4_{route}{suffix}'
                case['idx'][label] = list(range(j, k+j))
                layouts[a] = dict(g=dict(idx=list(range(j, k+j)), view_id='view', score_sha='y'))
            row['modes'][route][str(k)] = case
    return row, layouts


class R4BridgeTests(unittest.TestCase):
    def test_roundoff_is_separate_from_index_drift(self):
        row, layouts = fixture()
        seen, totals = compare([row], layouts)
        self.assertEqual(seen, {'g'})
        self.assertEqual(len(totals), 8)
        self.assertEqual(totals['k64.r4_wide_project']['replacements'], 1)
        self.assertEqual(totals['k64.r4_wide']['score_hash_changes'], 1)
        layouts['k64.r4_wide']['g']['idx'] = list(range(1, 64)) + [97]
        with self.assertRaises(RuntimeError):
            compare([row], layouts)

    def test_duplicate_rejected(self):
        row, layouts = fixture()
        with self.assertRaisesRegex(RuntimeError, 'duplicate'):
            compare([row, row], layouts)
