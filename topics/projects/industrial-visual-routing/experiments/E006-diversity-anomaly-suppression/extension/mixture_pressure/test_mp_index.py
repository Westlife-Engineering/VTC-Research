"""P43 exact scores for all 19 roles on each registered action."""
import unittest

import numpy as np

import mp_index as ix


class Roles(unittest.TestCase):
    def test_products_and_window_reversal(self):
        rng = np.random.default_rng(43)
        routes = np.array([[0, 1, 2, 0, 1, 2]] * 4, dtype=np.uint8)
        routes[3, 0] = 2
        actions = np.array([2, 6, 7, 7])
        x = dict(line=actions, mask=np.packbits(np.stack((routes > 0, routes == 1), axis=1), axis=2))
        values = rng.standard_normal((routes.shape[1], len(ix.COLUMNS) + len(ix.ADJUST)))
        values[:, 1] = values[:, 0]
        values[2, 3] = -0.
        values[2, 4] = +0.
        part = ix.fold.Product('example', np.arange(len(values)), 3, values,
                               ix.fold.canonical(values), np.zeros(3, np.int8), [], [], {})
        refs, ids, book, _ = ix.product(part, x, 0)
        np.testing.assert_array_equal(part.recover(book[refs]).view(np.uint64),
                                      values[:, :len(ix.REF)].view(np.uint64))
        for j, action in enumerate(actions):
            l, u, b = ix.TRIPLES[action]
            st, one, three, five = ix.WIN
            other = three if action == 7 else five
            names = ix.COLUMNS

            def shifted(origin, target):
                return len(names) + ix.ADJUST.index((origin, target))

            static = ((l, u, b), (l, u, l), (l, l, b), (l, u, u), (l, b, b), (l, b, u),
                      (l, u, st), (l, u, one), (l, u, other), (l, l, l), (u, u, u), (b, b, b),
                      (l, shifted(l, u), shifted(l, b)), (l, u, shifted(st, b)),
                      (l, u, shifted(other, b)))
            expected = []
            for i, branch in enumerate(routes[j]):
                variants = (static[0], static[6], static[0], static[8]) if i < 3 else (
                    static[6], static[0], static[8], static[0])
                choices = [role[branch] for role in (*static, *variants)]
                expected.append(values[i, [names.index(k) if isinstance(k, str) else k for k in choices]])
            np.testing.assert_array_equal(part.recover(book[ids[j]]).view(np.uint64),
                                          np.array(expected).view(np.uint64))

    def test_role_and_joint_equivalence(self):
        roles = np.zeros((2, 5, ix.NR), np.uint32)
        roles[0, :, 3] = [4, 2, 4, 9, 4]
        roles[1, :, 7] = [7, 7, 7, 0, 0]
        index = np.column_stack((np.zeros((2, len(ix.REF)), np.uint32), roles.reshape(2, -1)))
        score, owner, slot = ix.score_groups(index)
        np.testing.assert_array_equal(score[:, 3], [0, 1, 0, 2, 0])
        np.testing.assert_array_equal(score[:, 7], [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(owner[slot], [0, 1, 0, 3, 4])


if __name__ == '__main__':
    unittest.main()
