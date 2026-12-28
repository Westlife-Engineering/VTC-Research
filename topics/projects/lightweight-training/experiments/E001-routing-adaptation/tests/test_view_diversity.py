"""Synthetic tests for DScale4. No training cache or model is read."""
from collections import Counter
from copy import deepcopy
from itertools import product
import random
import unittest
from unittest.mock import patch

from lt import view_diversity as vd


def sample(i):
    cat, camera = f"product{i//5%24}", f"C{i%5+1}"
    groups = [f"{cat}/OK/S{s}" for s in (1, 2)]
    views = [f"{g}/ref_{camera}_v.jpg" for g in groups]
    hashes = [vd.key(v) for v in views]
    row = dict(view_id=str(i), group_id=str(i), role="train", visibility="visible",
               category=cat, camera=camera, support_role="train", support_view_ids=views,
               support_group_ids=groups, support_sha256s=hashes,
               supports=[f"zip:///t.zip!{v}#{h}" for v,h in zip(views,hashes,strict=True)],
               questions={"binding": {"unused": True}})
    for field, truth in zip(vd.FIELDS, ("Yes","HS","upper-left"), strict=True):
        names = vd.NAMES[field]
        order = list(names)
        k = i % len(order)
        vd.render(row,field,names,order[k:]+order[:k],truth)
    return row


class DiversityTest(unittest.TestCase):
    def test_cyclic(self):
        row = sample(0)
        for i in range(3):
            replay, plus, minus, second, options = [
                vd.presentation(row,i,arm) for arm in vd.ARMS]
            self.assertEqual(plus,dict(replay,route=vd.ROUTES[(i+1)%3]))
            self.assertEqual(minus,dict(replay,route=vd.ROUTES[(i-1)%3]))
            self.assertEqual(second,dict(replay,supports=row["support_view_ids"][1:]))
            self.assertEqual(options,replay)
        with self.assertRaises(ValueError):
            vd.settings("route")

    def test_support_checks(self):
        rows = [sample(i) for i in range(121)]
        self.assertEqual(vd.minimal_support(rows),rows[:120])
        for field in ("camera", "support_role", "support_group_ids", "support_sha256s"):
            broken = deepcopy(rows)
            if field == "camera":
                broken[0][field] = "C2"
            elif field == "support_role":
                broken[0][field] = "bank"
            else:
                broken[0][field][1] = broken[0][field][0]
            with self.assertRaises(ValueError):
                vd.minimal_support(broken)
        with self.assertRaises(ValueError):
            vd.minimal_support(rows[:119])

    def test_minimum_matches(self):
        for old in product(range(3), repeat=5):
            changed = vd.targets(list(old), 3, 0)
            self.assertEqual(Counter(changed), {0:2,1:2,2:1})
            self.assertEqual(sum(a == b for a,b in zip(old,changed,strict=True)),
                             max(0, old.count(0)-3, old.count(1)-3, old.count(2)-4))

    def test_source_lock(self):
        rows = [sample(i) for i in range(3)]
        with patch.object(vd,"N",len(rows)), patch.object(vd,"REPLAY",vd.rows_hash(rows)):
            result = vd.transform(rows,"replay")
            result[0]["questions"]["vis"]["target"] = -1
            self.assertNotEqual(result,rows)
            for invalid in (rows[:1], rows[::-1], result):
                with self.assertRaisesRegex(ValueError,"locked"):
                    vd.transform(invalid,"options")

    def test_reorder_is_deterministic(self):
        rows = [sample(i) for i in range(vd.WINDOW)]
        original = deepcopy(rows)
        rng = random.getstate()
        changed = vd.reorder(rows)
        self.assertEqual(changed,vd.reorder(rows))
        self.assertEqual(original,rows)
        self.assertEqual(random.getstate(),rng)
        for before,after in zip(rows,changed,strict=True):
            self.assertEqual(before,dict(after,questions=before["questions"]))
            self.assertEqual(before["questions"]["binding"],after["questions"]["binding"])
            for field in vd.FIELDS:
                q,p = before["questions"][field], after["questions"][field]
                self.assertEqual(q["question_id"],p["question_id"])
                self.assertEqual(p["option_ids"][p["letters"][p["target"]]],q["semantic_answer"])
                self.assertNotEqual(q["target"],p["target"])
                self.assertNotEqual(q["prompt"],p["prompt"])

    def test_stream_and_cumulative_balance(self):
        rows = [sample(i) for i in range(vd.N)]
        with patch.object(vd,"REPLAY",vd.rows_hash(rows)):
            arms = vd.audit(rows)
        for name, stats in arms.items():
            self.assertEqual(stats["routes"], dict.fromkeys(vd.ROUTES,768))
            self.assertEqual(stats["changed_support"],vd.N if name=="support2" else 0)
            self.assertEqual(stats["changed_route"],vd.N if name.startswith("route_") else 0)
        self.assertEqual(arms["replay"]["order_hash"],arms["options"]["order_hash"])
        self.assertNotEqual(arms["replay"]["rows_hash"],arms["options"]["rows_hash"])
        stats = arms["options"]["segments"]
        self.assertEqual(len(stats),20)
        self.assertEqual(set(stats["0-288-all"]["type"]["new_letters"].values()), {256})


if __name__ == "__main__":
    unittest.main()
