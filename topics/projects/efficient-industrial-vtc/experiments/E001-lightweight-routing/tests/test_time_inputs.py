from pathlib import Path
import unittest
from unittest.mock import patch

from real_eval import time_inputs as source


class TimingInputTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual([len(source.expected(k)) for k in source.PANELS], [16, 42, 64, 184, 368])
        self.assertLess(source.expected("planning"), source.expected("wall"))
        self.assertLess(source.expected("wall"), source.expected("main"))
        self.assertEqual({k[-2:] for k in source.expected("planning")}, {("last", "wall")})

    def test_rejected_movements(self):
        unit = dict(scope="quick", edge=672, shard=0, gpu=3, suite="wall", candidate="prefix-8", projection="last")
        failure = dict(status="failed", error="a pair contains an unhealthy arm")
        state = dict(accepted={}, status="failed", attempts=[failure] * 24)
        self.assertTrue(source.replaced(unit, state))
        self.assertFalse(source.replaced({**unit, "candidate": "vs-8"}, state))
        self.assertFalse(source.replaced(unit, {**state, "accepted": {"forward": {}}}))
        self.assertFalse(source.replaced(unit, {**state, "attempts": [failure] * 23}))
        self.assertFalse(source.replaced(unit, {**state, "attempts": [failure] * 23 + [dict(status="oom")]}))
        unit.update(scope="main", suite="segments", gpu=5)
        self.assertTrue(source.replaced(unit, dict(accepted={}, status="pending", attempts=[])))
        self.assertFalse(source.replaced({**unit, "suite": "wall"}, state))

    @staticmethod
    def completed(root, plan, unit):
        attempts, accepted = [], {}
        for d, roles in (("forward", ("full", "candidate")), ("reverse", ("candidate", "full"))):
            arms = [dict(role=r, directory=str(root / unit["id"] / d / r)) for r in roles]
            number = len(attempts) + 1
            attempts.append(dict(direction=d, status="accepted", number=number, finished_at=1, arms=arms))
            accepted[d] = dict(attempt=number, paths=[a["directory"] for a in arms])
        return dict(plan_id=plan["id"], unit=unit, status="complete", attempts=attempts, accepted=accepted)

    def test_primary_uses_only_full_planning_matrix(self):
        keys = sorted(source.expected("wall"))
        units = [dict(id=str(i), scope=s, edge=e, shard=t, gpu=t, candidate=a, projection=p, suite=m,
                      lengths=[1, 8, 0], setup_full_requests=8) for i, (s, e, t, a, p, m) in enumerate(keys)]
        plan = dict(id="a", units=units)
        root = Path("/fixture")
        with patch.object(source, "read_plan", return_value=plan), patch.object(
                source, "read_state", self.completed):
            self.assertEqual(len(source.collect("planning", [root])), 256)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                source.collect("planning", [root, root])
            plan["units"] = [u for u in units if u["candidate"] != "norm-8"]
            with self.assertRaisesRegex(ValueError, "missing"):
                source.collect("planning", [root])
