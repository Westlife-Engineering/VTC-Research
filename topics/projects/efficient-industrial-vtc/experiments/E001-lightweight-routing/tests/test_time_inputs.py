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
        with patch.object(source, "verify_pair"), patch.object(source, "read_plan", return_value=plan), patch.object(
                source, "read_state", self.completed):
            self.assertEqual(len(source.collect("planning", [root])), 256)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                source.collect("planning", [root, root])
            plan["units"] = [u for u in units if u["candidate"] != "norm-8"]
            with self.assertRaisesRegex(ValueError, "missing"):
                source.collect("planning", [root])

    def test_verify_pair_requires_real_device_and_affinity(self):
        from types import SimpleNamespace
        job = SimpleNamespace(request=dict(device="A"), context=dict(affinity=[3, 4]))
        pair = dict(arms=[{}, {}])
        with patch.object(source, "owner"), patch.object(source, "timing_arm", return_value=({}, job)):
            args = (Path(), {"run_root": "/"}, {}, pair)
            source.verify_pair(*args, {"device": ["gpu41", "A"]})
            with self.assertRaisesRegex(ValueError, "device"):
                source.verify_pair(*args, {"device": ["gpu41", "B"]})

    def test_reconcile_catches_changed_receipts_and_duplicate_slots(self):
        groups = []
        for c in source.TARGETS:
            for n in source.LENGTHS:
                pairs = [dict(shard=s, direction=d, gpu=["gpu41", str(s)],
                              full=f"/{c}/{s}/{d}/f", candidate=f"/{c}/{s}/{d}/c",
                              full_exit_sha256=f"f{c}{s}{d}", candidate_exit_sha256=f"c{c}{s}{d}")
                         for s in range(4) for d in source.DIRECTIONS]
                groups.append(dict(scope="main", edge=672, projection="last", suite="wall", candidate=c,
                                   complete=True, missing=[], fixed=n, pairs=pairs))
        summary = {"issues": [], "pair_groups": groups}
        self.assertEqual(len(source.planning_receipts(summary)), 128)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            source.planning_receipts(dict(summary, pair_groups=groups + groups[:1]))
        groups[0]["pairs"][0]["candidate_exit_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "workloads"):
            source.planning_receipts(summary)
