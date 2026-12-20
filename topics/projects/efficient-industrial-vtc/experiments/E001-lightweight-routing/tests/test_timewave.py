from contextlib import redirect_stdout
import fcntl
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from ivt.spec import read
from real_eval import timewave
from real_eval.timescore import Run


class TimewaveTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "plan"
        self.calls = []

    def plan(self, **overrides):
        options = dict(scope="quick", candidates=["prefix-3"], gpus=[2], projections=["last"],
                       lengths=[8], run_root=self.base / "runs")
        return timewave.create_plan(self.root, **dict(options, **overrides))

    def arm_result(self, arm, *, rc=0, health=True, failure=None, device="GPU-2"):
        seq = len(self.calls) + 1
        command = arm["command"]
        gpu, tag, scope, candidate, projection, direction, role = command[7:14]
        self.calls.append((direction, role, gpu, tag))
        run_id = f"run-{seq}"
        folder = self.base / "runs" / "E001" / "real-jobs" / run_id
        output = folder / "output"
        output.mkdir(parents=True)
        Path(arm["log"]).write_text(f"START {run_id} {tag} {gpu}\n")
        timewave.store(folder / "request.json", dict(run_id=run_id, index=int(gpu), tag=tag, device=device,
                                                     module="real_eval.timing", experiment="E001"))
        timewave.store(folder / "exit.json", dict(run_id=run_id, rc=rc, conflict=False))
        timing = dict(scope=scope, candidate=candidate, projection=projection, direction=direction, role=role,
                      edge=int(command[command.index("--edge") + 1]), suite=command[command.index("--suite") + 1],
                      shard=int(command[command.index("--shard") + 1]), lengths=[8], model="pinned",
                      dtype="bfloat16", attention="sdpa", tf32=False, batch=1, timed=[], warm=[])
        summary = dict(hostname="gpu41", gpu=device, started=seq * 2, finished=seq * 2 + 1,
                       affinity=[32, 33], pid=seq, torch="2.4.1+cu121", device_name="RTX 3090")
        timewave.store(output / "fake-run.json", dict(protocol=timing, summary=summary, clean=health))
        if failure:
            timewave.store(output / f"{failure}.json", dict(error=failure))
        return rc

    @staticmethod
    def loaded(directory, cohort):
        return [Run(directory=directory, fixed=8, rows=(), **read(directory / "fake-run.json"))]

    def run_unit(self, plan, unit=None, dispatch=None, deadline=None):
        unit = unit or plan["units"][0]
        with patch("real_eval.timescore.read_run", self.loaded), redirect_stdout(StringIO()):
            return timewave.run_unit(self.root, plan, unit, None, -1, deadline,
                                     dispatch=dispatch or (lambda arm, _: self.arm_result(arm)))

    def pairs(self, plan):
        return timewave.read_state(self.root, plan, plan["units"][0])

    def test_explicit_shard_map_and_projection_subset(self):
        plan = self.plan(scope="main", projections=["all"], candidates=["prefix-8", "norm-3"],
                         gpus=[3, 3, 6], shards=[0, 2, 3], lengths=[1, 0])
        self.assertEqual([(u["shard"], u["gpu"]) for u in plan["units"]],
                         [(0, 3), (0, 3), (2, 3), (2, 3), (3, 6), (3, 6)])
        self.assertTrue(all(u["projection"] == "all" and u["lengths"] == [1, 0] for u in plan["units"]))
        self.assertEqual(self.pairs(plan)["status"], "pending")

    def test_calibration_pins_targets_and_curves_to_projection_cards(self):
        scales = ["resize-0.5", "resize-0.67", "resize-0.8", "resize-0.9", "resize-1"]
        with self.assertRaisesRegex(ValueError, "all five"):
            self.plan(scope="cal", candidates=[*scales[:-1], "norm-3"], lengths=None)
        plan = self.plan(scope="cal", candidates=[*scales, "norm-3"], projections=["last", "all"],
                         gpus=[0, 7], lengths=None)
        self.assertEqual({u["gpu"] for u in plan["units"] if u["projection"] == "last"}, {0})
        self.assertEqual({u["gpu"] for u in plan["units"] if u["projection"] == "all"}, {7})
        self.assertTrue(all(u["lengths"] == [8] for u in plan["units"]))

    def test_common_initialization_is_locked_for_every_role(self):
        with self.assertRaisesRegex(ValueError, "672 quick"):
            self.plan(condition=True)
        plan = self.plan(scope="cal", candidates=["resize-0.5"], condition=True)
        unit = plan["units"][0]
        self.assertEqual(unit["setup_full_requests"], 8)
        for direction, roles in timewave.ROLES.items():
            for role in roles:
                self.assertIn("--condition", timewave.timing_args(unit, direction, role))

    def test_unhealthy_pair_retries_both_arms_and_exports_only_accepted_paths(self):
        plan = self.plan()

        def dispatch(arm, _):
            return self.arm_result(arm, health=len(self.calls) != 1)

        self.assertEqual(self.run_unit(plan, dispatch=dispatch), "complete")
        self.assertEqual([d[0] + r[0] for d, r, _, _ in self.calls], ["ff", "fc", "ff", "fc", "rc", "rf"])
        self.assertEqual({gpu for _, _, gpu, _ in self.calls}, {"2"})
        state = self.pairs(plan)
        self.assertEqual([a["status"] for a in state["attempts"]], ["failed", "accepted", "accepted"])
        self.assertIn("unhealthy", state["attempts"][0]["error"])
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(timewave.main(["paths", "--root", str(self.root)]), 0)
        self.assertEqual([Path(path).parent.name for path in out.getvalue().splitlines()],
                         ["run-3", "run-4", "run-5", "run-6"])
        self.assertEqual(self.run_unit(plan), "complete")
        self.assertEqual(len(self.calls), 6)

    def test_transfer_retains_successes_and_requires_all_wall_workers_stopped(self):
        from real_eval.registry import load_wave

        self.root = self.base / "runs/E001/time/original"
        plan = self.plan(scope="main", shards=[0, 1], gpus=[2, 3], retries=0)
        source = self.root
        target = self.root.with_name("repair")
        self.assertEqual(self.run_unit(plan, dispatch=lambda arm, _: self.arm_result(
            arm, health=len(self.calls) >= 2)), "failed")
        before = self.pairs(plan)
        self.assertEqual(set(before["accepted"]), {"reverse"})
        with (self.base / "runs/gpu-3.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                timewave.repair_plan(source, target, 2, carry_unstarted=True)
        self.assertFalse(target.exists())
        updated = timewave.repair_plan(source, target, 2, carry_unstarted=True)
        self.assertEqual(updated["parent"]["unstarted_units"], ["0001"])
        self.assertEqual(set(updated["parent"]["state_sha256"]), {"0000"})
        self.assertEqual(updated["units"], plan["units"])
        self.assertEqual(self.pairs(plan), before)
        self.assertEqual(read(source/"continued.json")["id"], updated["id"])
        with self.assertRaisesRegex(ValueError, "already continued"):
            timewave.repair_plan(source, self.base / "another", 2, carry_unstarted=True)
        self.root = target
        self.assertEqual(self.run_unit(updated), "complete")
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(self.pairs(updated)["accepted"]["reverse"], before["accepted"]["reverse"])
        self.assertEqual(self.run_unit(updated, updated["units"][1]), "complete")
        self.assertEqual(len(self.calls), 10)
        wave = load_wave(target, self.base / "runs", {})
        self.assertEqual(wave.parent.states["0001"]["attempts"], [])
        timewave.store(source / "continued.json", dict(path=str(source)))
        with self.assertRaisesRegex(ValueError, "inconsistent wall"):
            load_wave(target, self.base / "runs", {})

    def test_transfer_rejects_pending_attempts_or_an_interrupted_unit(self):
        plan = self.plan(scope="main", candidates=["prefix-8", "norm-3", "prefix-3"], shards=[0], retries=0)
        self.assertEqual(self.run_unit(plan, dispatch=lambda arm, _: self.arm_result(arm, health=False)), "failed")
        unit = plan["units"][1]
        state = timewave.read_state(self.root, plan, unit)
        for status in ("running", "paused", "pending"):
            state.update(status=status, attempts=[dict(status="failed")])
            timewave.store(timewave.state_path(self.root, unit), state)
            with self.assertRaisesRegex(ValueError, "closed wave"):
                timewave.repair_plan(self.root, self.base / "reject", 2, carry_unstarted=True)
        self.assertFalse((self.root / "continued.json").exists())

    def test_repair_keeps_first_success_and_consumes_only_failed_directions(self):
        plan = self.plan(candidates=["prefix-3", "prefix-8", "norm-3"], retries=0)
        def first(arm, _):
            return self.arm_result(arm, health=len(self.calls) != 1)
        self.assertEqual(self.run_unit(plan, dispatch=first), "failed")
        source = self.root
        self.root = self.base / "repair"
        with self.assertRaisesRegex(ValueError, "closed wave"):
            timewave.repair_plan(source, self.root, 2)
        destination, self.root = self.root, source
        self.assertEqual(self.run_unit(plan, plan["units"][1]), "complete")
        self.assertEqual(self.run_unit(plan, plan["units"][2],
                                       dispatch=lambda arm, _: self.arm_result(arm, rc=1, failure="oom")), "oom")
        original = self.pairs(plan)
        self.root = destination
        new = timewave.repair_plan(source, self.root, 2)
        self.assertEqual(new["units"], plan["units"])
        self.assertNotEqual(new["id"], plan["id"])
        self.assertEqual(new["parent"]["plan_id"], plan["id"])
        before = len(self.calls)
        for unit, wanted in zip(new["units"], ("complete", "complete", "oom"), strict=True):
            self.assertEqual(self.run_unit(new, unit), wanted)
        self.assertEqual([d[0] + r[0] for d, r, _, _ in self.calls[before:]], ["ff", "fc"])
        self.assertEqual(self.pairs(new)["accepted"]["reverse"], original["accepted"]["reverse"])
        self.assertEqual(self.pairs(new)["attempts"][:-1], original["attempts"])
        self.assertEqual(original, timewave.read_state(source, plan, plan["units"][0]))
        with self.assertRaisesRegex(ValueError, "no failed"):
            timewave.repair_plan(destination, self.base / "unused", 1)

    def test_only_replace_whole_unused_or_health_rejected_segment_shards(self):
        plan = self.plan(scope="main", suite="segments", gpus=[2, 2, 2], shards=[0, 1, 2], retries=0)
        self.assertEqual(self.run_unit(plan, dispatch=lambda arm, _: self.arm_result(arm, health=False)), "failed")
        def once(arm, _):
            return self.arm_result(arm, health=len(self.calls) != 5)
        self.assertEqual(self.run_unit(plan, plan["units"][1], dispatch=once), "failed")
        with self.assertRaisesRegex(ValueError, "cannot replace"):
            timewave.repair_plan(self.root, self.base / "illegal", 2, replaced_shards=[1, 2])
        with self.assertRaisesRegex(ValueError, "proper subset"):
            timewave.repair_plan(self.root, self.base / "illegal", 2, replaced_shards=[0, 1, 2])
        child = timewave.repair_plan(self.root, self.base / "new", 2, replaced_shards=[0, 2])
        self.assertEqual(child["units"], plan["units"][1:2])
        self.assertEqual(set(child["parent"]["state_sha256"]), {"0000", "0001"})
        self.assertEqual(child["parent"]["replaced_shards"], [0, 2])
        self.assertIn("reverse", timewave.read_state(self.base / "new", child, child["units"][0])["accepted"])

    def test_oom_preserves_attempt_and_skips_unit(self):
        plan = self.plan()
        dispatch = lambda arm, _: self.arm_result(arm, rc=1, failure="oom")
        self.assertEqual(self.run_unit(plan, dispatch=dispatch), "oom")
        self.assertEqual(self.run_unit(plan), "oom")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.pairs(plan)["attempts"][0]["arms"][0]["run_id"], "run-1")

    def test_bookkeeping_does_not_accept_other_card_or_reuse_other_units(self):
        plan = self.plan(candidates=["prefix-3", "prefix-8"], retries=0)

        def dispatch(arm, _):
            return self.arm_result(arm, device="GPU-different" if len(self.calls) > 1 else "GPU-2")

        self.assertEqual(self.run_unit(plan, dispatch=dispatch), "failed")
        self.assertIn("different physical GPUs", self.pairs(plan)["attempts"][1]["error"])
        self.assertEqual(self.run_unit(plan, unit=plan["units"][1]), "complete")
        self.assertEqual(len({tag for _, _, _, tag in self.calls}), 8)
        self.assertEqual(len(self.pairs(plan)["accepted"]), 1)

    def test_resume_recovers_finished_pair_from_launcher_evidence(self):
        plan = self.plan()

        def depart_after_second_arm(arm, _):
            result = self.arm_result(arm)
            if len(self.calls) == 2:
                raise KeyboardInterrupt
            return result

        with self.assertRaises(KeyboardInterrupt):
            self.run_unit(plan, dispatch=depart_after_second_arm)
        self.assertEqual(self.pairs(plan)["attempts"][0]["status"], "running")
        self.assertEqual(self.run_unit(plan), "complete")
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.pairs(plan)["accepted"]["forward"]["attempt"], 1)

    def test_deadline_preserves_partial_attempt_without_spending_retry(self):
        plan = self.plan(retries=0)
        self.assertEqual(self.run_unit(plan, deadline=time.time() - 1), "paused")
        self.assertFalse(self.calls)
        dispatch = lambda arm, _: self.arm_result(arm, rc=1, failure="deadline")
        self.assertEqual(self.run_unit(plan, dispatch=dispatch), "paused")
        self.assertEqual(self.run_unit(plan), "complete")
        self.assertEqual([a["status"] for a in self.pairs(plan)["attempts"]],
                         ["deadline", "accepted", "accepted"])

    def test_inherited_lease_blocks_independent_launcher(self):
        path = self.base / "lease"
        # A child with the inherited open-file description retains the lock
        # even after the supervisor closes its copy.
        with path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            code = "import sys; print('ready', flush=True); sys.stdin.buffer.read()"
            child = subprocess.Popen([sys.executable, "-c", code], pass_fds=(lease.fileno(),),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.assertEqual(child.stdout.readline(), b"ready\n")
            with path.open("a") as independent, self.assertRaises(BlockingIOError):
                fcntl.flock(independent, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            child.communicate(timeout=5)
        with path.open("a") as independent:
            fcntl.flock(independent, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == "__main__":
    unittest.main()
