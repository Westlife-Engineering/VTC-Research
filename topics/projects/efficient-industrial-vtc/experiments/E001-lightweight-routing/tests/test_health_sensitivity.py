from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import health_sensitivity as analysis
from real_eval import timescore


def fixture(number, direction="forward", status="accepted", *, bad=None, timed=0,
            ratio=.92, gpu="GPU-0", invalid_reason=False):
    unit = dict(scope="quick", edge=672, candidate="norm-3", projection="last", suite="wall", shard=0)
    runs, arms = {}, []
    roles = ("full", "candidate") if direction == "forward" else ("candidate", "full")
    for j, role in enumerate(roles):
        protocol = dict(**unit, lengths=list(analysis.LENGTHS), direction=direction, role=role,
                        model="fixture", dtype="bfloat16", attention="sdpa", tf32=False, batch=1,
                        timed=[1, 2], warm=[3])
        directory = Path("/fixture") / str(number) / role
        summary = dict(hostname="gpu41", gpu=gpu, affinity=[16], torch="fixture", pid=2 * number + j,
                       started=number * 10 + j * 3, finished=number * 10 + j * 3 + 1)
        rows = tuple(dict(id=str(k), group=str(k), category="fixture", direction=direction, kind="binary",
                          **{field: str(k) for field in timescore.FROZEN_PROJECTION_FIELDS},
                          prompt_sha256=str(k), rgb_sha256=str(k), route={}, nt=1,
                          e2e=k * (100 if role == "full" else 100 * ratio), ttft=k * 70,
                          peak=20, reserved=30, transient=10, processor_px=[672, 672], decode_ms=0)
                     for k in ((1, 2) if direction == "forward" else (2, 1)))
        runs[role] = {
            n: timescore.Run(directory, protocol, summary, n, rows, role != "full" or n != bad,
                              f"{number:02}-{role}")
            for n in analysis.LENGTHS
        }
        arm_health = {n: dict(clean=run.clean, warning_rows={"warm": 0, "timed": timed if not run.clean else 0})
                      for n, run in runs[role].items()}
        arms.append(dict(role=role, path=str(directory), health=arm_health))
    reason = "ValueError: timing pair rejected: a pair contains an unhealthy arm" if bad is not None else None
    if invalid_reason:
        reason = "launcher failed"
    record = dict(number=number, direction=direction, status=status, ledger_error=reason, arms=arms)
    acceptance = dict(attempt=number, paths=[arm["path"] for arm in arms], device=["gpu41", gpu])
    return record, runs, acceptance


class HealthSensitivityTest(unittest.TestCase):
    def test_first_complete_ignores_health_but_preserves_other_checks(self):
        incomplete = (dict(status="deadline", number=1, direction="forward", arms=[]), {})
        invalid = fixture(2, status="failed", bad=1, invalid_reason=True)
        first = fixture(3, status="failed", bad=1, ratio=.89)
        second = fixture(4, status="failed", bad=0, timed=1, ratio=.70)
        retained = fixture(5, ratio=.92)
        entries = [incomplete, *(entry[:2] for entry in (invalid, first, second, retained))]
        jobs = [rows[0] for _, arms in entries for rows in arms.values()]
        diagnostics, accepted, ledger = analysis.select_attempts(entries, jobs, {
            "unit": {"id": "0000"}, "accepted": {"forward": retained[2]},
        })
        a, b = diagnostics["forward"], accepted["forward"]
        self.assertEqual((a[0]["number"], b[0]["number"]), (3, 5))
        self.assertEqual(ledger["attempt_counts"], {"failed-or-incomplete": 1, "non-health-pair-defect": 1,
                                                    "health-rejected": 2, "accepted": 1})
        self.assertEqual(ledger["health_rejected_by_length"], {0: 1, 1: 1})
        self.assertEqual(ledger["natural_health_of_rejected"],
                         {"rejected-by-other-length": 1, "timed-request-flagged": 1})
        self.assertTrue(analysis.compatible_diagnostic(a[1][0], b[1][0]))
        self.assertEqual(analysis.point_comparison(analysis.point_stats([a[1][0]]),
                                                   analysis.point_stats([b[1][0]])),
                         dict(diagnostic_side_of_0_90="at-or-below", accepted_p50_at_least_10pct=False,
                              crossed_10pct_point=True))
        self.assertIsNone(analysis.point_comparison(analysis.point_stats([a[1][0]]), None))

    def test_cannot_accept_a_batch_with_an_unhealthy_fixed_length(self):
        record, arms, accepted = fixture(1, bad=1)
        with self.assertRaisesRegex(ValueError, "health"):
            analysis.attempt_pairs(record, arms, [rows[0] for rows in arms.values()], accepted)

    def test_health_flags_are_split_at_the_original_workload_offsets(self):
        _, runs, _ = fixture(1, bad=0)
        with TemporaryDirectory() as tmp:
            run = timescore.Run(Path(tmp), runs["full"][0].protocol, {}, 0, runs["full"][0].rows, False)
            path = Path(tmp) / "health-0.json"
            path.write_text(json.dumps(dict(warnings=[[6, 8 | 32], [8, 64]], delta={"sw_power_cap": 0})))
            raw = path.read_bytes()
            job = SimpleNamespace(files={"output/health-0.json": [len(raw), sha256(raw).hexdigest()]})
            health = analysis.health(run, job)
            self.assertEqual(health["warning_rows"], {"warm": 1, "timed": 1})
            self.assertEqual(health["flag_rows_by_bit"], {"warm": {"8": 1, "32": 1}, "timed": {"64": 1}})
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "launcher receipt"):
                analysis.health(run, job)

    def test_checks_timescore_clean_receipts_and_both_direction_points(self):
        first, second = fixture(1), fixture(2, "reverse")
        indexed = {}
        for rec, arms, receipt in (first, second):
            pair = analysis.attempt_pairs(rec, arms, [rows[0] for rows in arms.values()], receipt)[0]
            indexed[pair.full.key[:-1]] = pair
        cluster_draws = timescore.cluster_draws
        with patch.object(timescore, "cluster_draws", side_effect=lambda rows: cluster_draws(rows, repeats=8)):
            source, = timescore.summarize(indexed)
        source = json.loads(json.dumps(source))
        pairs = {(key[-3], key[-1]): pair for key, pair in indexed.items()}
        verified = analysis.verify_accepted(source, pairs)
        self.assertEqual(verified["both"]["requests"], 4)
        self.assertEqual(verified["both"]["e2e"]["p95_ratio"], .92)
        for field in ("candidate_exit_sha256", "gap_seconds"):
            changed = deepcopy(source)
            changed["pairs"][0][field] = "wrong"
            with self.assertRaisesRegex(ValueError, "timescore"):
                analysis.verify_accepted(changed, pairs)
        source["subsets"]["forward"]["binary"]["e2e"]["p95_ratio"] = .50
        with self.assertRaisesRegex(ValueError, "timescore"):
            analysis.verify_accepted(source, pairs)

    def test_history_preserves_original_attempt_and_continuation_owner(self):
        first = dict(number=1)
        repair = dict(number=2)
        state = dict(unit={"id": "0000"}, attempts=[first, repair])
        original = SimpleNamespace(path="original", states={"0000": {"attempts": [first]}}, parent=None)
        carry = SimpleNamespace(path="carry", states={"0000": {"attempts": [first]}}, parent=original)
        leaf = SimpleNamespace(path="repair", states={"0000": state}, parent=carry)
        self.assertEqual([(owner.path, row["number"]) for owner, row in analysis.history(leaf, state)],
                         [("original", 1), ("repair", 2)])

    def test_source_digest_is_verified_before_group_readback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                analysis.source_summary(path, "0" * 64, SimpleNamespace(sha="design"))


if __name__ == "__main__":
    unittest.main()
