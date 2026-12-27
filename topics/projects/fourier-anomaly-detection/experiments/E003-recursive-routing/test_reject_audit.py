"""Synthetic rejection evidence only. No driver or recorded experiment access."""
from datetime import datetime, timezone
import json
import os
import unittest
from unittest.mock import patch

import health
import reject_audit as audit


UUID, PID = "GPU-FAKE", 1234


def output():
    return dict(uuid=UUID, pid=PID, index=2, checked=[], unknown=[], issues=[])


def cfg():
    return dict(pool="scale", arms=["full", "one"], idle_before_ns=audit.IDLE)


def samples(count):
    rows = []
    for i in range(count):
        r = dict(seq=i, index=2, pid=PID, uuid=UUID, pids=[PID], compute_pids=[PID], graphics_pids=[],
                 mono_ns=(i+1)*audit.IDLE, utc=100+i, temperature=52, power_mw=200000,
                 sm=1750, memory=10000, utilization=83, reasons=1028,
                 counters=dict.fromkeys(health.COUNTERS, 10) if i == 0 else None)
        rows.append(r)
    return rows


def early(rows):
    rows[-1]["reasons"] = 1612
    try:
        audit.fail_on_flag(rows[-1])
    except health.HealthError as e:
        return e.summary


def request(i, rows):
    return dict(id="hidden-image", sha256="fake", request=i, before=i*2+1, after=i*2+2,
                pass_id=-1, arm=cfg()["arms"][i], role="latency_warm", uuid=UUID, pid=PID,
                start_ns=rows[2*i+1]["mono_ns"]+1, end_ns=rows[2*i+2]["mono_ns"]-1)


def monitor():
    return dict(devices=[dict(uuid=UUID, index=2, pids=[PID])], interference=[], live=[0],
                utc=datetime.fromtimestamp(101, timezone.utc).isoformat())


class TestRejectAudit(unittest.TestCase):
    def test_post_trigger_not_persisted(self):
        rows, out = samples(5), output()
        count = audit._health(out, cfg(), rows, early(rows))
        self.assertEqual((count, out["requests"]["completed_inferred"]), (1, 2))
        self.assertEqual(out["trigger"]["planned_arm"], "one")
        self.assertEqual(out["trigger"]["masked"], 72)
        self.assertEqual(out["gaps"]["observed"], 2)
        self.assertIsNone(out["counter"]["delta_us"])
        audit._requests(out, cfg(), rows, [request(0, rows)], [], count, "unobserved")
        self.assertIn("complete_plan_not_observed", out["unknown"])
        for rec in ([], [request(0, rows), request(1, rows)], [dict(request(0, rows), arm="one")]):
            with self.assertRaises(ValueError):
                audit._requests(out, cfg(), rows, rec, [], count, "")
        json.dumps(out, allow_nan=False)

    def test_before_trigger_gap_must_be_included(self):
        rows, out = samples(4), output()
        rows[-1]["mono_ns"] -= 1
        self.assertEqual(audit._health(out, cfg(), rows, early(rows)), 1)
        self.assertEqual(out["trigger"]["boundary"], "before")
        self.assertIn("short_cadence_gap", out["issues"])
        self.assertEqual(out["gaps"]["short"], 1)

    def test_opening_flag_and_policy(self):
        rows, out = samples(1), output()
        self.assertEqual(audit._health(out, cfg(), rows, early(rows)), 0)
        self.assertEqual(out["trigger"]["boundary"], "opening")
        self.assertIsNone(out["rejection_basis"]["cumulative"])
        self.assertIn("no_opening_gap", out["unknown"])
        others = ["GPU-"+str(i) for i in range(7)]
        audit._policy(out, dict(device_priority=others+[UUID]))
        self.assertEqual(out["device_policy"]["rank"], 8)
        with self.assertRaises(ValueError):
            audit._policy(out, dict(device_priority=others, rejected_devices=[UUID]))

    def test_detect_bad_prefix(self):
        for change in (dict(reasons=32), dict(seq=3), dict(pid=5), dict(index=3), dict(uuid="GPU-B"),
                       dict(compute_pids=[5, PID]), dict(graphics_pids=[5]), dict(counters={})):
            rows = samples(5)
            rows[1].update(change)
            with self.assertRaises(ValueError):
                audit._health(output(), cfg(), rows, early(rows))

    def test_legacy_counter_and_instantaneous(self):
        for mask in (32, 0):
            rows, out = samples(230), output()
            rows[3]["reasons"] |= mask
            rows[-1]["counters"] = rows[0]["counters"].copy()
            if not mask:
                rows[-1]["counters"]["hw_power_brake_slowdown"] += 19
            with self.assertRaises(health.HealthError) as caught:
                health.verify(rows, UUID, PID, expected_requests=114)
            logged = audit._health(out, dict(arms=["F"], pool="scale"), rows, caught.exception.summary)
            self.assertEqual(logged, 114)
            self.assertEqual(out["mode"], "full_sequence")
            self.assertEqual(out["counter"]["delta_us"]["hw_power_brake_slowdown"], 0 if mask else 19)
            self.assertEqual(out["trigger"]["boundary"], "before" if mask else "counter_only")
            self.assertEqual(out["gaps"]["observed"], 114)

    def test_reversal_and_telemetry(self):
        self.assertEqual(audit._slot(cfg(), 20), (0, 0, "full"))
        self.assertEqual(audit._slot(cfg(), 124), (1, 51, "full"))
        self.assertEqual(audit._slot(cfg(), 227), (1, 0, "full"))
        log, out = monitor(), output()
        log["devices"][0]["pids"].append(222)
        audit._telemetry(out, [log], samples(3))
        self.assertIn("external_interference", out["issues"])
        audit._telemetry(out, [], samples(3))
        self.assertIn("missing_external_telemetry", out["unknown"])

    def test_interface_and_registered_hash_failure(self):
        run = "20260101T120000Z-gpu41-"+"a"*32
        uri = "ssh://gpu41/no-test-files/runs/"+run
        conf = dict(cfg(), name="TC00b", stage="latency", samples=["latency_warm","scale"], passes=2,
                    device_priority=[UUID]+["GPU-"+str(i) for i in range(7)],
                    max_workers=1, warmup=10, cadence_record="records/T-cadence.md")
        common = dict(run_id=run, samples={}, config_hash=audit._digest(conf), parent_run_ids=[])
        frozen = dict(common, config=conf, snapshot="abc", code={"timing_abort.py": "hash"})
        reg = dict(common, phase="TC00b", stage="latency", status="failed", acceptance={"state":"failed"},
                   artifact_uri=uri, working_tree_hash="abc", hardware={"devices":[UUID]}, gpu_hours=1,
                   evidence=[dict(uri=uri+"/state.json", sha256="wrong")])
        card = dict(uuid=UUID, index=2, pids=[])
        rows = samples(5)
        files = {"queue":frozen, "frozen.json":frozen, "public_register":reg, "register.json":reg,
                 "state.json":dict(name="TC00b", run_id=run, status="failed", gpu_hours=1,
                                   workers=[dict(card=card, pid=PID, seconds=3600, rc=1)]),
                 "telemetry.jsonl":[monitor()]}
        files.update({audit.SHARD+k:v for k,v in {
            "launch.json":dict(card=card, shard=0, shards=1, env={"CUDA_VISIBLE_DEVICES":UUID}),
            "pid.json":dict(pid=PID, shard=0),
            "setup.json":dict(plan="abc", device="RTX 3090", uuid=UUID, pid=PID),
            "health.json":early(rows), "health.jsonl":rows,
            "error.json":dict(oom=False, error="HealthError "+audit.EARLY, trace="HealthError"),
            "warm.jsonl":[request(0, rows)], "timings.jsonl":[]}.items()})

        def fake(out, name, path, **kwargs):
            out["hashes"][name] = audit._digest(files[name])
            return files[name]

        with patch.dict(os.environ, R="/no-test-files"), patch.object(audit, "_read", fake), \
                patch.object(audit.Path, "exists", return_value=False):
            out = audit.inspect_run("TC00b")
            self.assertFalse(out["usable_for_timing"])
            self.assertEqual(out["issues"], ["registered_hash_mismatch:state.json"])
            self.assertNotIn("hidden-image", json.dumps(out, allow_nan=False))
            del files[audit.SHARD+"health.json"]
            self.assertTrue(audit.inspect_run("TC00b")["issues"])
        for tag in ("T00c", "TC00/../", "R19"):
            with self.assertRaises(ValueError):
                audit.inspect_run(tag)


if __name__ == "__main__":
    unittest.main()

