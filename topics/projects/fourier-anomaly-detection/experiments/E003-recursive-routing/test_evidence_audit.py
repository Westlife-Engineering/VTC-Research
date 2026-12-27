"""Exercise the real file locks only on test-owned paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import control
import evidence_audit as audit


class AuditLock(TestCase):
    def setUp(self):
        temp=TemporaryDirectory(dir=control.R/"tmp")
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        (self.root/"locks").mkdir()
        for obj,name in ((control,"R"),(audit,"R"),(audit,"BASE")):
            change=patch.object(obj,name,self.root)
            change.start()
            self.addCleanup(change.stop)
        self.target=self.root/"closure.json"

    def test_live_shared_job_blocks_terminal_but_not_preview(self):
        with patch.object(audit,"_check",return_value={"ok":1}), control.lock("timing",shared=True):
            self.assertEqual(audit.check(False),{"ok":1})
            with self.assertRaises(BlockingIOError):
                audit.check(True)
        self.assertFalse(self.target.exists())

    def test_timing_forbids_even_preview(self):
        with control.lock("timing"):
            for final in (True,False):
                with self.assertRaises(BlockingIOError):
                    audit.check(final)
        self.assertFalse(self.target.exists())

    def test_terminal_locks_all_the_way_to_receipt(self):
        def inspect(final):
            self.assertTrue(final)
            with self.assertRaises(BlockingIOError):
                with control.lock("timing",shared=True):
                    pass
            return {"ok":2}
        with patch.object(audit,"_check",side_effect=inspect):
            report=audit.check(True)
        self.assertEqual(control.get(self.target),report)
        self.assertFalse(control.occupied("timing"))

    def test_handover_and_stop_are_mandatory(self):
        (self.root/"state").mkdir()
        p=self.root/"state/deadline.json"
        control.put(p,{"deadline_utc":"2026-12-27T07:10:47Z"})
        with patch.object(audit,"LIMIT",control.sha(p)),patch.object(audit,"holding",return_value=True):
            with self.assertRaises(AssertionError):
                audit.check(True)
            (self.root/"state/stop").touch()
            for name in ("workers","scheduler","watcher"):
                with control.lock(name),self.assertRaises(AssertionError):
                    audit.check(True)
            with patch.object(audit,"holding",return_value=False),self.assertRaises(AssertionError):
                audit.check(True)
        self.assertFalse(self.target.exists())

class ArchiveEvidence(TestCase):
    def test_time_bounds_do_not_impute_worker_exit(self):
        self.assertEqual(audit.bound_status([],{},[])["status"],"within_limit")
        released={"x":{"workers":2}}
        v=audit.bound_status(["x","x"],released,[])
        self.assertEqual(v,dict(status="within_limit_with_release_bounds",unbounded={},
                                gpu_hours_basis="lower_bound"))
        self.assertEqual(audit.bound_status(["x","x","y"],released,[])["unbounded"],{"y":1})
        self.assertEqual(audit.bound_status(["x"]*3,released,[])["status"],"unknown")
        self.assertEqual(audit.bound_status(["x"]*2,released,["x"])["status"],"observed_late")

    def test_every_card_known_and_disk_guarded(self):
        cards=[dict(index=i,uuid=str(i),worker=i+10,measure=[i+30],status="holding") for i in range(8)]
        s=dict(cards=cards,supervisor=1,session=control.SESSION,verified=True,watcher=False,
               disks={"a":{"projected":control.FLOOR}})
        self.assertEqual(audit.validate_cards(s,False),["holding"]*8)
        self.assertRaises(AssertionError,audit.validate_cards,s,True)
        cards[3].update(status="worker_waiting",measure=[],poll_pid=13,others=1)
        self.assertEqual(audit.validate_cards(s,False)[3],"worker_waiting")
        cards[3].update(others=0)
        self.assertRaises(AssertionError,audit.validate_cards,s,False)
        cards[3].update(others=1,status="starting")
        self.assertRaises(AssertionError,audit.validate_cards,s,False)
        cards[3].update(status="worker_waiting")
        s["disks"]["a"]["projected"]-=1
        self.assertRaises(AssertionError,audit.validate_cards,s,False)

    def test_source_hash_must_belong_to_declared_run(self):
        x=dict(sources={"example.csv":dict(sha256="h",source="a")})
        bank={"a":{"h"},"b":{"j"}}
        self.assertEqual(audit.trace_manifest("x",x,bank),[("a","h")])
        x["sources"]["example.csv"]["source"]="b"
        self.assertRaises(AssertionError,audit.trace_manifest,"x",x,bank)
