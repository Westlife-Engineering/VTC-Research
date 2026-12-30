"""Terminal lease tests. The only targets are children started by this test."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import platform
import signal
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e002 import inc_final_gpu as end, inc_account


class Release(unittest.TestCase):
    def test_wrong_scope(self):
        root = Path("/")
        doc = dict(stage="history01",run="/",cards=list(range(8)),jobs=[dict(cmd=["e002.inc_spacing"])]*32)
        for spec in (doc, dict(doc,stage="spacing01",cards=[0,1]),
                     dict(doc,stage="spacing01",jobs=[dict(cmd=["e002.inc_sender"])]*32)):
            with self.assertRaises(ValueError):
                end.FinalGroup(root,spec)

    @unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86-64")
    def test_pidfd(self):
        # Never signal a process discovered by searching the machine.
        for stopped in (False,True):
            c = subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"], start_new_session=True)
            try:
                if stopped:
                    os.kill(c.pid,signal.SIGSTOP)
                    os.waitpid(c.pid,os.WUNTRACED)
                info = end.gpu.process(c.pid)
                self.assertTrue(info)
                with self.assertRaises(ValueError),end.pin(c.pid,(*info[:3],"wrong")):
                    self.fail("changed PID identity")
                with end.pin(c.pid,info) as fd:
                    end.retire(fd,stopped)
                self.assertEqual(c.wait(timeout=5),-signal.SIGTERM)
            finally:
                if c.poll() is None:
                    c.kill()
                    c.wait()

    def test_independent_verification(self):
        root = Path("/")
        scope = dict(host="gpu41",root="/",script_sha=end.BENCH_SHA,supervisor=dict(pid=100,start="t"),
                     cards={str(i):dict(uuid=str(i),controller=i+10,controller_start="x",
                                        workers=[200+i]) for i in range(8)})
        # Other tenants may acquire the released device. A lingering worker may not.
        snap = {i:(str(i),5555,[300+i]) for i in range(8)}
        with patch.object(end.gpu,"snapshot",return_value=snap),patch.object(end.gpu,"is_child",return_value=False),\
             patch.object(end.gpu,"parent",return_value=None),patch.object(end.gpu,"process",return_value=None):
            report=end.absence(root,scope)
            self.assertTrue(report["complete"])
            self.assertEqual(report["cards"]["0"]["other_compute_processes"],1)
            snap[0]=("0",21000,[200])
            with self.assertRaises(ValueError):
                end.absence(root,scope)
            snap[0]=("changed",21000,[])
            with self.assertRaises(ValueError):
                end.absence(root,scope)

    def test_exact_terminal_ledger(self):
        # Simulate the final wave without opening a single real process handle.
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for d in ("logs","config"):
                (root/d).mkdir()
            jobs,events,records = [],[],{}
            stage = "spacing01"
            for k in range(8):
                events.append(dict(event="acquired",card=k,uuid=str(k),benchmark_pid=k+100))
            for j in range(32):
                k,name = j%8,"sample-"+str(j)
                child = root/"work"/stage/name
                path = child/"logs/latest.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(pid=500+j,gpu=k,stage=stage,uuid=str(k),name=name,passed=True,code=0)))
                records[name] = dict(worker_record=str(path.relative_to(root)),job=name,gpu=k,start=float(j),
                                     end=j+.1,worker_s=.1,passed=1,answer_rows=100)
                jobs.append(dict(name=name,cmd=["e002.inc_spacing"],run=str(child)))
                events.extend(dict(event=tag,name=name,card=k,uuid=str(k)) for tag in ("start","end"))
            spec=dict(stage=stage,run=str(root),cards=list(range(8)),jobs=jobs,source_hash="s")
            (root/f"config/{stage}.queue.json").write_text(json.dumps(spec))
            group = end.FinalGroup(root,spec)
            for k in range(8):
                marker = root/f"logs/gpu-{k}-restore.json"
                marker.write_text("dummy")
                group.collect(SimpleNamespace(root=root,card=k,uid=str(k),worker=(k+100,str(k)),recovery=marker,
                                              lock=SimpleNamespace(close=lambda:None)))
            tree=(3,([],1,"S","p"),{k+100:None for k in range(8)})
            snapshot={j:(str(j),24000,[]) for j in range(8)}
            def note(space,ev,**kw):
                events.append(dict(event=ev,**kw))
            with patch.object(end,"identify",return_value=tree),patch.object(end,"retire") as retire, \
                    patch.object(end,"pin",side_effect=lambda p,z:nullcontext(p)), \
                    patch.object(end.gpu,"snapshot",return_value=snapshot),patch.object(end.gpu,"note",note), \
                    patch.object(end.gpu,"parent",side_effect=lambda k,u:None if retire.called else (k+100,str(k))), \
                    patch.object(end.gpu,"process",return_value=None),group:
                group.release()
                self.assertEqual(retire.call_count,9)
                self.assertTrue(end.verify(root)["complete"])
            events.append(dict(event="wave-end",seconds=40,missing=[],errors=[]))
            doc=[dict(event="wave",free_bytes=60_000_000_000),*events]
            log=root/f"logs/{stage}-dispatch.log"
            def save():
                log.write_text("".join(json.dumps(z)+"\n" for z in doc))
            with patch.object(inc_account,"verify_source",return_value=dict(tar_sha256="t")), \
                    patch.object(inc_account,"check_worker",side_effect=lambda r,s,j,e:records[j["name"]]):
                save()
                workers,waves=inc_account.stage_rows(root)
                self.assertEqual(len(workers),32)
                self.assertEqual(waves[0]["restoration"],"released and verified")
                doc[-2]["cards"]["4"]["controller"]=100
                save()
                with self.assertRaises(AssertionError):
                    inc_account.stage_rows(root)

    def test_partial_or_interrupted_restores(self):
        root=Path("/")
        spec=dict(stage="spacing01",run="/",cards=list(range(8)),jobs=[dict(cmd=["e002.inc_spacing"])]*32)
        group=end.FinalGroup(root,spec)
        lease=SimpleNamespace(card=7,lock=SimpleNamespace(closed=False))
        with patch("e002.inc_dispatch.audit") as audit,patch("e002.inc_hold_recover.release") as restore:
            with self.assertRaises(RuntimeError), group:
                group.collect(lease)
                raise RuntimeError("partial")
            restore.assert_called_once_with(lease)
            self.assertEqual(audit.call_args.args[1],[7])


if __name__=="__main__":
    unittest.main()
