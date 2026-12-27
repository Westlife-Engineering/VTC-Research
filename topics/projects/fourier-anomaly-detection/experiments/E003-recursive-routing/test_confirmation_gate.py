"""Fixtures only. No requests to any holdout manifest."""
import unittest
from unittest.mock import patch
from contextlib import nullcontext
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import confirmation_gate as gate
import close_confirmation as closure
from confirmation_verify import match_timing, TIMING, ONLY
from stage_confirmation import ANCHORS,design
from control import digest,put,sha
from timing_schedule import sequence as development


class Seal(unittest.TestCase):
    def test_non_native_upper_bound_fails_confirmation(self):
        import json
        import numpy as np
        import test_confirmation_stats as cases
        from confirmation_report import registered_decision
        s=cases.fixture()
        # The Full median point passes exactly. The one-sided upper bound fails.
        row=cases.find(s["ratios"],reference=cases.F)
        row["p50"]["hi"]=np.float64(.91)
        with TemporaryDirectory() as tmp:
            d=registered_decision(Path(tmp),s,dict(**cases.KW,structure=cases.proof(),
                                                    parent_progress="structure"))
            json.dumps(d,allow_nan=False)
            self.assertEqual(d["status"],"unconfirmed")
            self.assertEqual((Path(tmp)/"summary.json").is_file(),True)

    def test_registration_recovery_needs_no_prediction(self):
        from verify_run import closed_review
        with TemporaryDirectory() as path:
            root=Path(path)
            f=dict(config_hash="h",run_id=root.name,code={"verify_run.py":"v"})
            a=root/"audit_files.json"
            put(a,{"log":"h"})
            review=root/"review.json"
            d=dict(name="CB01q",run_id=root.name,hash="h",files_hash=sha(a))
            put(review,dict(verifier="v",details=d))
            state=dict(status="verified",receipt=sha(review),run_id=root.name)
            self.assertEqual(closed_review("CB01q",root,f,state),d)
            put(a,{"log":"changed"})
            with self.assertRaises(AssertionError):
                closed_review("CB01q",root,f,state)

    def test_orders(self):
        arms=["candidate","parent",*ANCHORS]
        d=design(arms,arms[0],arms[1])
        warm=[dict(id="w"+str(i),group_id="wc"+str(i),role="latency_warm") for i in range(10)]
        data=[dict(id=str(i),group_id="g"+str(i),role="B",dataset=("MVTec","VisA")[i%2]) for i in range(200)]
        spec=list(gate.sequence(arms,warm,data,"latency_B"))
        a=[dict(r,role="A") for r in data]
        self.assertEqual(spec,list(development(arms,warm,a,"latency_A")))
        self.assertTrue(all([arms[0],r] in d["pairs"] for r in arms[1:]))
        self.assertEqual([k for k,x in d["budgets"].items() if not x],["Full"])
        for wrong in (a,[*data[1:],data[1]],data[:-1]):
            with self.assertRaises(AssertionError):
                list(gate.sequence(arms,warm,wrong,"latency_B"))

    def test_hash_mismatch(self):
        cfg=dict(name="CB01q",decision="records/CB01.md",samples=["B"],stage="confirmation",level="complete",
                 confirmation="lock",arms=["alpha","beta"])
        locked=dict(batch="B01",version=1,configs={"CB01q":digest(cfg)},key="lock")
        self.assertIs(gate.member(locked,cfg),locked)
        for bad in (dict(arms=["alpha"]),dict(name="CB01s"),dict(level="smoke"),dict(samples=["A"])):
            with self.assertRaises(AssertionError):
                gate.member(locked,{**cfg,**bad})

    def test_marker_requires_verified_bundle(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)
            frozen,opened,closed=(p/x for x in ("bundle","opened","finished"))
            cfg=dict(name="CB01q",stage="confirmation",decision="records/CB01.md",samples=["B"],
                     level="complete",confirmation="lock")
            stub=dict(batch="B01",version=1,configs={"CB01q":digest(cfg)},key="lock",files={},candidate="x")
            with patch.multiple(gate,R=p,E=p,MARK=opened,END=closed,FREEZE=frozen),patch.object(gate.window,"admit"):
                for _ in range(2):
                    with self.assertRaises(PermissionError):
                        gate.check(cfg)
                    put(p/"provenance/assets.json",{"env":1})
                    put(frozen,dict(**stub,environment=sha(p/"provenance/assets.json")))
                put(opened,dict(key="lock",deadline=gate.window.END,lock=sha(frozen),candidate="x",batch="B01"))
                self.assertEqual(gate.check(cfg),gate.get(frozen))
                put(frozen,dict(**stub,environment="modified"))
                with self.assertRaises(AssertionError):
                    gate.check(cfg)
                put(closed,dict(done=True))
                with self.assertRaises(PermissionError):
                    gate.check(cfg)

    def test_request_identity(self):
        row=dict(arm="x",branch="L",id="sample",role="B",score=1.,signals={"x":2.})
        timing=dict(row,**dict.fromkeys(TIMING,0))
        quality=dict(row,**dict.fromkeys(ONLY,None))
        match_timing(timing,quality)
        for key,bad in (("arm","y"),("branch","H"),("score",2.),("role","A"),("signals",{})):
            with self.assertRaises(AssertionError):
                match_timing(timing,dict(quality,**{key:bad}))
        with self.assertRaises(AssertionError):
            match_timing(dict(timing,pass_id=1),quality)


class Terminal(unittest.TestCase):
    """Mock registration receipts under a temporary directory, never an actual input."""
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.r=root/"r"
        self.e=root/"e"
        self.end=self.r/"state/closed"
        stub=patch.multiple(gate,R=self.r,E=self.e,MARK=self.r/"state/opened",
                            FREEZE=self.e/"lock",END=self.end,
                            lock=lambda *args,**kwargs:nullcontext(),occupied=lambda key:False)
        stub.start()
        self.addCleanup(stub.stop)
        admission=patch.object(gate.window,"admit")
        self.admit=admission.start()
        self.addCleanup(admission.stop)
        put(self.r/"support",dict(k=1))
        put(self.r/"provenance/assets.json",dict(version="example"))
        self.assets={str(self.r/"support"):sha(self.r/"support")}
        self.cfg={}
        entry=dict(candidate="a")
        for name,roles in gate.ROLES.items():
            cfg=dict(name=name,decision="records/CB01.md",samples=roles,confirmation="fixed")
            if name in gate.SCORES:
                cfg.update(kind="score-only",program="confirmation_report.py",entry=entry,
                           parents=list(gate.READS[name]),
                           outputs=["summary.json","decision.json","audit.json"])
            else:
                cfg.update(assets=["support"])
                if name=="CB01q":
                    cfg.update(stage="confirmation",level="complete")
                else:
                    cfg.update(stage="latency",pool="latency_B",quality={"x":"CB01q"})
            self.cfg[name]=cfg
        self.seal=dict(key="fixed",entry=entry,candidate="a",batch="B01",version=1,
                       assets=self.assets,environment=sha(self.r/"provenance/assets.json"),
                       files={},configs={k:digest(v) for k,v in self.cfg.items()})
        put(gate.FREEZE,self.seal)
        put(gate.MARK,dict(key="fixed",deadline=gate.window.END,lock=sha(gate.FREEZE),
                           candidate="a",batch="B01"))

    def register(self,name,root,status,key,files,acceptance=None):
        evidence=[dict(uri="ssh://gpu41"+str(root/k),sha256=sha(root/k)) for k in files]
        record=dict(phase=name,status=status,config_hash=key,run_id=root.name,
                    evidence=evidence,acceptance=acceptance)
        put(root/"register.json",record)
        put(self.e/"results/runs"/(root.name+".json"),record)

    def gpu(self,name,status,*,oom=False):
        root=self.r/"runs"/("gpu-"+name)
        key=digest(self.cfg[name])
        obj=dict(config=self.cfg[name],config_hash=key,run_id=root.name,assets=self.assets,
                 environment=self.seal["environment"])
        if name in ("CB01t","CB01tr"):
            obj["parent_run_ids"]=["gpu-CB01q"]
        put(root/"frozen.json",obj)
        put(self.r/"queue"/(name+".json"),obj)
        state=dict(run_id=root.name,status=status,workers=[dict(rc=int(status=="failed"))])
        files=["frozen.json","state.json"]
        if status=="verified":
            put(root/"review.json",dict(synthetic=True))
            state["receipt"]=sha(root/"review.json")
            files.append("review.json")
        put(root/"state.json",state)
        if status=="failed":
            put(root/gate.TIMING_ERROR,dict(oom=oom))
            if name=="CB01t":
                files.append(gate.TIMING_ERROR)
        self.register(name,root,"passed" if status=="verified" else status,key,files)
        return root

    def score(self,name="SCB01",*,passed=True,decision="confirmed"):
        root=self.r/"runs"/("cpu-"+name)
        cfg=self.cfg[name]
        key=digest([cfg,{}, {}, {}])
        state=dict(name=name,config=cfg,config_hash=key,run_id=root.name,code={},receipts={},
                   environment=self.seal["environment"],samples={},parents=[])
        put(root/"study.json",state)
        status="passed" if passed else "failed"
        outputs={}
        if passed:
            put(root/"out/decision.json",dict(split="B",candidate="a",status=decision,
                                              confirmed=decision=="confirmed"))
            put(root/"out/summary.json",dict(synthetic=True))
            put(root/"out/audit.json",dict(split="B",opened=sha(gate.MARK),freeze=sha(gate.FREEZE),
                parents=[],receipts={},samples={},code={},
                outputs={k:sha(root/"out"/k) for k in cfg["outputs"] if k!="audit.json"}))
            outputs={"out/"+k:dict(sha256=sha(root/"out"/k)) for k in cfg["outputs"]}
        put(root/"receipt.json",dict(outputs=outputs,config_hash=key,run_id=root.name,status=status,
                                     rc=0 if passed else 1,error=None if passed else "synthetic error"))
        receipt=sha(root/"receipt.json")
        self.register(name,root,status,key,["study.json","receipt.json"],
                      dict(receipt=receipt,summary=outputs.get("out/summary.json")))
        put(self.r/"analyses"/(name+".json"),dict(status=status,run_id=root.name,receipt=receipt))
        return root

    def claim(self,name):
        cfg=self.cfg[name]
        root=self.r/"runs"/("cpu-"+name)
        receipts={t:sha(self.r/"runs"/("gpu-"+t)/"review.json") for t in cfg["parents"]}
        put(root/"study.json",dict(config=cfg,run_id=root.name,receipts=receipts,
                                   parents=["gpu-"+t for t in cfg["parents"]]))
        put(self.r/"analyses"/(name+".json"),dict(status="running",pid=os.getpid(),run_id=root.name))
        return root

    def test_no_generic_reader(self):
        import study
        with patch.object(study,"state_for",side_effect=AssertionError("unscoped parent read")):
            for tag in gate.ROLES:
                with self.assertRaises(PermissionError):
                    study.info(tag)
                with self.assertRaises(PermissionError):
                    study.select_paths([tag],scope={"name":"A-only"})
                with self.assertRaises(PermissionError):
                    study.path_for(tag,"out/cases.jsonl")

    def test_blind_timing_then_authorized_quality_join(self):
        root=self.gpu("CB01q","verified")
        scope=self.cfg["CB01t"]
        for status in ("ready","running","verified"):
            self.gpu("CB01t",status)
            with self.assertRaises(PermissionError):
                gate.parent_input("CB01q",scope)
        self.gpu("CB01t","needs-review")
        self.assertEqual(gate.parent_input("CB01q",scope)[0],root)
        for wrong in (dict(quality={}),dict(confirmation="other")):
            with self.assertRaises(AssertionError):
                gate.parent_input("CB01q",{**scope,**wrong})
        with self.assertRaises(PermissionError):
            gate.parent_input("CB01t",scope)
        with self.assertRaises(PermissionError):
            gate.parent_input("CB01q",scope,metadata=True)

    def test_timing_join_uses_registered_source(self):
        import study
        source=self.gpu("CB01q","verified")
        self.gpu("CB01t","needs-review")
        folder=source/"attempt-001/shard-00"
        file=folder/"predictions.jsonl"
        put(file,dict(synthetic=True))
        put(folder/"done.json",dict(run_id=source.name,files={str(file):dict(sha256=sha(file))}))
        put(source/"audit_files.json",{"attempt-001/shard-00/done.json":sha(folder/"done.json")})
        put(source/"review.json",dict(details=dict(files_hash=sha(source/"audit_files.json"))))
        state=gate.get(source/"state.json")
        state.update(receipt=sha(source/"review.json"))
        put(source/"state.json",state)
        frozen=gate.get(source/"frozen.json")
        self.register("CB01q",source,"passed",frozen["config_hash"],
                      ["frozen.json","state.json","review.json"])
        with patch.multiple(study,E=self.e,FROZEN=self.r/"queue"), \
             patch.object(study,"state_for",return_value=(source,frozen,state)):
            paths=study.select_paths(["CB01q"],scope=self.cfg["CB01t"])
            self.assertEqual(paths,[str(file)])
            put(file,dict(synthetic="drift"))
            with self.assertRaises(AssertionError):
                study.select_paths(["CB01q"],scope=self.cfg["CB01t"])

    def test_preclaim_metadata_then_scoped_scoring(self):
        scope=self.cfg["SCB01"]
        roots=[self.gpu(t,"verified") for t in scope["parents"]]
        for t,root in zip(scope["parents"],roots,strict=True):
            self.assertEqual(gate.parent_input(t,scope,metadata=True)[0],root)
            with self.assertRaises(PermissionError):
                gate.parent_input(t,scope)
        run=self.claim("SCB01")
        for t,root in zip(scope["parents"],roots,strict=True):
            self.assertEqual(gate.parent_input(t,scope)[0],root)
            with self.assertRaises(PermissionError):
                gate.parent_input(t,scope,metadata=True)
        with self.assertRaises(PermissionError):
            gate.parent_input("CB01tr",scope)
        with patch.object(gate.os,"getpid",return_value=-1),patch.object(gate.os,"getppid",return_value=-2):
            with self.assertRaises(PermissionError):
                gate.parent_input("CB01q",scope)
        job=gate.get(run/"study.json")
        job["receipts"]["CB01t"]="wrong"
        put(run/"study.json",job)
        with self.assertRaises(AssertionError):
            gate.parent_input("CB01t",scope)
        put(run/"receipt.json",dict(synthetic=True))
        with self.assertRaises(PermissionError):
            gate.parent_input("CB01q",scope)

    def test_separate_oom_path(self):
        q=self.gpu("CB01q","verified")
        self.gpu("CB01t","failed",oom=True)
        self.gpu("CB01tr","needs-review")
        self.assertEqual(gate.parent_input("CB01q",self.cfg["CB01tr"])[0],q)
        tr=self.gpu("CB01tr","verified")
        scope=self.cfg["SCB01r"]
        self.assertEqual(gate.parent_input("CB01tr",scope,metadata=True)[0],tr)
        self.claim("SCB01r")
        self.assertEqual(gate.parent_input("CB01q",scope)[0],q)
        self.assertEqual(gate.parent_input("CB01tr",scope)[0],tr)
        with self.assertRaises(PermissionError):
            gate.parent_input("CB01t",scope)
        with self.assertRaises(PermissionError):
            gate.parent_input("CB01q",self.cfg["SCB01"])

    def test_terminal_tables_only(self):
        import confirmation_report as report
        import reference_tables
        import study
        root=self.score()
        with self.assertRaises(PermissionError):
            gate.closed_report("SCB01")
        closure.close("SCB01")
        self.admit.side_effect=RuntimeError("no new work")
        with self.assertRaises(PermissionError):
            gate.closed_report("SCB01r")
        with patch.object(reference_tables,"E",self.e):
            tables=report._terminal_tables("SCB01")
        self.assertEqual(tables.source("SCB01","summary.json"),dict(synthetic=True))
        for wrong in ("cases.jsonl","audit.json","../study.json"):
            with self.assertRaises(PermissionError):
                tables.source("SCB01",wrong)
        with self.assertRaises(PermissionError):
            tables.source("SCB01r","summary.json")
        with self.assertRaises(PermissionError):
            study.path_for("SCB01","out/events.csv")
        put(root/"out/summary.json",dict(corrupted=True))
        with self.assertRaises(AssertionError):
            tables.source("SCB01","summary.json")
        self.admit.assert_not_called()

    def test_terminal_event_projection(self):
        import confirmation_report as report
        import reference_tables
        root=self.r/"synthetic"
        (self.e/"results").mkdir(parents=True,exist_ok=True)
        f=root/"out/events.csv"
        f.parent.mkdir(parents=True)
        f.write_text("id,edge,request,arm,pass_id,utc,temperature,sm,power_mw,masked,ms\n"
                     "hidden,pre,2,x,0,utc,60,1600,300000,8,15\n")
        signed={"out/events.csv":dict(sha256=sha(f))}
        with patch.object(gate,"closed_report",return_value=(root,signed)),patch.object(reference_tables,"E",self.e):
            row,=report._terminal_tables("SCB01").source("SCB01","events.csv")
        self.assertEqual(row["edge"],"pre")
        self.assertNotIn("id",row)
        self.assertNotIn("hidden",row.values())

    def test_assets(self):
        cfg=self.cfg["CB01q"]
        gate.verify_assets(cfg,self.assets)
        for altered in ({},dict(self.assets,extra="new"),dict.fromkeys(self.assets,"changed")):
            with self.assertRaises(AssertionError):
                gate.verify_assets(cfg,altered)

    def test_precheck_does_not_admit_direct_worker(self):
        gate._phase(self.seal,"CB01q")
        for name in ("CB01q","SCB01"):
            with self.assertRaises(PermissionError):
                gate._phase(self.seal,name,reading=True)
        self.gpu("CB01q","ready")
        gate._phase(self.seal,"CB01q")
        with self.assertRaises(PermissionError):
            gate._phase(self.seal,"CB01q",reading=True)

    def test_registered_decision_is_permanent(self):
        self.score()
        with self.assertRaises(PermissionError):
            gate.check(self.cfg["SCB01"])
        self.admit.reset_mock()
        put(self.r/"state/stop",dict(reason="done"))
        self.admit.side_effect=RuntimeError("no work after stop")
        result=closure.close("SCB01")
        self.assertEqual(result["status"],"confirmed")
        self.assertEqual(result,closure.close("SCB01"))
        self.assertEqual(result,closure.close(incomplete="stopped"))
        self.admit.assert_not_called()
        self.admit.side_effect=None
        with self.assertRaises(PermissionError):
            gate.check(self.cfg["CB01q"])
        with self.assertRaises(AssertionError):
            closure.close("SCB01r")

    def test_corrupt_decision_rejected(self):
        root=self.score()
        put(root/"out/decision.json",dict(split="B",candidate="other",status="confirmed",confirmed=True))
        with self.assertRaises(AssertionError):
            closure.close("SCB01")
        self.assertFalse(self.end.exists())

    def test_score_failure(self):
        self.score(passed=False)
        result=closure.close("SCB01")
        self.assertEqual((result["registered"],result["status"]),("failed","incomplete"))

    def test_scientific_failure_is_not_execution_failure(self):
        self.score(decision="failed")
        result=closure.close(incomplete="stop")
        self.assertEqual((result["registered"],result["status"]),("passed","failed"))

    def test_active_lease_and_unresolved_claim(self):
        path=self.r/"analyses/SCB01.json"
        put(path,dict(status="running",pid=os.getpid(),run_id="s"))
        gate.check(self.cfg["SCB01"])
        with self.assertRaises(PermissionError):
            gate.check(self.cfg["SCB01r"])
        with self.assertRaises(RuntimeError):
            closure.close(incomplete="unresolved")
        with patch.object(gate,"occupied",return_value=True),self.assertRaises(RuntimeError):
            closure.close("SCB01")
        self.assertFalse(self.end.exists())

    def test_single_retry(self):
        self.gpu("CB01q","verified")
        self.gpu("CB01t","failed",oom=True)
        gate.check(self.cfg["CB01tr"])
        gate._phase(self.seal,"CB01tr")
        with self.assertRaises(PermissionError):
            gate._phase(self.seal,"CB01t")
        with self.assertRaises(RuntimeError):
            closure.close("CB01t")
        self.assertFalse(self.end.exists())
        self.gpu("CB01tr","failed",oom=True)
        result=closure.close("CB01tr")
        self.assertEqual(result["status"],"incomplete")

    def test_non_oom_is_terminal(self):
        self.gpu("CB01t","failed")
        with self.assertRaises(AssertionError):
            gate.check(self.cfg["CB01tr"])
        self.assertEqual(closure.close("CB01t")["status"],"incomplete")

    def test_abandon_after_stop(self):
        put(self.r/"state/stop",dict(reason="end"))
        self.admit.side_effect=RuntimeError("no work after stop")
        with self.assertRaises(RuntimeError):
            gate.check(self.cfg["CB01q"])
        self.assertFalse(self.end.exists())
        closed=closure.close(incomplete="end")
        self.assertEqual((closed["status"],closed["cause"]),("incomplete","stop"))

    def test_abandon_after_deadline_records_unused_retry(self):
        self.gpu("CB01q","verified")
        self.gpu("CB01t","failed",oom=True)
        with patch.object(gate.window,"EPOCH",0):
            closed=closure.close(incomplete="deadline")
        self.assertEqual((closed["status"],closed["cause"]),("incomplete","deadline"))
        self.assertEqual(closed["stages"]["CB01t"]["state"],"failed")
        with self.assertRaises(PermissionError):
            gate.check(self.cfg["CB01tr"])

    def test_changed_run_state_cannot_admit_retry(self):
        root=self.gpu("CB01t","failed",oom=True)
        f=root/"state.json"
        put(f,{**gate.get(f),"workers":[dict(rc=0)]})
        with self.assertRaises(AssertionError):
            gate.check(self.cfg["CB01tr"])

    def test_unsigned_oom_cannot_admit_retry(self):
        root=self.gpu("CB01t","failed")
        put(root/gate.TIMING_ERROR,dict(oom=True))
        with self.assertRaises(AssertionError):
            gate.check(self.cfg["CB01tr"])
        (root/gate.TIMING_ERROR).unlink()
        with self.assertRaises(AssertionError):
            gate.check(self.cfg["CB01tr"])


if __name__=="__main__":
    unittest.main()
