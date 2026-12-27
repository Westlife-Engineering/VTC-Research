"""Static contracts for R94, TA04 and TA05. No devices, data or run directory."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import overlap_check as r94
import stage_overlap as stage
import stage_overlap_timing as builder
from overlap_verify import ARMS, PARENT
from test_overlap_verify import fixture
import timing_path_overlap as checks


class Intervention(unittest.TestCase):
    def test_setup(self):
        base=dict(code=["simple_medoid.py"],assets=[],cpu_parents=["D22","G66"])
        with patch.object(stage,"locked",return_value=base),patch.object(stage,"setup") as register:
            stage.stage("R94s","smoke")
            args,opts=register.call_args
            cfg=dict(opts,name=args[0],requires=args[1],arms=args[2],code=opts["extra"]+["overlap_path.py"],
                     max_workers=opts["workers"],round="R94",model="cc594898137f460bfe9f0759e9844b3ce807cfb5",
                     size=672,dtype="BF16",backend="sdpa",tf32=False,
                     readout="all; FP32 log_softmax Yes 9454 - No 2753")
            r94.validate(cfg)
            for wrong in (dict(k=576),dict(cache_run="old"),dict(extensions={}),dict(samples=["calibration"]),
                          dict(max_workers=8),dict(arms=ARMS[:3]),dict(audit=False)):
                with self.assertRaises(AssertionError):
                    r94.validate({**cfg,**wrong})

    def test_real_request_boundary(self):
        from online import Online
        machine=Online.__new__(Online)
        machine.taps={ARMS[2]:(8,16,24)}
        machine.k=192
        obj=Mock()
        host,image,prepared,chosen,answer=object(),object(),object(),object(),object()
        order,details=list(range(192)),dict(branch="H")
        obj.route.return_value=prepared,order,details
        machine.source={("product",ARMS[2]):obj}
        machine.ext={ARMS[2]:SimpleNamespace(__name__="overlap_path")}
        with patch("online.prepare",side_effect=AssertionError("double or late prepare")), \
             patch("online.canonical",return_value=chosen) as canon, \
             patch("online.score",return_value=answer) as score:
            result=machine.request(host,image,"product",ARMS[2])
        self.assertEqual(result,(prepared,chosen,details,answer))
        obj.route.assert_called_once_with(host,image,192)
        canon.assert_called_once_with(order,prepared,192)
        score.assert_called_once_with(host,prepared,chosen)

    def test_timing(self):
        for scale in ("Full","resize532","resize616"):
            refs=dict.fromkeys(ARMS,dict(chosen=scale))
            arms,pairs=builder.structure(refs)
            self.assertEqual(len(arms),12+int(scale!="Full"))
            self.assertIn(scale,arms)
            self.assertEqual(len(pairs),len(set(pairs)))
            q,tags=builder.sources(arms,"R94")
            for a in ARMS:
                self.assertTrue((a,PARENT) in pairs)
                self.assertTrue(all((a,b) in pairs for b in [*builder.CONTROLS,scale]))
                self.assertEqual(q[a],"R94")
            self.assertEqual(q[PARENT],"R69")
            self.assertEqual(len([p for p in pairs if set(p)<=set(ARMS)]),6)
            self.assertEqual(set(tags),set(q.values()))

    def test_missing(self):
        refs={a:dict(chosen="resize532") for a in ARMS}
        source=builder.R/"runs/scale"
        job=dict(config=dict(pool="scale",targets=ARMS))
        with patch.object(builder,"state_for",return_value=(source,job,dict(status="verified"))), \
             patch.object(builder,"scales",return_value=refs),patch.object(builder,"setup") as stage_gpu, \
             patch.object(builder,"paired") as stage_cpu,patch.object(builder,"FROZEN",source/"empty"):
            builder.missing()
            self.assertEqual(stage_gpu.call_count,3)
            for call in stage_gpu.call_args_list:
                self.assertEqual(call.kwargs["scale_targets"],sorted(ARMS))
                self.assertEqual(call.kwargs["decision"],builder.DOC)
                self.assertEqual(call.kwargs["scale_parent"],"TA04")
            self.assertEqual(stage_cpu.call_count,1)

    def test_receipts(self):
        k,meta,q,t,p=fixture()
        d=dict(n=12,bank="b"*64,normal="old",ids=["x"],local_sha="sig",
               fields={u:{"methods":{"typical":u}} for u in ("layer8","layer16","layer24")})
        g=dict(n=12,normal="a"*64,rules={"uen":{"mad":{"cut":32.}}})
        data={k:d},{k:{"typical":g}},"c"*64
        sig=r94.digest(dict(source=d["bank"],normal=d["normal"],ids=d["ids"],
                            local=d["local_sha"],typical=list(d["fields"])))
        with patch.object(checks,"_receipts",return_value=data):
            for a in ARMS:
                for r in (meta[a],q[a],t[a]):
                    r["bank_signature"]=sig
                checks.check_library(a,k,meta[a])
                checks.check_request(t[a],meta[a],product=k)
                checks.match_path(t[a],q[a])
            with self.assertRaises(AssertionError):
                checks.check_library(a,k,dict(meta[a],source="e"*64))
            g["rules"]["uen"]["mad"]["cut"]+=.125
            with self.assertRaises(AssertionError):
                checks.check_request(t[a],meta[a],product=k)
        bykey={("one",a):r for a,r in t.items()}
        bykey[("one",PARENT)]=dict(p,bank_signature=sig)
        checks.check_same(bykey,[*ARMS,PARENT])
        bad=deepcopy(bykey)
        bad["one",ARMS[1]]["yes"]=.5
        with self.assertRaises(AssertionError):
            checks.check_same(bad,ARMS)


if __name__=="__main__":
    unittest.main()
