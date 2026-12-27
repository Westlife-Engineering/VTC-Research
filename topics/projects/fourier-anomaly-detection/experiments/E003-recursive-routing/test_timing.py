"""Synthetic checks of pairing, scale selection, positioning evidence and timing rejection."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import copy
import os

from control import append,get,put,sha,digest
from timing_schedule import SIZES,edge,choose_scale,sequence
from timing_verify import check_row,match,check_timing,scale_gaps
from test_health import synthetic,UUID,PID
from health import verify


def sources(n,role):
    return [dict(id=f"{role}-{i}",group_id=f"{role}-gid-{i}",sha256="a"*64,role=role,label=False,
                 product="bottle",dataset=("VisA" if i%2 else "MVTec")) for i in range(n)]


def fake_record(s,arm,j=0):
    side=edge(arm)//28
    index=[] if arm in SIZES else list(range(192))
    value=dict(arm=arm,id=s["id"],sha256=s["sha256"],role=s["role"],action=arm,branch="single",x=None,steps=0,
               pass_id=j,yes=-2,no=-1,score=-1,k=len(index) or side**2,selected=index,
               grid=[side,side],n=side**2,text_rows=37,peak_bytes=123,reserved_bytes=456,
               bank_bytes=0,all_products_bytes=0,start_ns=0,end_ns=1000000,ms=1.0)
    return dict(**value,**dict.fromkeys(("ids_hash","mask_hash","position_hash","position_hash_full","visual_hash"),"a"*64))


class TimingTests(TestCase):
    def test_order(self):
        arms=["Full","ag","resize532","ff","P61-160510"]
        warm=sources(10,"latency_warm"); data=sources(200,"A")
        schedule=list(sequence(arms,warm,data,"latency_A"))
        self.assertEqual(len(schedule),410)
        for j in range(200):
            a=schedule[10+j]
            b=schedule[-1-j]
            self.assertEqual(a[:2],(0,data[j]["id"]))
            self.assertEqual(b[:2],(1,data[j]["id"]))
            self.assertEqual(a[2],b[2][::-1])
            self.assertEqual(a[2][0],arms[j%5])
        data[0]["group_id"]=warm[1]["group_id"]
        with self.assertRaises(AssertionError):
            list(sequence(arms,warm,data,"latency_A"))

    def test_ties_and_match(self):
        values={a:[n]*104 for a,n in (("resize532",95),("resize616",105),("Full",145),("ag",100))}
        self.assertEqual(choose_scale(values,["ag"])["ag"]["chosen"],"resize616")
        self.assertTrue(choose_scale(values,["ag"])["ag"]["matched"])
        values["ag"]=[78]*104
        self.assertFalse(choose_scale(values,["ag"])["ag"]["matched"])
        values["resize532"].pop()
        with self.assertRaises(AssertionError):
            choose_scale(values,["ag"])

    def test_scale_is_never_reselected(self):
        prior={"ag":dict(chosen="resize616",matched=True)}
        ms={"ag":[100],"resize616":[106],"resize532":[99]}
        new=scale_gaps(prior,ms)["ag"]
        self.assertFalse(new["matched"])
        self.assertEqual(new["frozen"]["chosen"],"resize616")
        prior["ag"]["matched"]=False
        ms["resize616"]=[101]
        self.assertFalse(scale_gaps(prior,ms)["ag"]["matched"])

    def test_mismatch_rejected(self):
        item=sources(1,"A")[0]
        r=fake_record(item,"ag")
        check_row(r,item,0,"ag",192)
        for change in (dict(score=1.),dict(selected=list(range(191))+[190]),
                       dict(start_ns=1),dict(grid=[25,24]),dict(search_reused=True)):
            with self.assertRaises(AssertionError):
                check_row({**r,**change},item,0,"ag",192)
        for change in (dict(position_hash="b"*64),dict(selected=list(range(1,193))),dict(yes=-1),dict(branch="L")):
            with self.assertRaises(AssertionError):
                match(r,{**r,**change})

    def test_scale_attempt(self):
        w=sources(10,"latency_warm");d=sources(52,"scale")
        entries={s["id"]:s for s in w+d}
        arms=[*SIZES,"ag"]
        plan=[(j,sid,a) for j,sid,order in sequence(arms,w,d,"scale") for a in order]
        spec=dict(code={},config=dict(code=[],arms=arms,stage="latency",cache="pinned_host",
                   max_workers=1,pool="scale",k=192,targets=["ag"]))
        with TemporaryDirectory() as folder:
            root=Path(folder)
            wd=root/"attempt-001/shard-00"
            wd.mkdir(parents=True)
            lib={a:{ds+"/bottle":dict(resident_bytes=0,statistic_bytes=0,tensor_bytes=0)
                    for ds in ("MVTec","VisA")} for a in arms}
            put(wd/"setup.json",dict(pid=PID,uuid=UUID,device="NVIDIA GeForce RTX 3090",
                plan=digest(plan),resident_bytes=dict.fromkeys(arms,0),library=lib,execution_payload_bytes=0,
                cpu=list(range(8))))
            put(wd/"launch.json",dict(card=dict(uuid=UUID,index=1)))
            put(wd/"pid.json",dict(pid=PID))
            a=synthetic()
            h=[a[0]]+[dict(a[1]) for _ in range(2*len(plan))]+[a[-1]]
            for i,row in enumerate(h):
                row.update(seq=i,mono_ns=1+i*1_000_000)
                append(wd/"health.jsonl",row)
            put(wd/"health.json",verify(h,UUID,PID,expected_requests=len(plan)))
            put(wd/"done.json",dict(plan=digest(plan),id_hash=digest([s["id"] for s in d]),
                images=len(d),arms=arms,warm=len(arms)*10,rows=2*len(d)*len(arms),health=sha(wd/"health.json")))
            for i,(j,sid,arm) in enumerate(plan):
                rec=fake_record(entries[sid],arm,j)
                rec.update(uuid=UUID,pid=PID,request=i,before=2*i+1,after=2*i+2,
                           start_ns=h[2*i+1]["mono_ns"],end_ns=h[2*i+2]["mono_ns"])
                append(wd/("warm.jsonl" if j<0 else "timings.jsonl"),rec)
            with patch("timing_verify.rows",side_effect=lambda keys:w if keys==["latency_warm"] else d):
                result=check_timing(root,spec)
                self.assertEqual(result["paired_repeat_matches"],len(d)*len(arms))
                self.assertEqual(get(root/"summary.json")["scale"]["ag"]["chosen"],"Full")
                (root/"interference.jsonl").touch()
                with self.assertRaises(AssertionError):
                    check_timing(root,spec)
