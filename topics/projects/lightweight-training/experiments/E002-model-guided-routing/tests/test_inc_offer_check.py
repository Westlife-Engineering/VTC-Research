"""Synthetic CPU acceptance for M10. No model, data, device or scheduler calls."""
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e002 import inc_offer_check as check
from e002.config import YES, NO

RULE = {"boundary":{"fixed28":0}, "core12.pool":{"mean":[0,0],"sd":[1,1],"t":0}}
CELLS = list(range(12))
ANCHORS = [[15+i for i in check.qa.POOL],[593+i for i in CELLS]]
ROWS = [str(k)*64 for k in range(4)]
LM = SimpleNamespace(tok=SimpleNamespace(decode=lambda ids,**_:
    {YES:"Yes.",NO:"No.",32:"A",33:"B"}[ids[0]]))


def layout(lm, body, cells):
    return dict(query_index=ANCHORS[1],length=111), body, "pos", 100


def prompt(kind):
    binary = kind=="binary"
    return dict(pair_id="p",view_id="v",question_id="v::"+kind,role="visible",body=kind,
                product="part",kind=kind,camera="C1",area_bin="tiny",max_new_tokens=8,
                menu={} if binary else {"A":"QS","B":check.scoring.NONE},options={} if binary else {"A":1,"B":2},
                truth_letter="Yes" if binary else "A",truth_semantic="Yes" if binary else "QS")


def packet(kind, arm):
    q = prompt(kind)
    ids = check.candidates(q)
    binary = kind=="binary"
    tokens = [YES,13,151645] if binary else [32,151645]
    names = ["Yes","No"] if binary else list(q["options"])
    scores = dict(zip(names,[math.log(.55),math.log(.45)]))
    a = dict(ids=tokens, text=LM.tok.decode(tokens), scores=scores, length=111,
             library=min(ids), tie=True, stop="eos")
    detail = dict(anchors=deepcopy(ANCHORS),positions="pos",end=100,template=kind,candidates=ids,
                  embeds=check.sha((kind+arm).encode()),decode=[[101]*3,[102]*3] if binary else [[101]*3],
                  top=[ids+[1,2,3],[5.,5.,3.,2.,1.]])
    return a,detail


def fixture(early=False,alarm=False):
    g = -1 if early else 0
    rule = deepcopy(RULE)
    rule["core12.pool"]["t"] = 0 if alarm else 1
    packets, grades, tops = {}, {}, {}
    diag = None
    for arm in check.ARMS:
        rows = ROWS.copy()
        if arm=="c":
            rows[2] = "c"*64
        binary,b = packet("binary",arm)
        kind,t = packet("type",arm)
        response = check.route(g,rule,"upper-left",binary,kind,rows,{"binary":"pos","type":"pos"})
        details = {k:x for k,x in (("binary",b),("type",t)) if k in response["positions"]}
        packets[arm] = response,details
        if arm=="a":
            for k,a,d in (("binary",binary,b),("type",kind,t)):
                grades[k] = check.answer(a,d,prompt(k),CELLS,LM,rows,{})
                tops[k] = d["top"]
        elif not early and not alarm:
            diag = dict(rows=rows,answer=kind,detail=t)
    ref = dict(pid="p",rid="r",pixels="x",geometry={"g":g},vote="upper-left",response=packets["a"][0],
               cells=CELLS,tops=tops,grades=grades)
    pair = dict(product="part",camera="C1",batch="b",code="QS",bin="tiny",
                visible={"view_id":"v"},normal={"view_id":"n"})
    base = check.Baseline({"p":pair},{("v",k):prompt(k) for k in check.KINDS},LM,Path("frozen"),
                          {"R1":{"part":rule}},{},{},{("R1","v"):ref})
    return base,packets,diag


def sequence(v, packets, start=1):
    seq = []
    for rep in range(3):
        for pos,arm in enumerate(check.worker.order(v,"R1",rep)):
            d,detail = deepcopy(packets[arm])
            early = d["depth"]==16
            seq.append(dict(response=d,detail=detail,start=start+len(seq)*10000000,elapsed=9000000,
                            visual_ms=4.,tail_ms=None if early else 2.,rep=rep,index=pos,arm=arm,
                            hooks=[] if early else ["tail","merger"],
                            mlp=[] if early or arm=="a" else list(range(25,32))))
    return dict(view=v,seq=seq)


def audit(rows):
    def calls(n):
        return {k:[n] for k in ("gate","up","down")}
    return dict(rows=rows,trace=[dict(layer=k,mode="c",width=1280,hidden=3420,rows=576,
        calls=calls(576),check_calls=calls(2304),
        sha256=dict(input="1"*64,output="2"*64,mean="3"*64,reference="2"*64),
        m7=dict(input="a"*64,output_new="b"*64),
        error=dict(max_abs=0.,relative_l2=0.,changed_rows=0,changed_elements=0)) for k in range(25,32)])


@patch.object(check.qa,"layout",layout)
class OfferCheck(unittest.TestCase):
    def test_strict_thresholds(self):
        binary = dict(scores={"Yes":1.,"No":1.})
        for g,depth,alarm in ((-.1,16,False),(0,32,False),(.1,32,True)):
            d = check.route(g,RULE,"q",binary,{},ROWS,dict(binary="b",type="t"))
            self.assertEqual((d["depth"],d["alarm"]),(depth,alarm))
            self.assertEqual(d["quadrant"],"q" if alarm else None)

    def test_readings_and_tie(self):
        a,d = packet("binary","a")
        args = prompt("binary"),CELLS,LM,ROWS,{}
        z = check.answer(a,d,*args)
        self.assertEqual((z["correct"],z["tie"],z["changed_tie"],z["library_first_correct"]),(1,1,1,0))
        self.assertEqual((z["strict_invalid"],z["period_correct"]),(1,1))
        for changes in (dict(tie=False),dict(library=YES),dict(text="Yes"),dict(stop="limit"),
                        dict(ids=[NO,13,151645],text="No."),dict(scores={"Yes":0.,"No":0.})):
            with self.subTest(changes=changes), self.assertRaises((AssertionError,ValueError)):
                check.answer(dict(a,**changes),d,*args)

    def test_wrong_positions_template_anchors_candidates_and_top(self):
        a,d = packet("type","a")
        args = prompt("type"),CELLS,LM,ROWS,{}
        check.answer(a,d,*args)
        for changes in (dict(candidates=[33,32]),dict(template="x"),dict(anchors=ANCHORS[::-1]),
                        dict(positions="q"),dict(end=99),dict(decode=[[100]*3]),dict(embeds="5"*64),
                        dict(top=[[32,33,1,1,3],[5.,5.,3.,2.,1.]])):
            with self.subTest(changes=changes), self.assertRaises((AssertionError,ValueError)):
                check.answer(a,dict(d,**changes),*args)

    def test_diagnostics_are_never_timed(self):
        for early,alarm in ((True,False),(False,False),(False,True)):
            base,p,diag = fixture(early,alarm)
            for arm in check.ARMS:
                args = base,"R1","v",arm,p[arm]
                extra = diag if arm=="c" else None
                z,answers = check.score_request(*args,extra,{})
                self.assertEqual((z["binary"],z["type"],z["visual"]),(int(not early),int(alarm),
                                 0 if early else 56 if alarm else 28))
                self.assertEqual((z["tokens"],z["input"]),(0,0) if early else (5,222) if alarm else (3,111))
                self.assertEqual((z["yes"],z["diag"]),(None,None) if early else (1,1))
                if not early:
                    origin = "timed" if alarm else "short" if arm=="a" else "diagnostic"
                    self.assertEqual(answers["type"]["origin"],origin)
                with self.assertRaises(AssertionError):
                    check.score_request(*args,{} if extra is None else None,{})

    def test_changed_rows_or_wrong_diagnostic(self):
        base,p,diag = fixture()
        args = base,"R1","v","c"
        for index in range(4):
            packet = deepcopy(p["c"])
            packet[0]["row_hashes"][index] = ROWS[2] if index==2 else "f"*64
            with self.assertRaises(AssertionError):
                check.score_request(*args,packet,diag,{})
        with self.assertRaises(AssertionError):
            check.score_request(*args,p["c"],dict(diag,rows=ROWS),{})

    def test_timing_and_repeated_response(self):
        _,p,_ = fixture()
        x = sequence("v",p)
        _,times,stop = check.sequence(x,"R1",0)
        self.assertEqual(stop,59000001)
        self.assertEqual(check.medians(times,"a"),dict(ms=9.,visual_ms=4.,tail_ms=2.))
        for changes in (dict(rep=0),dict(index=0),dict(start=100),dict(tail_ms=5.),dict(hooks=[]),
                        dict(visual_ms=float("nan")),dict(detail={}),dict(mlp=[25]),dict(response={"depth":16})):
            y = deepcopy(x)
            y["seq"][-1].update(changes)
            with self.subTest(changes=changes), self.assertRaises(AssertionError):
                check.sequence(y,"R1",0)

    def test_projection_replay(self):
        _,p,_ = fixture()
        doc = audit(p["c"][0]["row_hashes"])
        self.assertEqual(check.projection(doc,p,True)["rows"],4032)
        with self.assertRaises(AssertionError):
            check.projection(doc,p,False)
        doc["trace"][3]["calls"]["down"] = [2304]
        with self.assertRaises(ValueError):
            check.projection(doc,p,True)

    def test_wall_clock_bracket_and_ledger(self):
        plan = dict(clock=[100,3_000_000_000,120])
        log = dict(start=1,end=12)
        events = {k:dict(time=f"1970-01-01T00:00:{z:02d}+00:00") for k,z in log.items()}
        begin = dict(epoch=2,t="1970-01-01T00:00:02+00:00")
        end = dict(epoch=10,t="1970-01-01T00:00:10+00:00",seconds=8)
        self.assertEqual(check.clock(plan,log,events,begin,end),3_000_000_000-110)
        for bracket in ([120,3_000_000_000,100],[1,15_000_000_000,2]):
            with self.assertRaises(AssertionError):
                check.clock(dict(clock=bracket),log,events,begin,end)
        with self.assertRaises(AssertionError):
            check.clock(plan,log,events,begin,dict(end,seconds=9))

    def test_changed_alarm_must_follow_live_scores(self):
        base,_,_ = fixture()
        _,changed,_ = fixture(alarm=True)
        args = base,"R1","v","c",changed["c"],None
        with self.assertRaises(AssertionError):
            check.score_request(*args,{})
        changed["c"][0]["binary"]["scores"] = {"Yes":math.log(.8),"No":math.log(.2)}
        z,grades = check.score_request(*args,{})
        self.assertEqual((z["alarm"],z["type"],grades["type"]["timed"]),(1,1,1))
        changed["c"][0]["quadrant"] = None
        with self.assertRaises(AssertionError):
            check.score_request(*args,{})

    def test_vote_eligibility_and_normal_alarm_error(self):
        base,_,_ = fixture()
        base.questions["v","location"] = {"truth_semantic":"upper-left"}
        r = dict(binary=1,type=1,alarm=1,blocks=32,visual=56,yes=0,diag=1,quadrant="upper-left")
        for quadrant,expected in (("upper-left",1),("lower-right",0)):
            z = check.pair(base,"p","R1","c",{"V":dict(r,quadrant=quadrant),"N":dict(r,diag=0)})
            self.assertEqual((z["located"],z["joint"],z["n_type_wrong"]),(expected,expected,1))
            self.assertEqual((z["V_yes"],z["hit"],z["V_diag"]),(0,1,1))

    def test_same_card_overlap(self):
        t = dict(start=10,end=15,first_ns=100,last_ns=150,gpu=0,uuid="GPU-"+"a"*36)
        u = dict(t,start=16,end=17,first_ns=160,last_ns=170)
        check.check_devices([u,t],[0])
        for changes in (dict(start=14),dict(first_ns=149),dict(uuid="GPU-"+"b"*36)):
            with self.assertRaises(AssertionError):
                check.check_devices([t,dict(u,**changes)],[0])

    def test_shard(self):
        base,p,diag = fixture()
        _,early,_ = fixture(early=True)
        ref = base.requests["R1","v"]
        base.requests["R1","n"] = dict(ref,response=early["a"][0])
        base.controls["R1","p",check.CHOICE] = {"hit":"0","fp":"0","joint":""}
        x = sequence("v",p,100000000)
        y = sequence("n",early,1)
        for row in (x,y):
            row.update(pid="p",rid="r",fingerprint="h",key=["R1",row["view"]],pixels="x",status="passed",
                       geometry=ref["geometry"],diagnostic=None,audit=None)
        x.update(diagnostic=diag,audit=audit(p["c"][0]["row_hashes"]))
        replies = {(v,k):z[k][0] for v,z in (("n",early),("v",p)) for k in check.ARMS}
        plan = dict(clock=[1,1,1],warmups=check.warmups(["n","v"],"R1",replies))
        end = dict(epoch=1,counts=dict(queries=2,pairs=1,executions=12,diagnostics=1,audits=1,warm=18,supports=1))
        def collect():
            tables = defaultdict(list)
            hw = dict(gpu=0,fingerprint="h",references=1,clock_offset_ns=0)
            lines = [json.dumps(z).encode() for z in (y,x)]
            check.collect(Path("job"),"R1",["p"],base,plan,hw,lines,end,tables,set(),{})
            return tables
        tables = collect()
        self.assertEqual([len(tables[k]) for k in ("times","cases","repeats","answers")],[4,2,12,4])
        self.assertTrue(all(z["located"] is None and z["N_diag"] is None for z in tables["cases"]))
        self.assertEqual(sum(r["timed"] for r in tables["answers"]),2)
        self.assertTrue(all(r["bin"]=="tiny" and r["code"]=="QS" for r in tables["times"]))
        plan["warmups"][0]["type"] = False
        with self.assertRaises(AssertionError):
            collect()
        plan["warmups"][0]["type"] = True
        x["geometry"] = {}
        with self.assertRaises(AssertionError):
            collect()


if __name__ == "__main__":
    unittest.main()
