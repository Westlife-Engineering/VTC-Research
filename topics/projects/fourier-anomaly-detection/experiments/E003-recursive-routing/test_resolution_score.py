"""Synthetic S122 evidence, selection and paired-score regressions."""
from io import StringIO
import json
import unittest
from unittest.mock import patch

import resolution_score as rs


def sample(sid,role="A",kind="tiny",dataset="VisA",product="toy",group=None):
    return dict(id=sid,group_id=group or sid,sha256="f"*64,role=role,
                dataset=dataset,product=product,label=int(kind!="normal"),tiny=kind=="tiny")


def fake(s,old="L",small="H",cross="L"):
    rows = {}
    def sha(x):
        return format(x,"064x")
    for j,a in enumerate((*rs.BASE,*rs.RAW)):
        edge = 22 if a in rs.SMALL else 24
        k = rs.budget(a)
        b,action,offset = "single",a,40+j
        extra = {}
        if a in rs.RAW:
            gate = cross if a==rs.CROSS else small
            cut = 2. if a==rs.CROSS else 3.
            extra = dict(gate=gate,gate_cut=cut,gate_pool=cut if gate=="H" else cut-1.)
            if a==rs.STATIC:
                action = "A192"
            else:
                b = rs.FIXED.get(a,gate)
                action = rs.ACTION[b]
                if a!=rs.CROSS:
                    offset = 0 if b=="L" else 10
        if a==rs.R:
            b,action = old,rs.ACTION[old]
            extra = dict(signals=dict(pool=16. if old=="H" else 8.,cut=16.))
        if a in (rs.R,rs.LF,rs.UB):
            offset = 0 if action==rs.LF else 10
        order = list(range(offset+191,offset-1,-1))[:k]
        key = 1000*edge+10*offset+int(k==161)
        score = float(key)/1024
        row = dict(id=s["id"],sha256=s["sha256"],role=s["role"],arm=a,branch=b,action=action,
                   k=k or edge**2,grid=[edge,edge],n=edge**2,text_rows=37,order=order,
                   selected=sorted(order),score=score,yes=-1.,no=-1.-score,
                   visual_hash=sha(edge+3),ids_hash=sha(edge+1),mask_hash=sha(edge+2),
                   position_hash_full=sha(edge),position_hash=sha(key) if k else sha(edge),**extra)
        if a in rs.RAW:
            row["active_sha"] = sha(key+23)
        rows[a] = row
    return rows


def assemble(s,rows):
    return rs.assemble({a:rs.verify(s,r) for a,r in rows.items()})


class Resolution(unittest.TestCase):
    def test_design(self):
        d = rs.design()
        self.assertEqual(len(set(d["arms"])),19)
        self.assertEqual(d["factorials"]["resolution_gate"],[rs.R,rs.G672,rs.G616,rs.MATCH])
        self.assertEqual(d["factorials"]["resolution_lf_ub"],[rs.LF,rs.LOW,rs.UB,rs.HIGH])
        self.assertEqual(d["budgets"][rs.FRACTION],161)
        self.assertEqual([d["budgets"][k] for k in (rs.FULL,rs.V,rs.G672,rs.G616)],[0,0,192,192])
        for a in rs.NEW:
            for b in rs.ALL:
                if b!=a:
                    self.assertIn([a,b],d["pairs"])
        self.assertEqual(rs.config()["design"],"configs/S122_design.json")
        self.assertEqual(rs.config("S122v","R122v")["pred"],["R01","R69","V00","R122v"])

    def test_exchange_and_equality_is_high(self):
        s = sample("x")
        for old in "LH":
            for small in "LH":
                rows = fake(s,old,small,"H")
                arms,gates = assemble(s,rows)
                self.assertEqual(gates,(old,small,"H"))
                self.assertEqual(arms[rs.G672],arms[rs.LOW if old=="L" else rs.HIGH])
                self.assertEqual(arms[rs.G616],arms[rs.ACTION[small]])
                self.assertEqual(arms[rs.MATCH],arms[rs.LOW if small=="L" else rs.HIGH])
                self.assertNotEqual(arms[rs.G672][0],arms[rs.G616][0])
                self.assertEqual(rows[rs.FRACTION]["order"],rows[rs.MATCH]["order"][:161])
                self.assertNotEqual(rows[rs.FRACTION]["selected"],rows[rs.MATCH]["selected"][:161])

    def test_evidence_drift(self):
        s = sample("x")
        for a,change in (
                (rs.R,dict(role="calibration")),(rs.LF,dict(selected=list(range(1,193)))),
                (rs.MATCH,dict(grid=[24,24])),(rs.V,dict(visual_hash="a"*64)),
                (rs.FRACTION,dict(k=192)),(rs.FRACTION,dict(gate_pool=4.)),
                (rs.HIGH,dict(gate="L")),(rs.LOW,dict(action=rs.UB)),
                (rs.MATCH,dict(active_sha="b"*64)),(rs.MATCH,dict(position_hash="e"*64)),
                (rs.CROSS,dict(gate_cut=2.5)),(rs.MATCH,dict(gate="L",branch="L",action=rs.LF)),
                (rs.CROSS,dict(order=list(range(293,485)),selected=list(range(293,485)))),
                (rs.G672,{})):
            with self.subTest(a=a,fields=tuple(change)):
                rows = fake(s)
                if a==rs.G672:
                    del rows[rs.HIGH]
                else:
                    rows[a].update(change)
                with self.assertRaises(AssertionError):
                    assemble(s,rows)
        for a in (rs.R,rs.MATCH,rs.FRACTION):
            rows = fake(s)
            rows[a]["order"].reverse()
            with self.assertRaises(AssertionError):
                assemble(s,rows)
        rows = fake(s)
        rows[rs.MATCH]["yes"] -= 1
        rows[rs.MATCH]["no"] -= 1
        with self.assertRaises(AssertionError):
            assemble(s,rows)

    def test_membership_and_no_mask_values(self):
        a = sample("x")
        c = sample("c","calibration","normal")
        samples = {"x":a,"c":c}
        tags = rs.config()["pred"]
        raw = [fake(a),fake(c,"H","L")]
        files = {tag:[r[k] for r in raw for k in group] for tag,group in
                 zip(tags,(rs.ORIGINAL,(rs.R,),(rs.V,),rs.RAW),strict=True)}
        for row in files["R01"]:
            row.update(hit=12,defect=14,coverage=.95)
        with patch.object(rs.st,"select_paths",lambda tags:tags),patch.object(rs.st,"check_stop"), \
                patch.object(rs.p,"records",lambda paths:iter(files[paths[0]])):
            pred,gates,ignored = rs.load(tags,samples)
            self.assertFalse(ignored)
            self.assertEqual(gates["c"][:2],("H","L"))
            for arm in rs.ALL:
                self.assertEqual(pred[arm]["x"][2:],(None,None,None))
                self.assertIsInstance(pred[arm]["c"],float)
            files["R122"].append(files["R122"][0])
            with self.assertRaises(AssertionError):
                rs.load(tags,samples)
            files["R122"].pop()
            files["R122"].pop()
            with self.assertRaises(AssertionError):
                rs.load(tags,samples)

    def test_task_only_flow_and_half_gain(self):
        samples,pred,gates = {},{a:{} for a in rs.ALL},{}
        for d in ("VisA","MVTec"):
            for k in ("a","b"):
                prefix = d+k
                for j in range(26):
                    cal = j<20
                    tiny = 20<=j<22
                    kind = "tiny" if tiny else "other" if j==22 else "normal"
                    sid = prefix+str(j)
                    group = prefix+str(20 if tiny else j)
                    s = sample(sid,"calibration" if cal else "A",kind,d,k,group)
                    samples[sid] = s
                    old = "H" if tiny else "L"
                    new = "H" if cal or tiny else "L"
                    gates[sid] = old,new,"L"
                    score = dict.fromkeys(rs.ALL,0.)
                    score[rs.UB] = 3. if cal else 1.
                    score[rs.HIGH] = 1. if cal else 2.
                    score[rs.R] = score[rs.ACTION[old]]
                    score[rs.MATCH] = score[rs.HIGH if new=="H" else rs.LOW]
                    score[rs.G672] = score[rs.HIGH if old=="H" else rs.LOW]
                    score[rs.G616] = score[rs.ACTION[new]]
                    for a in rs.ALL:
                        branch = old if a in (rs.R,rs.G672) else new
                        pred[a][sid] = score[a] if cal else (score[a],branch,None,None,None)
        stream = StringIO()
        with patch.object(rs.p,"BASE",14),patch.object(rs.p,"REPS",13):
            summary,details = rs.p.quality(samples,pred,rs.design(),rs.Cases(stream))
            rs.task_only(summary,details)
            flows = rs.gate_flow(samples,pred,gates,summary,details)
            transfer = rs.transfer(samples,pred,summary,details)
        self.assertTrue(stream.getvalue())
        for r in map(json.loads,stream.getvalue().splitlines()):
            self.assertTrue(all(r[k] is None for k in rs.MASK_EVENTS))
            self.assertNotIn("selection_change",r)
        for r in summary["quality"]:
            for m in rs.COVER:
                self.assertIsNone(r[m]["point"])
                self.assertIsNone(r["numerator"][m])
                self.assertIsNone(r["denominator"][m])
                self.assertEqual(r[m]["valid"],0)
        hh = [r for r in flows if r["candidate"]==rs.G616 and r["reference"]==rs.R and
              r["role"]=="A" and r["size"]=="tiny" and r["gate672"]==r["gate616"]=="H"]
        self.assertEqual(len(hh),2)
        for r in hh:
            self.assertEqual((r["n"],r["groups"],r["same_score"]),(4,2,4))
            self.assertEqual((r["fixed_lost"],r["own_lost"],r["recal_lost"]),(0,4,4))
        self.assertEqual(len(transfer),6)
        for r in transfer:
            self.assertEqual(r["point"],50.)
            if r["removed"]=="*":
                self.assertEqual((r["lo"],r["hi"],r["valid"]),(50.,50.,13))


if __name__ == "__main__":
    unittest.main()
