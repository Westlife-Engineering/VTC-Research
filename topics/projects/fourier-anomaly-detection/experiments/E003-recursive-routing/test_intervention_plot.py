"""Synthetic shape, axis and input checks. No registered tables are opened by these tests."""
from unittest.mock import patch
from xml.etree import ElementTree
import unittest

import intervention_plot as g
import phase_plan
import depth_plan


def charts():
    q={}
    a={}
    rows={"pairs":[],"families":[],"contrasts":[],"effects":[]}
    for j,d in enumerate(g.f.DB):
        arms=set(phase_plan.POSITIONS)|set(depth_plan.NAMES)
        for i,k in enumerate(sorted(arms)):
            q[d,k]=(20+i%5,130+i%9,14+i%6)
            a[d,k]=80+i/20
        for h,m in enumerate(g.f.METRICS):
            n=g.f.DEN[3*j+h]
            for l in ("A","R"):
                for k in depth_plan.DEPTHS:
                    u=depth_plan.arm(l,f"stop{k}")
                    v=depth_plan.arm(l,f"thin{k}")
                    x,y=q[d,u][h],q[d,v][h]
                    rows["pairs"].append(dict(dataset=d,contrast="stop_thin",candidate=u,reference=v,metric=m,
                        images=n,own_alarm=x,ref_alarm=y,visual_layer_rows=k*192,ref_visual_layer_rows=k*192,
                        lo=-38.2,point=100*(x-y)/n,hi=2.2,valid=2000))
            def count(t):
                return sum(q[d,k][h] for t0 in t for k in phase_plan.fields(t0))
            for t in phase_plan.FAMILIES:
                rows["families"].append(dict(dataset=d,family=t,metric=m,phases=3,images=n,alarms=count(t),
                                             point=100*count(t)/(3*n),mean_area=1/3))
            for u,v in (("DM","HV"),("D","V"),("D","H"),("M","H"),("M","V")):
                rows["contrasts"].append(dict(dataset=d,candidate=u,reference=v,metric=m,valid=2000,
                        lo=-11,point=100*(count(u)-count(v))/(3*n*len(u)),hi=9))
        for i in (0,1):
            for k,z in (("Q",.2),("T-C",.39),("t-c",.19),("interaction",.2)):
                rows["effects"].append(dict(dataset=d,donor=i,group="hit",component=k,valid=2000,
                    used=(487,59)[j],score=z,score_lo=-1.234,score_hi=.6,treated_shift=-z,
                    treated_shift_lo=-.5,treated_shift_hi=.3))
    return (q,a),rows


def draw(mode,qs,rows):
    def source(a,b,k):
        if b=="D137j":
            return [r for r in rows[k] if r["component"] in {"Q","T-C"}]
        return rows[k]
    with patch.object(g,"quality",return_value=qs),patch.object(g,"derived",source):
        return g.PLOTS[mode]({})


class PanelTest(unittest.TestCase):
    def test_complete(self):
        qs,rows=charts()
        for tag,n in (("D139j",24),("D140j",20),("D142j",32)):
            root=ElementTree.fromstring(draw(tag,qs,rows))
            self.assertEqual(len(root.findall(".//{*}circle")),n)
            for t in root.findall(".//{*}text"):
                for v,b in (("x","width"),("y","height")):
                    self.assertTrue(0<float(t.get(v))<int(root.get(b)))

    def test_challenge(self):
        for tag,k,field in (("D139j","pairs","ref_visual_layer_rows"),("D140j","families","alarms"),
                            ("D142j","effects","score")):
            qs,rows=charts()
            rows[k][-1][field]+=1
            with self.assertRaises(AssertionError):
                draw(tag,qs,rows)
