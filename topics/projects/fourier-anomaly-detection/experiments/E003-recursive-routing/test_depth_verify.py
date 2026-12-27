"""R139. Reject accidental initial sorting and inherited labels, even for same-cost paths."""
from copy import deepcopy
import unittest

import numpy as np

from directed_verify import location
import depth_plan as p
from depth_verify import schedules, verify_group
from control import digest


def bundle():
    # Full query deliberately has nonzero text on both sides.
    pos=np.arange(3*613,dtype=np.int64).reshape((3,1,613))
    qpos=np.arange(15,591,dtype=np.int64)
    sig=dict(position_hash_full=location(pos,qpos,list(range(576))),ids_hash="3"*64,
             mask_hash="a"*64,visual_hash="1"*64,grid=[24,24],n=576,text_rows=37)
    sched=schedules()
    row=dict(**sig,id="unit",role="A",sha256="d"*64,layouts={})
    parents={}
    out=[]
    for l,a in p.LAYOUTS.items():
        order=[] if l=="F" else list(reversed(range(192))) if l=="R" else list(range(192))
        ids=sorted(order) if order else list(range(576))
        initial=location(pos,qpos,ids)
        parent=dict(yes=-1.,no=-2.,score=1.,position_hash=initial)
        row["layouts"][l]=dict(arm=a,order=order,selected=sorted(order),action=a,
                                branch="L" if l=="R" else "single",**parent)
        parents[l]=dict(**parent,input_sha=digest(ids),initial_hash=initial,exit_text_sha=None)
        for m in p.modes(l):
            name=p.arm(l,m)
            spec=sched[name]
            cells=sorted(order[:spec["visual"]]) if order else ids
            stop=m.startswith("stop")
            out.append(dict(**sig,id="unit",role="A",sha256="d"*64,layout=l,arm=name,mode=m,
                        action=a,branch=row["layouts"][l]["branch"],readout_arm=name,selected=[],
                        hit=None,defect=None,coverage=None,yes=-3.,no=-2.,score=-1.,
                        initial_hash=location(pos,qpos,cells),position_hash=location(pos,qpos,[] if stop else cells),
                        input_sha=digest(cells),exit_text_sha=digest(m) if stop else None,
                        initial_cells=cells,schedule=spec.copy()))
    return row,sig,parents,out,pos,qpos,sched


class CheckDepth(unittest.TestCase):
    def test_schedules(self):
        spec=schedules()
        self.assertEqual(spec,{p.arm(l,m):p.schedule(l,m) for l in p.LAYOUTS for m in p.modes(l)})
        for l in "RA":
            for d in (7,14,21):
                stop,thin=(spec[f"z139_{l}_{m}{d}"] for m in ("stop","thin"))
                self.assertEqual(stop["visual_layer_rows"],thin["visual_layer_rows"])
                self.assertGreater(stop["lm_dense_pairs"],thin["lm_dense_pairs"])
                self.assertLess(stop["projected"],thin["projected"])
        self.assertEqual(spec["z139_F_stop7"]["visual_layer_rows"],spec["z139_A_stop21"]["visual_layer_rows"])

    def test_integrity(self):
        data=bundle()
        self.assertEqual(verify_group(*data),15)
        for i,changes in [(0,{"input_sha":"9"*64}),(3,{"initial_cells":list(range(48))}),
                          (1,{"position_hash":data[3][3]["initial_hash"]}),
                          (1,{"score":0.}),(1,{"schedule":data[3][4]["schedule"]}),
                          (1,{"branch":"H"}),(1,{"hit":1}),
                          (7,{"exit_text_sha":"4"*64}),(7,{"yes":-2.,"score":0.}),
                          (9,{"exit_text_sha":"4"*64})]:
            altered=deepcopy(data)
            altered[3][i].update(changes)
            with self.assertRaises(AssertionError,msg=str((i,changes))):
                verify_group(*altered)
        bad=deepcopy(data)
        bad[2]["A"].update(yes=-2.,score=0.)
        with self.assertRaises(AssertionError):
            verify_group(*bad)

def test_shared_layers_and_observer(self):
        from depth_worker import expected_calls
        from depth_verify import canonical
        records=[]
        for audit in (False,True):
            traces={l:expected_calls(l,audit) for l in p.LAYOUTS}
            calls=[v for t in traces.values() for v in t]
            self.assertEqual(sum(i<28 for i,k in calls),378+504*int(audit))
            self.assertEqual(sum(i==28 for i,k in calls),18*(1+int(audit)))
            self.assertEqual(sum(i==28 and k==37 for i,k in calls),9*(1+int(audit)))
            proof=dict(id="a",observed={l:digest(v) for l,v in traces.items()})
            records.append(canonical(proof,[],audit))
            proof["observed"]["F"]=proof["observed"]["A"]
            with self.assertRaises(AssertionError):
                canonical(proof,[],audit)
        self.assertEqual(*records)
