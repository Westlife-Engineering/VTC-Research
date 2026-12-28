import os
from pathlib import Path
import unittest

import numpy as np
import torch

from lt import signal_control_audit as a


def original(mode="peak_center"):
    p = .75
    spec = dict(**a.s.config(mode),score=1.,probability=p,applied=p,intervention=None)
    meta = dict(preference=[.9,-.4,-.7,.2],split_signal=spec,flip=None)
    ids = [16*i+j for i in range(16) for j in (1,2,10,11)]
    return dict(meta=meta,idx=ids,sources=[[i] for i in ids],feature_sha256="a"*64)


def simulated():
    options = dict(vis=["No","Yes"],type=["A","B",a.NONE],loc=[*a.Q,a.NONE],binding=["ab",a.NONE])
    row = dict(visibility="visible",category="p",questions={})
    pred = {}
    for name,opts in options.items():
        letters = list("ABCDE"[:len(opts)])
        target = int(name in ("vis","loc"))
        row["questions"][name]=dict(question_id=name,letters=letters,option_ids=dict(zip(letters,opts)),
             answer=letters[target],target=target,semantic_answer=opts[target])
        pred[name]=dict(pred="A",option_order=opts,logits=[1.]+[0.]*(len(opts)-1))
    return row,pred


class Control(unittest.TestCase):
    def test_matrix_and_axes(self):
        self.assertEqual(len(a.jobs()),8)
        for ctrl,axis in (("x",1),("y",2),("xy",3)):
            q = original()
            meta,x = a.payload(q,ctrl)
            self.assertEqual(np.argmax(meta["preference"]),axis)
            self.assertTrue(np.all(x[:,8]==1))
            self.assertTrue(np.all(x[:,:8]==.5))
            self.assertEqual(a.follow.signal_hash(q["idx"],meta["preference"],True),
                             a.sha256(x[:,8:].tobytes()).hexdigest())

    def test_gate_is_not_zero_vector(self):
        for mode in a.CONTROLS:
            q = original(mode)
            m,x = a.payload(q,"off")
            self.assertTrue(np.all(x[:,8]==0))
            self.assertTrue(np.all(x[:,9:].any(1)))
            self.assertEqual(m["preference"],q["meta"]["preference"])
            self.assertEqual(m["flip"],"off")
        q = original()
        for ctrl,value in (("reflect",-.5),("neutral",0.)):
            meta,x = a.payload(q,ctrl)
            self.assertIsNone(meta["flip"])
            self.assertTrue(np.all(x[:,:8]==value))
            self.assertTrue(np.all(x[:,8]==1))
        with self.assertRaises(ValueError):
            a.payload(original("peak_local"),"x")

    def test_axis_alignment(self):
        row,p = simulated()
        q = dict(p,loc=dict(pred="B",logits=[0.,1.,0.,0.,0.],option_order=p["loc"]["option_order"]))
        labels,old,new,moves = a.observations(row,original(),p,q,"x")
        self.assertIn("now_right",labels)
        self.assertIn("cue_wrong",labels)
        self.assertEqual(new["swing"]-old["swing"],2)
        self.assertTrue(moves["strict_follow"])
        self.assertTrue(moves["actual_follow"])
        orig = original()
        orig["meta"]["preference"]=[1.,1.,-1.,-1.]
        labels,old,new,moves = a.observations(row,orig,p,q,"x")
        self.assertEqual(moves,{})
        self.assertNotIn("swing",old)
        self.assertIn("loc_hit",new)

    @unittest.skipUnless(os.environ.get("N3C_HISTORY")=="1","N3 registered originals only")
    @torch.no_grad()
    def test_original_and_cpu_controls(self):
        from lt.routes_map_extract import load
        from lt.routes import Routes
        from lt.host import slot_info
        root = Path(os.environ["LT_ROOT"])
        rows,slots,pred,_,meta = a.collect(root,[],history_only=True)
        self.assertEqual((len(rows),len(slots),len(pred)),(384,2,2))
        row = rows[0]
        pair = Routes(load(row["view_id"],row["image_sha256"])[0],
                      [load(row["support_view_ids"][0],row["support_sha256s"][0])[0]])
        synthetic = dict(pred)
        for mode,ctrls in a.CONTROLS.items():
            c = a.read(root/"runs"/a.evidence(root)[mode]["eval"]["run"]/"config.json")
            model = a.old.Comparison(a.old.Adapter("m512"),a.s.FEATURE)
            a.s.configure(model,c)
            model.load_state_dict(torch.load(c["init"],map_location="cpu",weights_only=False)["weights"])
            model.eval()
            for ctrl in (None,*ctrls):
                q = pair.route("wide",64)
                a.s.apply(pair,q,dict(c,n3_control=ctrl),model)
                q["adapted"] = model(q["z"],q["extra"])
                info = slot_info([q])[0]
                if ctrl is None:
                    base = info
                    a.old.audit_slot(info,mode,{})
                    self.assertEqual(info["idx"],slots[mode,None][0]["idx"])
                    continue
                synthetic[mode,ctrl]=pred[mode,None]
                self.assertFalse(a.verify(base,info,ctrl)["same_adapted"])
                with self.assertRaises(ValueError):
                    a.verify(base,dict(info,signal_sha256="0"*64),ctrl)
                if ctrl=="off":
                    blank = q["extra"].clone()
                    blank[:,8:]=0
                    self.assertTrue(torch.equal(model(q["z"],blank),q["adapted"]))
                    self.assertNotEqual(info["signal_sha256"],a.old.tensor_hash(blank[:,8:]))
        result = a.summarize(rows,slots,synthetic,32,42)
        self.assertTrue(all(r["delta"]==0 for r in result["effects"]))
        self.assertTrue(all(r["net"]==0 for r in result["swaps"]))
        self.assertTrue(all(r["estimate"]==0 for r in result["interactions"]))
