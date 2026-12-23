import unittest
from pathlib import Path

from blocks import HEADS, decision, trend


def example(end, changes):
    reports = {}
    start = end-10 if end>20 else 0
    for head,delta in zip(HEADS,changes,strict=True):
        info = dict(train="rows",design="design",recipe="same",runtime={},code_sha256="code",
                    schedule_sha256="same",head=head,start_step=start*256,final_step=end*256,
                    positive_weight=20,training_census={},adjustment_reason=None,
                    mode="train" if not start else "extension")
        training = [dict(epoch=i,train_loss=1. if i<=end-5 else 1.-delta)
                    for i in range(start+1,end+1)]
        epochs = [dict(epoch=i,validation={"logits_sha256":str(i)})
                  for i in (range(1,21) if not start else [end])]
        evidence = dict(train_epochs=training,epochs=epochs,schedule_sha256="same",outcome="passed",
                        last=end,run_sha256="run",final_step=end*256,start_step=start*256,
                        replayed_epochs={str(end):str(end)})
        reports[head] = (Path("tmp"),info,evidence,"example")
    return reports


class CommonEpochs(unittest.TestCase):
    def test_exact_threshold_for_one_head_and_plateau(self):
        self.assertEqual(decision(20,example(20,(0,.005,-.02)),"code")["next_epoch"],30)
        self.assertEqual(decision(30,example(30,(.1,0,0)),"code")["next_epoch"],40)
        self.assertFalse(decision(40,example(40,(.0049999,0,-1)),"code")["extend"])

    def test_nonfinite_zero_and_missing(self):
        a = example(20,(0,0,0))
        values = a["global"][2]["train_epochs"]
        for item in values:
            item["train_loss"] = 0
        self.assertFalse(trend(values,20)["trigger"])
        values[-1]["train_loss"]=float("nan")
        with self.assertRaises(ValueError):
            decision(20,a,"code")
        with self.assertRaises(ValueError):
            trend(values[:-1],20)

    def test_incomplete_heads_mixed_order_and_bad_replay(self):
        for problem in ("missing","mixed","replay","incomplete"):
            a = example(30,(.4,.6,.1))
            if problem=="missing":
                del a["local"]
            if problem=="mixed":
                a["global"][1]["schedule_sha256"]="changed"
            if problem=="replay":
                a["pointwise"][2]["replayed_epochs"]["30"]="other"
            if problem=="incomplete":
                a["local"][2]["train_epochs"].pop()
            with self.assertRaises(ValueError):
                decision(30,a,"code")
