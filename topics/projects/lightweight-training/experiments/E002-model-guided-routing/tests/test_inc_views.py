import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from e002 import inc_views as worker, inc_views_check as check
from e002.inc_mirror import VIEWS, QUADS, label
from e002.scoring import NONE


def fixture():
    dev = torch.full((len(worker.TAPS),576),0.5)
    cos = torch.ones(len(worker.TAPS),576,5)
    dev[:,list(range(12))+list(range(24,36))] = 0.9
    cos[:,list(range(12,24))+list(range(36,48)),0] = 0.6
    f = dict(dev=dev,top5_cos=cos)
    # A fixed lower-right bias plus a weaker image-following upper-left signal.
    views = {v:dict(actual=QUADS[3],scores={q:float(q==label(QUADS[0],v))+5*(q==QUADS[3])
                                          for q in QUADS}) for v in VIEWS}
    return views,f


class ViewsTest(unittest.TestCase):
    def test_inverse_alignment_and_gate(self):
        views,f = fixture()
        pred = check.diagnose(views,f)
        self.assertEqual(len(pred),14)
        for arm,i in {"model":3,"h24":0,"g24":1,"mirrors":0,"mirrors+h24":0,"mirrors+g24":1,
                      "IH":2,"IV":1}.items():
            self.assertEqual(pred[arm],(QUADS[i],QUADS[i]))
        views["I"]["actual"] = NONE
        closed = check.diagnose(views,f)
        self.assertEqual(closed,{arm:(a,NONE) for arm,(a,b) in pred.items()})
        views["I"]["actual"] = "invalid"
        with self.assertRaises(ValueError):
            check.diagnose(views,f)

    def test_menu(self):
        for i in (0,1):
            menu = dict(zip("ABCDE",(*QUADS,NONE)))
            keys = list(menu)
            menu = dict(zip(keys,list(menu.values())[i:]+list(menu.values())[:i]))
            scores = {k:float(v==QUADS[1]) for k,v in menu.items()}
            got = check.decode(dict(menu=menu,scores=scores,answer=dict(text="BA"[i],
                               first_token=33-i,library_token=33-i,bf16_tie=False)))
            self.assertEqual(got["actual"],QUADS[1])
            self.assertEqual(got["scores"][QUADS[1]],1.)

    def test_flips_stability_and_clusters(self):
        rows = []
        for i in range(4):
            for k in worker.VARIANTS:
                for arm in (*check.REFS[1:],"mirrors+test"):
                    good = i in (0,1) if arm=="h24" else i in (1,2,3) and (i!=3 or k=="base")
                    rows.append(dict(question_id=i,variant=k,arm=arm,product=str(i//2),role="visible",
                        truth=QUADS[0],raw=NONE,gated=QUADS[int(not good)],forced=QUADS[int(not good)],
                        correct=int(good),forced_correct=int(good)))
        a = next(r for r in check.summarize(rows) if r["variant"]=="base" and r["arm"]=="mirrors+g24")
        self.assertEqual([a["h24_"+k] for k in ("gain","loss","net","up","down","without_best")],[2,1,1,1,1,-1])
        b = next(r for r in check.stability(rows,"arm","gated") if r["arm"]=="mirrors+g24")
        self.assertEqual((b["both_correct"],b["base_only"],b["shift_only"],b["concrete_flip"]),(2,1,0,1))
        intervals = list(check.intervals(list(check.summarize(rows,"product"))))
        self.assertTrue(any(r["pp"]==25. and r["lo_pp"]==-50. and r["hi_pp"]==100. for r in intervals))
        with self.assertRaises(ValueError):
            list(check.summarize(rows+rows[:1]))

    def test_reject_wrong_menu_or_ranking(self):
        q = dict.fromkeys(check.IDENTITY,"q")
        q.update(body="q",kind="location",menu=dict(zip("ABCDE",(*QUADS,NONE))))
        row = dict(q,status="passed",test="inc-views",key=["q","base","H"],variant="base",support="R1",
                   arm="H",asked_id="q",body_sha256=check.hashlib.sha256(b"q").hexdigest(),
                   selection=dict(deviation=[0.]*576,ranked=list(reversed(range(24)))))
        with self.assertRaisesRegex(ValueError,"menu"):
            check.verify_row(dict(row,menu={}),q,"base","H",row,False)
        with patch.object(check,"validate_answer"),self.assertRaisesRegex(ValueError,"ranking"):
            check.verify_row(row,q,"base","H",row,False)

    def test_normal_only_and_witness(self):
        # One normal question survives when its visible counterpart has no unique quadrant.
        item = dict(image="n",rgb_sha256="x")
        sample = SimpleNamespace(support_image=lambda _:None,data=worker.Path("."),
                                 sides=lambda _:[("normal",item),("visible",dict(image="v"))])
        lm = SimpleNamespace(ids_for=lambda *_:torch.tensor([1]),template=lambda x:x,positions=lambda *_:None)
        host = SimpleNamespace(device="cpu",lm=lm)
        f = dict(z=torch.zeros(576,2),dev=torch.zeros(len(worker.TAPS),576),ref_z="r",pixels_sha256="p")
        px = dict(original="x",transformed="x",pixels="p",z=worker.tensor_digest(f["z"]))
        calls = []
        def encode(host,raw,v,ledger):
            calls.append((raw,v))
            return dict(z=f["z"],h24=None),dict(px,z="r") if raw is None else px
        def prompts(sample,item,k):
            return [dict(question_id="q",kind="location",body=k,menu={})] if item["image"]=="n" else []
        output = {}
        store = SimpleNamespace(has=lambda *a:a in output,put=lambda key,row:output.update({key:row}))
        pos = torch.tensor([1])
        old = {("q",k):dict(key=["old",k,"q"],selection=dict(query_cells=list(range(24)),
                ref_anchors=worker.pool_reference(f["z"],(24,24),8,8)[1].tolist(),row_hashes=[],
                source_hash="x",support_view_id="R",template_sha256=worker.tensor_digest(pos),
                pos_sha256=worker.tensor_digest(pos))) for k in worker.VARIANTS}
        ledger = Counter()
        with patch.multiple(worker,source_image=lambda x:x,encode=encode,asked_questions=prompts,
             cached=lambda *_:f,replay=lambda *_:None,local_deviation=lambda *_:(f["dev"][0],),
             identity=lambda _:[],grid=lambda _:None,assemble=lambda *_:SimpleNamespace(pos=pos),
             same=lambda *_:True,answer_record=lambda *_:dict(truth_letter="A",truth_semantic=NONE,
             answer=dict(decode_ok=True,steps=2))):
            worker.run_pair(host,sample,dict(support={"R1":"R"}),old,store,SimpleNamespace(add=ledger.update),"fp",True)
        self.assertEqual(len(output),8)
        self.assertEqual((ledger["witness"],ledger["generations"],ledger["query_vision"]),(2,8,4))
        self.assertEqual([v for _,v in calls],list(VIEWS)*2)
        self.assertNotIn("truth_semantic",output["q","base","H"])
        self.assertEqual(output["q","base","I"]["truth_semantic"],NONE)


if __name__=="__main__":
    unittest.main()
