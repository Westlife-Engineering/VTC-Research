"""DScale7 train-only labels, prompts, IDs and answer-blind allocation."""
from collections import Counter
from copy import deepcopy
import os
import unittest

from lt import axis_questions as aq
from lt.data_build import LOC, NEG, NONE, TYPES, render
from lt.locks import ROOT
from lt.view_diversity import FIELDS, N, REPLAY, WINDOW, paired_train, rows_hash


def sample(i):
    positive = i%2 == 0
    visibility = "visible" if positive else "invisible" if i%4 == 1 else "normal"
    counts = [1,1,1,1]
    counts[(i//2)%4] = 6
    row = dict(group_id=i,view_id=str(i),camera="C1",rgb_sha256=str(i),role="train",support_role="train",
               support_view_ids=["ref"],support_group_ids=["s"],supports=["u"],support_sha256s=["h"],
               visibility=visibility,mask_pixels=9 if positive else 0,quadrant_counts=counts if positive else [],
               loc=list(LOC)[(i//2)%4] if positive else NONE, code="PS" if positive else NONE,questions={})
    for f,menu,truth in (("vis",dict(Yes="Yes",No="No"),"Yes" if positive else "No"),
                         ("type",TYPES|NEG,row["code"]),("loc",LOC|NEG,row["loc"])):
        render(row,f,menu,list(menu),truth)
    return row


class Labels(unittest.TestCase):
    def test_all_axes(self):
        layout = aq.design(24,24)
        for i,expected in enumerate((("left","upper"),("right","upper"),("left","lower"),("right","lower"))):
            r = sample(i*2)
            r["quadrant_counts"][(i+1)%4] += 1
            r["mask_pixels"] = 10  # inclusive 60% boundary
            original = deepcopy(r)
            self.assertEqual(tuple(aq.answers(r).values()),expected)
            for plan in layout[:2]:
                self.check_variants(r,plan)
            self.assertEqual(r,original)
        for i in (1,3):
            r = sample(i)
            self.assertEqual(set(aq.answers(r).values()),{NONE})
            self.check_variants(r,layout[i])

    def check_variants(self,r,layout):
        first,last,both,reword = [aq.transform_one(r,layout,a)["questions"] for a in aq.ARMS]
        for group in (first,last,both,reword):
            self.assertEqual(group["type"],r["questions"]["type"])
        for f,changed,unchanged in (("vis",first,last),("loc",last,first)):
            source = r["questions"][f]
            self.assertEqual(changed[f],both[f])
            self.assertEqual(unchanged[f],source)
            rq = reword[f]
            self.assertEqual({**source,"prompt":rq["prompt"],"question_id":rq["question_id"],
                              "semantic_field":f},rq)
            self.assertEqual(source["prompt"].splitlines()[1:],rq["prompt"].splitlines()[1:])
            self.assertEqual(len({q["question_id"] for q in (source,rq,both[f])}),3)
            q = both[f]
            self.assertEqual(q["letters"],list("ABC"))
            self.assertEqual(q["semantic_answer"],aq.answers(r)[q["semantic_field"]])
            self.assertEqual(q["option_ids"][q["answer"]],q["semantic_answer"])
            self.assertEqual(q["answer"],q["letters"][q["target"]])
            self.assertEqual(q["prompt"].splitlines(),[aq.STEMS[q["semantic_field"]],
                             *(f"{a}. {aq.OPTIONS[q['semantic_field']][v]}" for a,v in q["option_ids"].items()),
                             "Answer with one option letter only."])
        self.assertEqual({both[f]["semantic_field"] for f in ("vis","loc")},set(aq.AXES))

    def test_rejection(self):
        for changes in (dict(mask_pixels=10,quadrant_counts=[5,3,1,1]),dict(mask_pixels=0),
                        dict(quadrant_counts=[1,1,1,6]),dict(role="other"),dict(support_role="other")):
            with self.assertRaises(ValueError):
                aq.answers(dict(sample(0),**changes))
        with self.assertRaises(ValueError):
            aq.answers(dict(sample(1),mask_pixels=5))
        with self.assertRaises(ValueError):
            aq.transform([sample(1)],"factored")

    def test_blind_balance(self):
        layout = aq.design(N)
        self.assertEqual(layout,aq.design(N))
        for i,plan in enumerate(layout):
            self.assertEqual(set(v[0] for v in plan.values()),set(aq.AXES))
            if i<12:
                # Deliberately change both truth and view ID at the same position.
                p,n = [aq.transform_one(sample(j),plan,"factored") for j in (0,1)]
                for slot in ("vis","loc"):
                    self.assertEqual(p["questions"][slot]["prompt"],n["questions"][slot]["prompt"])
        for start in range(0,N,WINDOW):
            group = layout[start:start+WINDOW]
            for slot in ("vis","loc"):
                self.assertEqual(set(Counter(x[slot] for x in group).values()),{64})
                for offset in range(3):
                    c = Counter(x[slot] for x in group[offset::3])
                    self.assertEqual(len(c),12)
                    self.assertEqual(set(c.values()),{21,22})


@unittest.skipUnless(os.environ.get("DSCALE7_CHECK_TRAIN") == "1","requires locked train files")
class Train(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        rows = paired_train(ROOT)
        layout = aq.design(N)
        for r,plan in zip(rows,layout,strict=True):
            Labels().check_variants(r,plan)
        self.assertEqual(rows_hash(rows),REPLAY)
        report = aq.inventory(rows)
        for arm in aq.ARMS:
            for axis in aq.AXES:
                if arm == "reword":
                    continue
                menus = report["arms"][arm]["tasks"][axis]["menu_answers"]
                self.assertEqual(len(menus),6)
                self.assertEqual({sum(c.values()) for c in menus.values()},{384 if arm=="factored" else 192})
                self.assertTrue(all(len(c)==3 for c in menus.values()))
