"""CPU tests of input separation, tie handling, paired direction and order stability."""
from copy import deepcopy
import unittest

import numpy as np

from lt import product_prior as p


def sample(group, code="HS", loc="upper-left", cam="C1"):
    row = dict(role="train", group_id=group, category="x", camera=cam, visibility="visible",
               support_view_ids=["s"], code=code, loc=loc, questions={})
    for field,y in zip(p.ATTRS, (code,loc)):
        options = p.NAMES[field]
        ids = dict(zip("ABCDEFGHI", options))
        lines = ["Unused"] + [f"{k}. {options[v]}" for k,v in ids.items()] + ["Answer with one option letter only."]
        row["questions"][field] = dict(question_id=group+field, option_ids=ids, letters=list(ids),
                                       semantic_answer=y, prompt="\n".join(lines))
    return row


class ProductTests(unittest.TestCase):
    def test_scope_and_order(self):
        train = [sample("a"),sample("b","PS"),sample("c")]
        test = sample("z")
        test["role"] = "design"
        with self.assertRaises(ValueError):
            p.Prior(train+[test],"type")
        fits = {f:p.Prior(train,f) for f in p.ATTRS}
        ref = p.predict([test],fits)
        changed = deepcopy(test)
        changed.update(group_id="different", code="PS", loc="lower-right", visibility="normal")
        for q in changed["questions"].values():
            q.update(question_id="unused", semantic_answer="unused", target=-1)
            q["prompt"] = q["prompt"].replace("Unused", "Different stem")
        new = p.predict([changed],fits)
        for key in ref:
            np.testing.assert_array_equal(ref[key],new[key])
        self.assertEqual(ref["hier"][0,0], "HS")

    def test_smoothing_and_rotation(self):
        train = [sample(str(i)) for i in range(7)] + [sample("z","PS",cam="C2")]
        model = p.Prior(train,"type")
        opts = p.menu(train[0],"type")
        x = model.predict("x","C2",opts)
        y = model.predict("x","C2",opts[4:]+opts[:4])
        self.assertEqual((x["hier"],x["cell"]), ("HS","PS"))
        for k in ("hier","cell","product","camera","global_mode"):
            self.assertEqual(x[k], y[k])
        self.assertNotEqual(x["first_displayed"], y["first_displayed"])
        self.assertEqual(model.predict("new","new",opts)["hier"], "HS")

    def test_semantic_ties(self):
        r = sample("a")
        arm = {}
        for f,q in r["questions"].items():
            order = list(q["option_ids"].values())
            scores = [int(x in (q["semantic_answer"],order[1])) if x!=p.NONE else 2 for x in order]
            arm[q["question_id"]] = dict(pred=q["letters"][-1],option_order=order,logits=scores)
        v = p.readout([r],arm)
        self.assertEqual(v["raw"][0,0],p.NONE)
        self.assertEqual(v["split"][0].tolist(), [0.5,0.5,0.25])
        self.assertEqual(v["unique"][0,2], "?@?")
        self.assertNotEqual(v["specific"][0,0],p.NONE)

    def test_rescued_and_echo(self):
        c = p.contrast(np.array(list("abcde")),np.array(list("abade")),np.array(list("abccb")))
        self.assertEqual((c["rescued"],c["lost"],c["retained"]), (1,2,2))
        self.assertEqual(c["rescued"]-c["lost"], c["correct"]-c["reference_correct"])
        self.assertEqual(c["same_wrong"],0)

    def test_difference_and_robust(self):
        rows = [sample("a"),sample("b","PS","lower-left"),sample("c",cam="C2")]
        truth = np.array([[p.ea.semantic(r,f) for f in (*p.ATTRS,"joint")] for r in rows])
        swapped = truth[[1,0,2]]
        pairs = list(p.matched(rows,truth,{"swapped":swapped}))
        self.assertTrue(all(d["pairs"]==d["swapped"]==1 and d["both"]==0 for d in pairs))
        a = dict(hier=swapped,hier_slot=truth,nb=truth,specific=truth)
        b = {**a,"specific":swapped}
        res = list(p.robust(rows,truth,a,b))
        self.assertTrue(all(d["correct"]==1 and d["lo"] is None for d in res))
        self.assertTrue(all(d["lost"]==2 for d in res if d["rule"]=="nb"))


if __name__ == "__main__":
    unittest.main()
