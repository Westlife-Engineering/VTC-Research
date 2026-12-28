"""Synthetic V7e checks. No predictions, model weights or registry writes."""
import unittest
from unittest.mock import patch

from lt import shift_breakdown as sb


def prediction(state="visible", vis="B", loc="C"):
    row = dict(visibility=state, questions={})
    arm = {}
    for f,ids,logits,letter in (
        ("vis", ["No","Yes"], [1,2], vis),
        ("type", ["scratch","pit",sb.NONE], [3,3,2], "A"),
        ("loc", ["left","right",sb.NONE], [2,1,4], loc),
    ):
        letters = list("ABC"[:len(ids)])
        target = (1 if f == "vis" else 0) if state == "visible" else (0 if f=="vis" else 2)
        row["questions"][f] = dict(question_id=f, letters=letters, option_ids=dict(zip(letters,ids)),
                                   answer=letters[target], semantic_answer=ids[target], target=target)
        arm[f] = dict(first_id=0, pred=letter, logits=logits)
    return row, arm


class TestShiftBreakdown(unittest.TestCase):
    def test_empty_and_concrete_tie(self):
        out = sb.observe(*prediction())
        self.assertEqual((out["type_rank"],out["loc_rank"],out["loc_gap"]), (0,1,-2))
        self.assertTrue(out["concrete"] and out["vis"] and out["type"])
        self.assertFalse(out["strict_attrs"] or out["actual"] or out["loc"])

    def test_strict_menu_requires_unique_candidate(self):
        row, arm = prediction()
        arm["type"]["logits"] = [4,3,2]
        arm["loc"].update(pred="A", logits=[4,1,4])
        out = sb.observe(row,arm)
        self.assertTrue(out["actual"] and out["strict_attrs"])
        self.assertFalse(out["strict_menu"])
        arm["loc"]["logits"][0] = 5
        self.assertTrue(sb.observe(row,arm)["strict_menu"])

    def test_invalid_not_no(self):
        out = sb.observe(*prediction(vis="eos"))
        self.assertFalse(out["valid"] or out["vis"])
        self.assertTrue(out["vis_menu"])
        self.assertEqual(out["disagree"], 1)
        self.assertNotIn("concrete", sb.observe(*prediction(state="normal")))

    def test_invalid_greedy(self):
        with self.assertRaisesRegex(ValueError,"nonmaximal"):
            sb.observe(*prediction(loc="A"))

    def test_failure_directions(self):
        row, arm = prediction()
        bad = sb.observe(row,arm)
        arm["loc"].update(pred="A", logits=[5,1,1])
        good = sb.observe(row,arm)
        rows = [dict(state="visible", constant=a, mean=b, EE=a, LE=b, group=i)
                for i,(a,b) in enumerate(((bad,good),(good,bad),(good,good)))]
        items = list(sb.failures("dev1",rows))
        self.assertEqual([i["wrong_arm"] for i in items], ["constant","mean"])
        self.assertTrue(all(i["no_or_empty"]=="loc" and i["n"]==1 for i in items))
        counts = next(i for i in sb.counts("dev1","visible",rows) if i["metric"]=="actual")
        self.assertEqual((counts["up"],counts["down"],counts["delta"]), (1,1,0))

    @patch.object(sb, "DRAWS", 32)
    def test_within_product_excludes_between_product_pairs(self):
        rows = []
        for product,bias in (("p",0),("q",5)):
            for state in ("visible","normal","invisible"):
                y = int(state=="visible")
                rows.append(dict(product=product, group=len(rows), state=state,
                    constant={f+"_gap":bias+y for f in sb.TASKS},
                    mean={f+"_gap":y for f in sb.TASKS}))
        out = next(sb.separation("dev1",rows))
        self.assertEqual((out["constant"],out["mean"]), (.75,1.))
        self.assertEqual((out["within_constant"],out["within_mean"]), (1.,1.))

    def test_offset_uses_other_panel_only(self):
        row, arm = prediction()
        a = sb.observe(row,arm)
        b = dict(a, loc_gap=3, loc=True, actual=True)
        rows = [dict(state=s,constant=a,mean=b) for s in sb.ps.ev.BASE]
        fit = [dict(constant=a,mean=dict(a,loc_gap=-1))]
        got = list(sb.translate("dev1",rows,"dev2",fit))
        loc = next(t for t in got if t["metric"]=="loc" and t["subset"]=="visible")
        self.assertEqual((loc["offset"],loc["translated"],loc["mean_only"]), (1,0,1))
        fit[0]["mean"]["loc_gap"] = 0
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(sb.translate("dev1",rows,"dev2",fit))


if __name__ == "__main__":
    unittest.main()
