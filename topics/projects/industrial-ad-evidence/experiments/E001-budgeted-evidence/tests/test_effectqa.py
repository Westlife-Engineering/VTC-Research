import unittest

from effectqa.panel import eligible
from effectqa.questions import questions
from effectqa.score import stats


class EffectQA(unittest.TestCase):
    def setUp(self):
        self.answers = [dict(type="Dent",appearance="Concave",effect="Hard to stand"),
                        dict(type="Open",appearance="Ajar",effect="Leakage")]

    def test_matching(self):
        def case(path,side):
            return (dict(source="GoodsAD",category="can",id=path),self.answers[side])
        x = case("deformed/016_017.jpg",0)
        self.assertTrue(eligible(x,case("missing/016_020.jpg",1)))
        self.assertFalse(eligible(x,case("missing/015_020.jpg",1)))
        self.assertFalse(eligible(x,case("deformed/016_020.jpg",1)))
        self.answers[1]["effect"] = "Hard to stand."
        self.assertFalse(eligible(x,case("missing/016_020.jpg",1)))

    def test_prompts(self):
        d = dict(answers=self.answers,category="drink_can")
        x,y = (questions(d,i) for i in (0,1))
        self.assertEqual(x[:6],y[:6])
        self.assertTrue(all(a!=b for a,b in zip(x[6:],y[6:])))
        self.assertIn("A. Leakage",x[5])
        self.assertIn("B. Leakage",y[4])
        self.assertIn("Defect type: Open",y[6])
        self.assertNotIn("Open",x[6])
        self.assertNotIn("Concave",x[4])

    def test_contrast(self):
        def scored(scores):
            def fake(d):
                return dict(raw="AB"[int(d<0)],tokens=[0],scores=[d,0],stop="eos")
            return stats([[fake(d) for d in row] for row in scores],[0,1])
        r = scored([[5,-5],[-5,5]])
        self.assertEqual([r[k] for k in ("direction","four","stable","swap_ok","swaps","gap")],
                         [1,1,2,2,2,5])
        r = scored([[6,-6],[4,-4]])
        self.assertEqual([r[k] for k in ("direction","four","stable","swaps","gap")],[1,0,2,0,1])
        r = scored([[4,4],[4,4]])
        self.assertEqual([r[k] for k in ("direction","four","stable","swaps","gap")],[0,0,0,0,0])


if __name__=="__main__":
    unittest.main()
