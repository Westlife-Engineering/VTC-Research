"""The research-fold adapter requires no label or view fields in inference."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

from e002.config import load_pilot
from e002.questions import menu_for, make_question
from e002.inc_candidate import Gate, prompts, inspect_image, prepare_reference


class Candidate(unittest.TestCase):
    def setUp(self):
        self.gate=Gate(.5,-1.,2.,.5,.25,2.)
        self.menu=menu_for("example","type",42)

    def test_edges(self):
        self.assertFalse(self.gate.decide(.49))
        self.assertTrue(self.gate.keep(.50))
        self.assertFalse(self.gate.decide(.50,3.))
        self.assertTrue(self.gate.decide(.50,3.01))
        self.assertTrue(self.gate.decide(.75,1.01))
        with self.assertRaises(ValueError):
            self.gate.decide(.49,1.)
        with self.assertRaises(ValueError):
            self.gate.decide(.50)
        with self.assertRaises(ValueError):
            self.gate.decide(float("nan"))
        with self.assertRaises(ValueError):
            self.gate.decide(.9,float("inf"))
        with self.assertRaises(ValueError):
            Gate(.5,0,0,1,1,1)

    def test_visible_menu(self):
        item=dict(view_id="img",product="test",camera="C1",role="visible",
                  defect_code="HS",area_bin="small",small_batch=False)
        for k,q in prompts(self.menu).items():
            ref=make_question(item,"example",k,dict(binary="Yes",type="HS"),
                              self.menu if k=="type" else {},load_pilot())
            self.assertEqual(set(q),{"kind","options","body","max_new_tokens"})
            self.assertEqual(q,{a:ref[a] for a in q})
        with self.assertRaises(ValueError):
            prompts(dict(self.menu,B=self.menu["A"]))

    def test_image_interface_without_gpu(self):
        host=SimpleNamespace(lm=SimpleNamespace(prefix=load_pilot()["qa"]["prefix"]),
                             device="cpu",features=lambda px,grid,taps:(px,grid,taps))
        with patch("e002.images.load",return_value=("p","g")) as pixels, patch("e002.inc_hot.serve") as serve:
            ref=prepare_reference(host,Path("normal"))
            self.assertEqual(ref,("p","g",(16,24)))
            for g,m,alarm in [(.4,None,False),(.6,-.2,False),(.6,3,True)]:
                answer=dict(depth=16 if m is None else 32,g=g,alarm=alarm,
                            binary=None if m is None else {"scores":{"Yes":m,"No":0}},
                            type={"text":"B"} if alarm else None)
                serve.return_value=(answer,None,{})
                self.assertEqual(inspect_image(host,Path("test"),ref,self.menu,self.gate),answer)
                serve.assert_called_with(host,("p","g"),ref,self.gate.rules(),"fixed28",prompts(self.menu))
            self.assertEqual(pixels.call_count,4)
