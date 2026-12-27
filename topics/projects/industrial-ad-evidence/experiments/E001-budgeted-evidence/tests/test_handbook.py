"""Independent prompt, direction and two-by-two exchange checks for OQ."""
from collections import Counter
import unittest

import numpy as np

from handbook.panel import CHAPTERS,FORMS,TITLES,questions
from handbook.score import compare,prediction,margin,transitions
from handbook.offsets import average,measure,sign,pred4


class Handbook(unittest.TestCase):
    def test_counterbalanced_pair(self):
        c = "screw"
        b = {name:dict(sentence="Characteristic "+str(i)+".") for i,name in enumerate(CHAPTERS[c])}
        q = questions(c,b)
        self.assertEqual(set(q),{a+str(j) for a in FORMS for j in range(2)})
        for k in ("linked","crossed"):
            for j in (0,1):
                self.assertEqual(Counter(q[k+str(j)].split()),Counter(q["linked0"].split()))
                a = q[k+str(j)].splitlines()[1]
                self.assertIn(TITLES[CHAPTERS[c][j]],a)
                self.assertIn("Characteristic "+str(j^int(k=="crossed")),a)
        for j in range(2):
            self.assertEqual(q["notes"+str(j)].splitlines()[:3],q["notes0"].splitlines()[:3])

    def test_answer_and_alignment(self):
        def z(s,stop="eos"):
            return dict(raw=s,stop=stop,scores=[-2,4])
        for j in (0,1):
            self.assertEqual(prediction(z(" B.\n"),j),1-j)
            self.assertEqual(prediction(z("B."),j,True),-1)
            self.assertEqual(margin(z("B"),j),12*j-6)
            self.assertEqual(prediction(z("AB"),j),-1)
            self.assertEqual(prediction(z("B","cap"),j),-1)

    def test_shared_bias_and_real_decisions(self):
        y = np.array([0,0,1,1])
        pairs = np.array([[0,2],[0,3],[1,2],[1,3]])
        a = np.array([[3.,2.],[1.,1.],[-2.,-4.],[-5.,-1.]])
        def panel(s):
            return [dict(score=q,pred=sign(q),strict=sign(q),caps=0) for q in s]
        first,_,base = compare(panel(a),y,pairs)
        second,_,shift = compare(panel(a+7),y,pairs)
        self.assertEqual([base["two_directions"],shift["two_directions"]],[4,4])
        self.assertEqual([base["four_right"],shift["four_right"]],[4,0])
        self.assertEqual(transitions(first,second)["four_gain"],4)
        s = a.reshape(1,2,2,2)
        self.assertEqual(average(s).shape,(1,1,1,2))
        self.assertTrue(np.array_equal(measure(s)[1],pred4(sign(s))))
        self.assertEqual(measure(s,eps=1)[1].sum(),1)
