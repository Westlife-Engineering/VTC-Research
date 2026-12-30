"""CPU checks for menu support, disjoint sampling and alarm-only changes."""
import unittest
from e002.inc_sem import plan, NONE, ARMS
from e002.inc_sem_check import choice


def pair(n):
    return dict(pair_id=str(n), product="p", camera="C2", support=dict(R1="ref"),
                visible=dict(view_id="a"+str(n), group_id="v"+str(n)),
                normal=dict(view_id="n"+str(n), group_id="n"+str(n)))


def data(n):
    return {("a"+str(i),"type"):dict(truth_semantic=str(i%2), menu=dict(A="0", B="1", C=NONE)) for i in range(n)}


class TestSemantic(unittest.TestCase):
    def test_menu_and_camera(self):
        a,b = pair(0),pair(1)
        self.assertEqual(len(plan([a,b], data(2))),1)
        q = data(2)
        for item in q.values():
            del item["menu"]["B"]
        self.assertFalse(plan([a,b],q))
        b["camera"]="C1"
        self.assertFalse(plan([a,b],data(2)))

    def test_hash_order_and_no_reuse(self):
        pairs = [pair(i) for i in range(12)]
        x = plan(pairs, data(12))
        self.assertEqual(x,plan(reversed(pairs),data(12)))
        self.assertTrue(x)
        self.assertEqual(len({i for g in x.values() for i in g["pairs"]}),2*len(x))

    def test_delta_and_gate(self):
        def row(a,b):
            return dict(menu=dict(A="0",B="1",C=NONE),scores=dict(A=a,B=b,C=0.),kind="type",
                        answer=dict(text="C",bf16_tie=False))
        rows={s:row(-2,-3) for s in ARMS}
        rows.update(toN_A=row(3,2),toN_B=row(2,1))
        x=choice(rows, ["0","1"])
        self.assertEqual(x["delta"]["relay"],0)
        self.assertEqual(x["changes"]["toN_A"]["gate"],5)
        rows["toN_B"]=row(1,2)
        self.assertEqual(choice(rows,["0","1"])["delta"]["relay"],2)


if __name__=="__main__":
    unittest.main()
