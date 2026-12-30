import unittest

from e002.inc_h3_stats import FIELDS, aggregate


class WordStatisticsTest(unittest.TestCase):
    def test_joint_uses_same_images(self):
        d = {}
        for role in ("N","V"):
            for menu in ("base","shift"):
                for pid in ("a","b"):
                    key=("qwen","contrast",menu,pid,role)
                    raw={k:0 for k in FIELDS}
                    ok = int(pid=="a" or menu=="base")
                    d[key]=dict(raw,correct=ok,rank1=ok,concrete=ok if role=="V" else 1-ok,
                                bf16_tie=int(menu=="shift"),gate=2 if menu=="base" else -1)
        v=aggregate(d,["a","b"],"V","contrast","joint")
        n=aggregate(d,["a","b"],"N","contrast","joint")
        self.assertEqual(v["correct"].tolist(),[1,0])
        self.assertEqual(v["concrete"].tolist(),[1,0])
        self.assertEqual(n["concrete"].tolist(),[0,1])
        self.assertEqual(v["bf16_tie"].tolist(),[1,1])
        self.assertEqual(n["gate"].tolist(),[.5,.5])


if __name__=="__main__":
    unittest.main()
