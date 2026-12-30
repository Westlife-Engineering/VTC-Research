"""Independent checks of O7 camera and position contrasts."""
import unittest
from itertools import product
import numpy as np

from e002 import inc_affinity_stats as st


class AffinityStats(unittest.TestCase):
    def test_decision_is_joint_not_head_or_role_selection(self):
        rows=[]
        for m,s,gap,phase,r in product(st.MODELS,st.SUPPORTS,st.a.GAPS,("live","center","live-roll"),("normal","N-V")):
            row=dict(model=m,support=s,gap=gap,phase=phase,role=r,lo=.1,metric="H",term="A")
            if m=="qwen" and phase=="center" and gap==26 and s=="R2":
                row["lo"]=0
            if m=="ad" and phase=="live" and s=="R2" and r=="N-V":
                row["lo"]=-.1
            rows.append(row)
        ad,qwen=list(st.decisions(rows))
        self.assertEqual((ad["content"],ad["normal_specific"],ad["phase_only"]),(1,0,0))
        self.assertEqual((qwen["content"],qwen["normal_specific"],qwen["phase_only"]),(0,0,1))

    def test_dependent_contrast(self):
        data={}
        for m,s,gap,phase,r,mode,i in product(st.MODELS,st.SUPPORTS,st.a.GAPS,st.a.PHASES,st.ROLES,st.a.MODES,["1","2"]):
            treatment = (m,s,gap,phase,r,mode)==("ad","R1",102,"live","normal","same")
            data[m,s,gap,phase,r,mode,i] = np.array([.125*treatment,.225 if treatment else .1,.1])
        result=st.contrasts(data,"R1",["2","1"])
        z=result["ad-qwen","102-26","live-center","N-V","A"]
        np.testing.assert_allclose(z,[[.125,.125,0]]*2)
        np.testing.assert_allclose(result["ad",26,"live","normal","A"],0)

    def test_mean_and_head_identity(self):
        line=["id"]*12+[".25",".375",".125","2"]
        heads=[line+[str(i)] for i in range(28)]
        st.check_agreement(line,iter(heads))
        for j in (0,13,16):
            rows=[r.copy() for r in heads]
            rows[2][j]="1"
            with self.assertRaises(ValueError):
                st.check_agreement(line,iter(rows))
        with self.assertRaises(ValueError):
            st.check_agreement([*line[:-1],"1"],iter([[*line[:-1],"1",str(i)] for i in range(28)]))


if __name__=="__main__":
    unittest.main()
