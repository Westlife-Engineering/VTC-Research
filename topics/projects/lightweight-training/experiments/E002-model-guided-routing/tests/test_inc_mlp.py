import unittest

import numpy as np
import torch

from e002 import inc_mlp, inc_mlp_check as audit, inc_mlp_stats as stats


class BranchStudyTest(unittest.TestCase):
    def test_baseline_retention(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from e002.runlog import tensor_digest
        with TemporaryDirectory() as d:
            base=Path(d)
            x=torch.arange(3584*16).view(3584,16).to(torch.bfloat16).T
            f=base/(tensor_digest(x)+".bf16")
            before=x.clone()
            for _ in range(2):
                inc_mlp.cache_clean(base,x)
                self.assertTrue(torch.equal(x,before))
                self.assertEqual(len(list(base.iterdir())),1)
            restored=torch.frombuffer(bytearray(f.read_bytes()),dtype=x.dtype)
            self.assertTrue(torch.equal(x.flatten(),restored))
            f.write_bytes(f.read_bytes()[:-1])
            with self.assertRaises(AssertionError):
                inc_mlp.cache_clean(base,x)

    def test_masked_sibling_rank(self):
        mask = np.zeros((576,4),bool)
        mask[7,:2] = True
        mask[8,:1] = True
        mask[9] = True
        v = np.zeros((2,576,4))
        v[:,7] = [3,1,1,2]
        v[1,8] = [5,4,3,1]
        n, (first,second) = audit.rank(mask,v)
        self.assertEqual(n,2)
        self.assertEqual(first,(.625+.5)/2)
        self.assertEqual(second,(.625+1)/2)
        self.assertEqual(audit.rank(~mask,v),(n,[1-first,1-second]))
        self.assertEqual(audit.rank(mask&False,v),(0,[None,None]))

    def test_disjoint_selections(self):
        query={"visible":{"view_id":"v"},"normal":{"view_id":"n"}}
        old={("R1","all28",key+"::binary"):({"selection":{"query_cells":list(indices)}},None)
             for key,indices in (("v",range(12)),("n",range(12,24)))}
        touch=np.zeros((576,4),bool)
        touch[0,0]=True
        matched=audit.selected_mask(touch,query,old,"R1")
        self.assertTrue(np.array_equal(matched,touch))
        d=np.zeros((2,576,4))
        v=d.copy()
        v[:,0,0]=1
        self.assertEqual(audit.rank(matched,d),(1,[.5,.5]))
        self.assertEqual(audit.rank(matched,v),(1,[1.,1.]))

    def test_layout_is_private(self):
        from unittest.mock import patch
        full = dict(text_tokens=56, rows_ref=576, rows_query=576, length=1208, query_index="all")
        x = audit.positions(audit.parent.POOL,list(range(12)),56,False)
        with patch.object(audit.parent,"layout",return_value=(full,"template","hash",int(x.max()))):
            a = audit.packet(None,False,{"body":"check"},list(range(12)))[0]
            b = audit.packet(None,False,{"body":"check"},list(range(24,36)))[0]
        self.assertNotEqual(a["query_index"],b["query_index"])
        self.assertEqual((full["rows_ref"],full["rows_query"],full["query_index"]),(576,576,"all"))

    def test_distance(self):
        ref = {t:torch.ones((576,4,1280),dtype=torch.bfloat16) for t in ("h31","h32")}
        v = {t:x.clone() for t,x in ref.items()}
        v["h31"][15,2].neg_()
        x = inc_mlp.measure(ref,v)
        self.assertEqual(x.nbytes,audit.BYTES)
        self.assertAlmostEqual(x[0,15,2],2.,places=5)
        self.assertEqual((x>1.e-4).sum(),1)

    def test_wins_and_losses(self):
        data, index = {}, {}
        for i in range(360):
            index[i] = dict(product="phone_battery" if i<20 else "p"+str(i//20),
                     camera="c"+str(i%5),code="AK",batch=str((i%20)//10),bin="tiny")
            for m in stats.MODELS:
                for s in stats.SUPPORTS:
                    for mode in stats.MODES:
                        for r in stats.ROLES:
                            pos = r=="visible"
                            high = mode in ("a","f","u") or m=="qwen"
                            result = int(pos and high)
                            y = "Yes" if result else "No"
                            data[m,s,mode,r,i] = dict(m=result,yes=result,library=y,strict=y,period=y,
                                tie=0,invalid=0,changed_tie=0,**{k:result for k in stats.RANK})
        z = stats.summarize(data,index,[],draws=5)
        self.assertEqual(sum(t["passed"] for t in z["decision"] if t["test"]=="selectivity"),2)
        self.assertTrue(all(t["contrast"]==.5 for t in z["cross"] if t["metric"]=="within_auc"))
        k = next(t for t in z["flips"] if t["model"]=="ad" and t["mode"]=="g"
                 and t["reference"]=="a" and t["metric"]=="V_yes")
        self.assertEqual(k["lost"],360)
