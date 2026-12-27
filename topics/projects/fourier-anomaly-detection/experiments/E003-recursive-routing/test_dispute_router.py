from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import torch
import dispute_router as dr
from frontend import P61,fit
from test_disputed import oracle


class Router(TestCase):
    def test_deterministic(self):
        rng=np.random.default_rng(101)
        support=rng.random((12,4,576),dtype=np.float32)
        bank=SimpleNamespace(normal=support,stats={P61:fit(support)})
        maps=rng.random((4,576),dtype=np.float32)*.3
        maps[:,[34,217]]+=1.1
        g=rng.random((576,13),dtype=np.float32)
        g/=np.linalg.norm(g,axis=1)[:,None]
        prompt=SimpleNamespace(query=torch.from_numpy(g).bfloat16(),shape=(24,24))
        f=SimpleNamespace(maps=maps,bank=bank,gram=g@g.T,p=prompt)
        s,meta=dr.pick(f,dr.CHECKS[0])
        j,_=dr.pick(f,dr.CHECKS[1])
        self.assertEqual(meta["branch"],"H")
        self.assertEqual(s[0],j[0])
        visual=dr.sha_tensor(prompt.query)
        for a in dr.ARMS:
            order,record=dr.pick(f,a)
            self.assertEqual(order.tolist(),oracle(maps[0],j,visual,a))
            self.assertEqual(record["dispute"]["m"],len(set(j)-set(s)))
            self.assertEqual(record["signals"],meta["signals"])
        f.maps=maps*.01
        del f._r28
        with patch.object(dr,"greedy",return_value=(s,dict(action=dr.live.bg.old.LOW_FIXED))) as op:
            for a in dr.CHECKS+dr.ARMS:
                order,record=dr.pick(f,a)
                self.assertEqual(record["branch"],"L")
                self.assertEqual(record["action"],"X_RO_2_FO")
                self.assertNotIn("dispute",record)
                np.testing.assert_array_equal(s,order)
            self.assertEqual(op.call_count,1)
