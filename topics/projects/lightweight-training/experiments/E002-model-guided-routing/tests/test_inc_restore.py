"""S10. Verify dense restoration and sparse witnesses without loading a model."""
import copy
import unittest

import torch

from e002 import inc_restore_check as check


class Restore(unittest.TestCase):
    def setUp(self):
        self.t,self.p = [0,7],[35]
        self.u = [i for i in range(576) if 6*(i//96)+(i%24)//4 not in self.t+self.p]
        self.x = torch.arange(576*3).reshape(576,3).float().bfloat16()
        self.y = -self.x-5
        self.k = [0,1,3,51,100,101,102,103,470,480,571,575]

    def test_routes_and_budgets(self):
        m = dict(readable=self.u,truth=self.t,placebo=self.p)
        for key,n,reference in (("d",576,576),("u",528,576),("k",12,16)):
            cells,ref,stats = check.coordinates(key,m,self.k)
            self.assertEqual((len(cells),len(ref),sum(stats.values())),(n,reference,n))
            if key=="k":
                self.assertEqual(cells,self.k)
            if key=="d":
                self.assertEqual(stats,dict(t=32,p=16,u=528))
            if key=="u":
                self.assertEqual(stats["u"],528)

    def test_splice(self):
        keep,direct,chosen = map(torch.tensor,(self.u,sorted(set(range(576))-set(self.u)),self.k))
        x,y = self.x.clone(),self.y.clone()
        vals,cert = check.w.merge(x,y,keep,direct,chosen)
        self.assertTrue(torch.equal(vals[0],self.y[self.u]))
        expected = torch.stack([self.y[i] if i in self.u else self.x[i] for i in range(576)])
        self.assertTrue(torch.equal(vals[1],expected) and torch.equal(vals[2],expected[self.k]))
        self.assertTrue(torch.equal(self.x,x) and torch.equal(self.y,y))
        _,base = check.w.merge(x,x,keep,direct,chosen)
        self.assertEqual(cert["fixed"],base["fixed"])
        self.assertNotEqual(cert["chosen"],base["chosen"])
        links = {r:{} for r in check.w.ROUTES}
        z = {"arms":{a:dict(answers=links,rows=base if a=="a" else cert) for a in check.w.ARMS}}
        mark = format(sum(1<<i for i in self.u),"0144x")
        frame = dict(hashes={"a":{"z":base["full"]}},delta={a:{"z":dict(bitmap=mark)} for a in z["arms"]})
        entry = dict(query_sha=base["full"],row_hashes=[None,None,base["chosen"],None],query_cells=self.k)
        check.splice_check(z,frame,entry,5)
        with self.assertRaises(ValueError):
            check.splice_check(z,frame,entry,0)
        bad = copy.deepcopy(z)
        bad["arms"]["p"]["rows"]["fixed"] = "a"*64
        with self.assertRaisesRegex(ValueError,"fixed"):
            check.splice_check(bad,frame,entry,5)
        bad = copy.deepcopy(z)
        bad["arms"]["p"]["rows"] = base
        with self.assertRaisesRegex(ValueError,"silent"):
            check.splice_check(bad,frame,entry,5)

    def test_no_exposed_selection(self):
        fixed = sorted(set(range(576))-set(self.u))
        vals,_ = check.w.merge(self.x,self.y,torch.tensor(self.u),torch.tensor(fixed),torch.tensor(fixed[:12]))
        self.assertTrue(torch.equal(vals[2],self.x[fixed[:12]]))
        self.assertEqual(check.w.ARMS,check.w.vision.ARMS)
