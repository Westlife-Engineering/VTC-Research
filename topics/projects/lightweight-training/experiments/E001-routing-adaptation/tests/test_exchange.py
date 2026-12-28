import itertools
import os
import unittest

import numpy as np
import torch

from lt.exchange import ARMS, FEATURES, both_menus, propose
from lt.routes import Routes


class ExchangeTest(unittest.TestCase):
    def test_ties_and_all_combinations(self):
        blank=np.zeros(256)
        sim=np.ones((256,256))
        for k in (16,64):
            p=propose(k,blank,blank,blank,blank,sim)
            self.assertEqual(p.parent,tuple(range(k)))
            self.assertEqual(set(p.drop),set(range(k-8,k)))
            self.assertEqual(list(p.take[:6]),list(range(k,k+6)))
            self.assertEqual(p.features.shape,(8,len(FEATURES)))
            self.assertEqual(len(FEATURES),len(set(FEATURES)))
            for mask in itertools.product((False,True),repeat=8):
                out=p.select([i for i,a in enumerate(mask) if a])
                self.assertEqual(len(set(out)),k)
                self.assertEqual(len(set(out)-set(p.parent)),sum(mask))
                self.assertTrue(set(range(k-8))<=set(out))
                self.assertEqual(sorted(out),out)
            for bad in ([8],[-1],[False],[1,1]):
                with self.assertRaises(ValueError):
                    p.select(bad)

    def test_independent_endpoints(self):
        generator=torch.Generator().manual_seed(1)
        def feat():
            return dict(z=torch.randn(256,16,generator=generator).bfloat16(),
                        h16=torch.randn(256,4,8,generator=generator),hw=(16,16))
        query,ref=feat(),feat()
        r=Routes(query,[ref])
        for k in (16,64):
            parent=r.route("wide",k)["idx"].tolist()
            insert=set()
            remove=set()
            for j,name in enumerate(ARMS[1:]):
                item=r.route(name,k)
                new=item["idx"].tolist()
                m=item["meta"]
                self.assertEqual([j],m["chosen"])
                self.assertEqual(new,sorted(new))
                self.assertEqual(set(new)-set(parent),{m["take"][j]})
                self.assertEqual(set(parent)-set(new),{m["drop"][j]})
                insert.add(m["take"][j])
                remove.add(m["drop"][j])
                self.assertEqual(item["sources"],[[i] for i in new])
                self.assertTrue(torch.equal(item["z"],query["z"][new]))
                self.assertEqual("exchange_features" in m,j==0)
                again=Routes(query,[ref]).route(name,k)
                self.assertEqual(m,again["meta"])
            self.assertEqual(len(insert),8)
            self.assertEqual(len(remove),8)

    def test_training_only(self):
        with self.assertRaises(ValueError):
            both_menus({},dict(action="eval",panels=["dev1"]))

    def test_bad_inputs(self):
        blank=np.zeros(256)
        sim=np.ones((256,256))
        with self.assertRaises(ValueError):
            propose(32,blank,blank,blank,blank,sim)
        sim[0,3]=np.nan
        with self.assertRaises(ValueError):
            propose(64,blank,blank,blank,blank,sim)


    @unittest.skipUnless(os.environ.get("LT_EXCHANGE_REPLAY")=="1","real training cache")
    def test_route(self):
        from pathlib import Path
        import json,hashlib,torch
        from lt.routes_map_extract import panel,load
        from lt.exchange import ARMS,FEATURES,both_menus,plan,ROUTE_SHA
        from lt.learn import inputs
        from lt.host import slot_info
        from lt.routes import Routes
        spec=json.loads(Path('configs/y1.json').read_bytes())
        c=dict(**spec['common'],slots=[0],ref_k=[16],manifests={"route":ROUTE_SHA})
        seen=set()
        trace=hashlib.sha256()
        total=0
        for r in panel():
         f,q=both_menus(r,c)
         assert len(q)==len(f)==6 and all(a['answer']!=b['answer'] and a['semantic_answer']==b['semantic_answer'] for a,b in zip(q[:3],q[3:]))
         if r['category'] in seen: continue
         seen.add(r['category'])
         pair=Routes(load(r["view_id"],r["image_sha256"])[0],[load(r["support_view_ids"][0],r["support_sha256s"][0])[0]])
         for k in [16,64]:
            p=plan(pair,k)
            for arm in ARMS:
                a=inputs(pair,arm,k,c)
                b=inputs(pair,arm,k,dict(c,feature="map"))
                assert torch.equal(a[1]['z'],b[1]['z']) and torch.equal(a[0]['z'],b[0]['z'])
                assert torch.equal(a[1]['idx'],b[1]['idx']) and b[1]['extra'].shape==(k,8)
                trace.update(json.dumps(slot_info(b),sort_keys=True,allow_nan=False).encode())
                total+=1
        self.assertEqual((len(seen),total,len(FEATURES)), (24,432,69))
        print(len(seen),total,len(FEATURES),trace.hexdigest())
