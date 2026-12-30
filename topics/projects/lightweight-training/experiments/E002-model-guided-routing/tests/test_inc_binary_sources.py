"""Whole key-space joins for N9 and B8, using no run data."""
from itertools import product
from pathlib import Path
from unittest.mock import patch
import unittest

from e002 import inc_shift_stats as align, inc_subspace_stats as space
from e002.inc_binary_contrasts import X_MANIFEST,ROLES
from e002.inc_fuse_stats import SUPPORTS

ROOT=Path("/test")
SOURCE=str(ROOT/"dataset")
N=360


def fixture():
    return {str(i):dict(product="p"+str(i%18),batch="b"+str(i//180),camera="c"+str(i%5),bin="tiny",
            code="QS",support={s:"ref_"+s for s in SUPPORTS},**{t:dict(view_id=t+str(i)) for t in ROLES})
            for i in range(N)}


class SourceCheck(unittest.TestCase):
    def test_shift_keys(self):
        pairs=fixture()
        records=[]
        for s,r,c,(i,p),role in product(SUPPORTS,align.ROUTES,align.CELLS,pairs.items(),ROLES):
            mask="1" if role=="visible" else ""
            records.append(dict(support=s,route=r,cell=c,pair_id=i,role=role,view_id=p[role]["view_id"],
                   product=p["product"],camera=p["camera"],batch=p["batch"],code=p["code"],bin=p["bin"],
                   support_view_id=p["support"][s],accepted="1",dx="1",dy="0",offgrid="1",
                   g16=".5",query_pixels="q",ref_pixels="s",retained_mask=mask,coverage=mask,changed="1"))
        old=[dict(support=s,pair_id=i,arm=a,method=m,policy="batch")
             for s,i,a,m in product(SUPPORTS,pairs,[*align.ROUTES.values(),"geometry"],align.METHODS)]
        def grab(root,name,proof):
            if name=="shift":
                return records,dict(n=N,source=SOURCE)
            self.assertEqual(name,"geom-fuse")
            return old,{}
        with patch.object(align,"cohort",return_value=(pairs,None,X_MANIFEST)), \
             patch.object(align,"read",return_value='{"gate":true,"manifest":"'+X_MANIFEST+'","n":1440}'), \
             patch.object(align.binary,"source",side_effect=grab):
            _,idx,base,_=align.load(ROOT)
            self.assertEqual(len(idx),17280)
            self.assertEqual(idx["R1","all28","00","0","visible"]["view_id"],"visible0")
            self.assertEqual(len(base),3600)
            records[-1]=records[0]
            with self.assertRaises(ValueError):
                align.load(ROOT)

    def test_subspace_keys(self):
        pairs=fixture()
        models=["qwen","ad"]
        rows,base=[],[]
        for m,s,(i,p),t in product(models,SUPPORTS,pairs.items(),ROLES):
            common=dict(model=m,support=s,pair_id=i,role=t,view_id=p[t]["view_id"],ref=p["support"][s],
                        product=p["product"],camera=p["camera"],batch=p["batch"],code=p["code"],bin=p["bin"],
                        m="0",yes="1",tie="0",invalid="0",answer_sha256="same")
            base.append(dict(**common,mode="a",row_sha=i))
            rows.extend(dict(**common,arm=a,parent_sha=i) for a in space.ARMS)
        def source(root,name,proof):
            if name=="subspace":
                return rows,dict(n=N,source=SOURCE,models=models)
            self.assertEqual(name,"mlp")
            return base,{}
        with patch.object(space,"cohort",return_value=(pairs,None,X_MANIFEST)), \
             patch.object(space.b,"source",side_effect=source):
            _,_,idx,_=space.load(ROOT)
            self.assertEqual(len(idx),14400)
            self.assertEqual(idx[("ad","R2","70","normal"),"r"]["view_id"],"normal70")
            rows[-1]=rows[0]
            with self.assertRaises(ValueError):
                space.load(ROOT)
