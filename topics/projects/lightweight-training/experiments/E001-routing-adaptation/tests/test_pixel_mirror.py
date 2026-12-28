from __future__ import annotations

import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from lt.pixel_mirror import (NONE, PLANS, QUADS, VERSION, PixelMirrorHost, _ident, _publish,
                             cache_key, mirror_flat, mirror_rgb, mirror_semantic, mirrored_target)
from lt.resolution import LOW


def question(values, target):
    letters=list("ABCDE"[:len(values)])
    return dict(prompt="fixed",letters=letters,option_ids=dict(zip(letters,values)),
                target=target,semantic_answer=values[target])


def image():
    y,x=np.indices((448,448))
    return Image.fromarray(np.stack([x%251,y%251,(x+2*y)%251],axis=2).astype(np.uint8))


class Mock:
    side,n,taps,device=448,256,(16,),"cpu"
    def __init__(self,root):
        self.cache_dir=root
        self.hits=self.writes=self.encodes=0

    def rgb(self,uri):
        return image()

    def visual(self,im):
        self.encodes+=1
        return self.data(float(im.getpixel((0,0))[2]))

    @staticmethod
    def data(v):
        return dict(hw=(16,16),z=torch.full((256,3584),v,dtype=torch.bfloat16),
                    h16=torch.full((256,4,1280),v,dtype=torch.bfloat16))


class PixelTest(unittest.TestCase):
    def setUp(self):
        self.row=dict(view_id="q",image_sha256="a"*64,image="q#"+"a"*64,
                      support_view_ids=["r"],support_sha256s=["b"*64],supports=["r#"+"b"*64])

    def test_flat_mirror_at_every_scale(self):
        x=torch.arange(448*448).view(448,448)
        def pack(a):
            # Independent enumeration of each patch grid and local pixel coordinates.
            y=torch.arange(16).view(16,1,1,1,1,1)*28+torch.arange(2).view(1,1,2,1,1,1)*14
            x=torch.arange(16).view(1,16,1,1,1,1)*28+torch.arange(2).view(1,1,1,2,1,1)*14
            t=a[y+torch.arange(14).view(14,1),x+torch.arange(14)]
            return t.reshape(1024,196).repeat(1,6)
        p=pack(x)
        for axis,dim in (("h",1),("v",0)):
            self.assertTrue(torch.equal(mirror_flat(p,axis),pack(x.flip(dim))))
            self.assertTrue(torch.equal(mirror_flat(mirror_flat(p,axis),axis),p))
            raw=image()
            out=mirror_rgb(raw,axis)
            np.testing.assert_array_equal(np.asarray(out),np.flip(np.asarray(raw),dim))
        self.assertTrue(torch.equal(mirror_flat(p,"identity"),p))
        with self.assertRaises(ValueError):
            mirror_rgb(image().resize((224,224)),"h")
        with self.assertRaises(ValueError):
            mirror_flat(p[:512],"v")

    def test_semantics_and_missing_binding(self):
        for plan,(qa,ra) in PLANS.items():
            bit={"h":1,"v":2,"identity":0}[qa]
            q=question(["HS@upper-left",NONE,"ZW@upper-right","HS@upper-right","ZW@upper-left"],0)
            original=copy.deepcopy(q)
            self.assertEqual(mirrored_target(q,"binding",plan),{0:0,1:3,2:None}[bit])
            self.assertEqual(q,original)
            for j,loc in enumerate(QUADS):
                self.assertEqual(mirror_semantic(loc,"loc",plan),QUADS[j^bit])
                self.assertEqual(mirror_semantic("HS@"+loc,"binding",plan),"HS@"+QUADS[j^bit])
                self.assertEqual(mirrored_target(question([NONE,*QUADS],j+1),"loc",plan),1+(j^bit))
            for field,value in (("vis","Yes"),("type","HS"),("loc",NONE),("binding",NONE)):
                self.assertEqual(mirror_semantic(value,field,plan),value)

    def test_key_role_and_read_only_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=Mock(Path(tmp))
            roles={name:PixelMirrorHost(h,name) for name in PLANS}
            info=roles["identity"].trace(self.row)["query"]
            self.assertEqual(info["key"],LOW.ident("q","a"*64,(16,)))
            ids={name:roles[name].trace(self.row) for name in PLANS}
            self.assertEqual(ids["both_h"]["query"],ids["query_h"]["query"])
            self.assertEqual(ids["both_v"]["reference"],ids["ref_v"]["reference"])
            self.assertEqual(len({i["query"]["key"] for i in ids.values()}),3)
            self.assertEqual(len({i["reference"]["key"] for i in ids.values()}),3)
            self.assertNotEqual(info["key"],_ident(cache_key("q","a"*64,"identity",(8,16,24))))
            with self.assertRaises(FileNotFoundError):
                roles["identity"].images(self.row)
            with self.assertRaises(FileNotFoundError):
                roles["both_h"].images(self.row,must_hit=True)
            self.assertEqual(h.encodes,0)
            self.assertEqual(list(h.cache_dir.iterdir()),[])
            for vid,sha in (("q","a"*64),("r","b"*64)):
                key=cache_key(vid,sha,"identity")
                token=_ident(key)
                torch.save(dict(key=key,id=token,data=Mock.data(0.)),h.cache_dir/(token+".pt"))
            def native():
                return {p.name:sha256(p.read_bytes()).digest() for p in h.cache_dir.glob("*.pt")}
            before=native()
            for axis in ("h","v"):
                roles["both_"+axis].images(self.row)
            self.assertEqual((h.encodes,h.writes,h.hits),(4,4,0))
            for name,host in roles.items():
                ref,query=host.rgb_pair(self.row)
                pair=host.images(self.row,must_hit=True)
                for im,data in ((query,pair.q),(ref,pair.refs[0])):
                    self.assertEqual(data["z"][0,0].item(),im.getpixel((0,0))[2])
            self.assertEqual((h.encodes,h.writes,h.hits),(4,4,14))
            self.assertEqual(before,native())
            roles["identity"].images(self.row,cache=False)
            self.assertEqual(h.encodes,6)
            self.assertEqual(before,native())

    def test_corrupt_cache_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=Mock(Path(tmp))
            host=PixelMirrorHost(h,"both_v")
            host.images(self.row)
            inf=host.trace(self.row)["query"]
            path=h.cache_dir/VERSION/(inf["key"]+".pt")
            item=torch.load(path,map_location="cpu",weights_only=True)
            self.assertFalse(_publish(path,item))
            item["data"]["z"][0,0]+=10
            before=sha256(path.read_bytes()).digest()
            with self.assertRaises(ValueError):
                _publish(path,item)
            self.assertEqual(before,sha256(path.read_bytes()).digest())
            self.assertFalse(list(path.parent.glob("*.tmp")))
            item["key"]["mirror_axis"]="h"
            torch.save(item,path)
            with self.assertRaises(ValueError):
                host.images(self.row,must_hit=True)
            with self.assertRaises(ValueError):
                host.images(self.row,(0,1))
            with self.assertRaises(ValueError):
                host.images(dict(self.row,image_sha256="bad"))
            h.taps=(8,16,24)
            with self.assertRaises(ValueError):
                PixelMirrorHost(h,"both_v")


if __name__=="__main__":
    unittest.main()
