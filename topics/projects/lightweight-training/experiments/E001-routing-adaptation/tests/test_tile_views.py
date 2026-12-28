"""CPU-only Z2 preflight with the local processor, unweighted blocks and synthetic RGB."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel as Vision,
    Qwen2_5_VisionRotaryEmbedding,
)

from lt.host import AutoProcessor, Host, MODEL, Qwen2_5_VLForConditionalGeneration, Text
from lt.resolution import LOW, packed_positions, window_order
from lt.tile_views import (PLANS, VERSION, TileHost, cache_key, join_flat, join_rgb, split_flat,
                           split_rgb, stitch, tile_encoder, _ident, _publish)


def synthetic():
    rng=np.random.default_rng(42)
    return Image.fromarray(rng.integers(0,256,(1024,1024,3),dtype=np.uint8))


def digest(t):
    return sha256(t.contiguous().numpy().tobytes()).hexdigest()


class Pass(nn.Module):
    def forward(self,x,**kwargs):
        return x


class FakeTower(nn.Module):
    """Run the installed window order, positions, hook paths and inverse, with no attention."""
    get_window_index=Vision.get_window_index
    rot_pos_emb=Vision.rot_pos_emb
    forward=Vision.forward
    fullatt_block_indexes=(7,15,23,31)
    window_size,patch_size,spatial_merge_size,spatial_merge_unit=112,14,2,4
    gradient_checkpointing=False

    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList(Pass() for _ in range(32))
        self.rotary_pos_emb=Qwen2_5_VisionRotaryEmbedding(40)

    def patch_embed(self,x):
        return torch.cat((x,x[:,:104]),dim=1)

    def merger(self,x):
        return x.reshape(-1,5120)[:,:3584]


class FakeLanguage:
    get_rope_index=Qwen2_5_VLForConditionalGeneration.get_rope_index
    config=SimpleNamespace(image_token_id=151655,video_token_id=151656,vision_start_token_id=151652,
                           vision_config=SimpleNamespace(spatial_merge_size=2,tokens_per_second=2))

    def get_input_embeddings(self):
        return lambda ids:torch.zeros(len(ids),3584,dtype=torch.bfloat16)


class TileViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True,use_fast=False)
        cls.rgb=LOW.rgb(synthetic())
        cls.row=dict(image="q#"+"a"*64,image_sha256="a"*64,view_id="q",
                     supports=["r#"+"b"*64],support_sha256s=["b"*64],support_view_ids=["r"])

    def host(self,path):
        vi=FakeTower().eval()
        grid=torch.tensor([[1,32,32]])
        idx,_=vi.get_window_index(grid)
        model=FakeLanguage()
        return SimpleNamespace(side=448,n=256,taps=(16,),grid=grid,inverse=idx.argsort(),vi=vi,
                               proc=self.proc,device="cpu",hits=0,writes=0,cache_dir=path,
                               text=Text(self.proc,model,448),model=model,
                               rgb=lambda uri:self.rgb if uri.startswith("q") else
                               self.rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))

    def test_rgb_and_processor(self):
        native=self.rgb
        tiles=split_rgb(native)
        self.assertEqual(join_rgb(tiles).tobytes(),native.tobytes())
        x=np.asarray(native)
        for tile,(y,z) in zip(tiles,((0,0),(0,224),(224,0),(224,224)),strict=True):
            np.testing.assert_array_equal(np.asarray(tile),x[y:y+224,z:z+224])
        p=self.proc.image_processor
        whole=p(images=[native],return_tensors="pt")
        self.assertEqual(whole.image_grid_thw.tolist(),[[1,32,32]])
        pieces=[]
        for tile in tiles:
            part=p(images=[tile],return_tensors="pt",do_resize=False)
            self.assertEqual(part.image_grid_thw.tolist(),[[1,16,16]])
            pieces.append(part.pixel_values)
        for a,b in zip(split_flat(whole.pixel_values),pieces,strict=True):
            self.assertTrue(torch.equal(a,b))
        flat=join_flat(pieces)
        self.assertTrue(torch.equal(whole.pixel_values,flat))
        print(json.dumps(dict(rgb=sha256(native.tobytes()).hexdigest(),flatten=digest(flat),
                              shape=list(flat.shape),dtype=str(flat.dtype),pixels=448**2,
                              max_error=(flat-whole.pixel_values).abs().max().item())),flush=True)
        with self.assertRaises(ValueError):
            split_rgb(tiles[0])
        with self.assertRaises(ValueError):
            split_flat(flat[:-1])

    def test_grid(self):
        parts=[]
        for y,x in ((0,0),(0,8),(8,0),(8,8)):
            ids=[(y+i)*16+x+j for i in range(8) for j in range(8)]
            parts.append(torch.tensor(ids)[:,None]*4+torch.arange(4))
        self.assertTrue(torch.equal(stitch(parts).flatten(),torch.arange(1024)))
        with self.assertRaises(ValueError):
            stitch(parts[:3])
        host=self.host(None)
        local=tile_encoder(host)
        self.assertTrue(torch.equal(host.inverse,torch.tensor(window_order(448)).argsort()))
        self.assertTrue(torch.equal(local.inverse,torch.tensor(window_order(224)).argsort()))
        self.assertIs(local.vi,host.vi)

    def test_plans_cache_and_positions(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as folder:
            root=Path(folder)
            host=self.host(root)
            plans={k:TileHost(host,k) for k in PLANS}
            trace=plans["TT"].trace(self.row)
            with self.assertRaises(FileNotFoundError):
                plans["WW"].images(self.row)
            with self.assertRaises(FileNotFoundError):
                plans["TT"].images(self.row,must_hit=True)
            self.assertFalse(list(root.iterdir()))
            for uri,vid,sha,mode in plans["WW"]._images(self.row):
                key=cache_key(vid,sha,mode)
                ident=_ident(key)
                self.assertEqual(ident,LOW.ident(vid,sha,(16,)))
                data=Host.visual(host,host.rgb(uri))
                torch.save(dict(key=key,id=ident,data=data),root/(ident+".pt"))
            native={p:sha256(p.read_bytes()).hexdigest() for p in root.glob("*.pt")}
            first=plans["WW"].images(self.row)
            self.assertFalse(torch.equal(first.q["z"],first.refs[0]["z"]))
            fresh=plans["TT"].images(self.row)
            for a,b in ((first.q,fresh.q),(first.refs[0],fresh.refs[0])):
                for attr in ("z","h16"):
                    self.assertTrue(torch.equal(a[attr],b[attr]))
            self.assertEqual((host.writes,plans["TT"].tile_calls),(2,8))
            self.assertFalse(host.vi.blocks[15]._forward_hooks)
            for name,proxy in plans.items():
                t=proxy.trace(self.row)
                for letter,role in zip(name,("query","reference"),strict=True):
                    self.assertEqual(t[role]["key"]==t[role]["native_key"],letter=="W")
                    self.assertEqual(t[role]["cold_tower_calls"],1 if letter=="W" else 4)
                self.assertIs(proxy.text,host.text)
                routes=proxy.images(self.row,must_hit=True)
                self.assertEqual(routes.hw,(16,16))
                self.assertTrue(torch.equal(first.q["z"],routes.q["z"]))
                self.assertTrue(torch.equal(first.refs[0]["h16"],routes.refs[0]["h16"]))
            self.assertEqual((host.hits,host.writes),(10,2))
            self.assertTrue(all(sha256(p.read_bytes()).hexdigest()==h for p,h in native.items()))
            question=dict(prompt="Test?\nA. Yes\nB. No",letters=["A","B"])
            grids=[torch.arange(0,256,16),torch.arange(0,256,4)]
            slots=[dict(idx=idx,z=feat["z"][idx]) for idx,feat in zip(grids,(fresh.refs[0],fresh.q))]
            _,pos,_,_=Host.pack(host,slots,question)
            raw=host.text.encode(question["prompt"],("A","B"),1)[-1]
            bare=host.proc.tokenizer.encode(raw,add_special_tokens=False)
            self.assertTrue(torch.equal(pos,packed_positions(bare,[448,448],[a.tolist() for a in grids])))
            path=root/VERSION/(trace["query"]["key"]+".pt")
            item=torch.load(path,map_location="cpu",weights_only=True)
            self.assertFalse(_publish(path,item))
            item["data"]["z"][0,0]+=10
            with self.assertRaises(ValueError):
                _publish(path,item)
            self.assertFalse(list(path.parent.glob("*.tmp")))
            item["key"]["boxes"]=[]
            torch.save(item,path)
            with self.assertRaises(ValueError):
                plans["TW"].images(self.row,must_hit=True)

    def test_reject(self):
        host=self.host(None)
        with self.assertRaises(ValueError):
            TileHost(host,"other")
        t=TileHost(host,"TT")
        with self.assertRaises(ValueError):
            t.images(self.row,slots=[1])
        with self.assertRaises(ValueError):
            t.images(self.row,cache=False)
        with self.assertRaises(ValueError):
            t.trace(dict(self.row,image_sha256="x"))
        host.taps=(8,16,24)
        with self.assertRaises(ValueError):
            TileHost(host,"TT")


if __name__=="__main__":
    unittest.main()
