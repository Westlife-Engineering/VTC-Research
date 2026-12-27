"""CPU-only synthetic checks. No checkpoint, study registration or image files."""
from __future__ import annotations

from itertools import product
import unittest

import numpy as np
from PIL import Image
import torch

import geometry_tower as gt
import mosaic_tower as mt
from test_mosaic_tower import Processor,host_fixture,mini


class Templates(Processor):
    def __call__(self,text,images,return_tensors):
        b = self.image_processor(images=images,return_tensors=return_tensors)
        n = int(b["image_grid_thw"].prod())//4
        ids = torch.ones((1,37+n),dtype=torch.long)
        ids[0,10:10+n] = 3
        ids[0,10+n:] = torch.arange(20,47)
        b.update(input_ids=ids,attention_mask=torch.ones_like(ids))
        return b


def positions(model,b,ids,mask,grid):
    t,h,w = grid[0].tolist()
    rows = [torch.arange(n) for n in (t,h//2,w//2)]
    xyz = torch.stack(torch.meshgrid(*rows,indexing="ij")).flatten(1)
    prefix = torch.arange(10).expand(3,-1)
    visual = xyz+10
    suffix = torch.arange(27).expand(3,-1)+visual.max()+1
    return torch.cat([prefix,visual,suffix],dim=1)[:,None,:]


def fixture():
    h = host_fixture()
    h.processor = Templates()
    h.q._build_position_ids = positions
    h.model.get_input_embeddings = lambda: lambda ids: ids[...,None].to(
        torch.bfloat16).expand(-1,-1,3584).contiguous()
    image = Image.fromarray(np.random.default_rng(108).integers(0,256,(421,305,3),np.uint8))
    return h,image


class Geometry(unittest.TestCase):
    def test_layout(self):
        for w,r in product(range(2),repeat=2):
            plan = gt.layout(w,r)
            s = 4 if not w else 2
            order = [12*(a+i)+b+j for a in range(0,12,s) for b in range(0,12,s)
                     for i in range(s) for j in range(s)]
            self.assertEqual(plan.window.tolist(),order)
            self.assertEqual(plan.keep.tolist(),[(1+r)*(24*y+x) for y,x in np.ndindex(12,12)])
            self.assertEqual(plan.keep[-1],550 if r else 275)
            self.assertEqual(plan.source.tolist(),list(range(576,720)))
            self.assertEqual(plan.window.dtype,np.int64)
            self.assertEqual(plan.keep.dtype,np.int64)
            self.assertEqual(plan.cu.dtype,np.int32)
            self.assertEqual(plan.cu.tolist(),list(range(0,577,4*s*s)))
        for bad in (-1,2,0.0,True,"1",None):
            with self.assertRaises(ValueError):
                gt.layout(bad,0)
            with self.assertRaises(ValueError):
                gt.layout(0,bad)

    @torch.inference_mode()
    def test_hf_and_independent_rope(self):
        h,im = fixture()
        batch = gt.inputs(h,im,check=True)
        vi = mini()
        px = batch.pixels
        self.assertEqual(px.shape,(576,1176))
        self.assertEqual(px.dtype,torch.bfloat16)
        for w,r in product(range(2),repeat=2):
            visual,info = gt._run(vi,batch,w,r,True)
            self.assertEqual(info["block_rows"],[576,576])
            self.assertEqual(info["pixels_sha"],mt._sha(px))
            self.assertEqual(info["active_sha"],mt._sha(visual))
            if w==r==0:
                gt._same(visual,vi(px,batch.low.grid))
            elif w==r==1:
                actual,control = mt.tower(vi,px,batch.high.grid,gt.layout(1,1),check=True)
                gt._same(visual,actual)
                self.assertEqual(control["audit"],{k:v for k,v in info["audit"].items() if k!="packed_sha"})

            # Build an independent dense 12x12 group order. Apply the model's
            # own frequency table to each original patch coordinate directly.
            s = 4 if not w else 2
            order = sorted(range(144),key=lambda i:((i//12)//s,(i%12)//s))
            coords = [(2*(1+r)*(i//12)+u,2*(1+r)*(i%12)+v)
                      for i in order for u in range(2) for v in range(2)]
            theta = vi.rotary_pos_emb(24*(1+r))[torch.tensor(coords)].flatten(1)
            self.assertEqual(info["audit"]["rotary_sha"],mt._sha(theta))
            emb = theta.repeat(1,2)
            state = vi.patch_embed(px).view(144,4,-1)[order].reshape(576,-1)
            lengths = torch.arange(0,577,4*s*s,dtype=torch.int32)
            for block,cu in zip(vi.blocks,[lengths,torch.tensor([0,576],dtype=torch.int32)],strict=True):
                state = block(state,cu_seqlens=cu,position_embeddings=(emb.cos(),emb.sin()))
            oracle = torch.empty_like(visual)
            oracle[order] = vi.merger(state)
            gt._same(visual,oracle)

    @torch.inference_mode()
    def test_diagonals_and_cross(self):
        h,im = fixture()
        batch = gt.inputs(h,im,check=True)
        observed = []
        hook = h.vi.patch_embed.register_forward_pre_hook(lambda m,args:observed.append(len(args[0])))
        try:
            answers = {}
            for w,r in product(range(2),repeat=2):
                x,info = gt.tower(h,batch,w,r,check=True)
                gt.check_pair(h,batch,x)
                self.assertEqual(info["active_sha"],mt._sha(x))
                self.assertEqual(info["window_lengths"],[16]*36 if w else [64]*9)
                self.assertEqual(info["global_blocks"],[7,15,23,31])
                for i,layer in enumerate(h.vi.blocks):
                    cu = [0,576] if i in (7,15,23,31) else gt.layout(w,r).cu.tolist()
                    self.assertEqual(layer.seen,(576,cu,576))
                for l in (0,1):
                    p,keep = gt.prompt(h,batch,x,l,check=True)
                    if l:
                        self.assertEqual(keep.tolist(),[48*y+2*z for y,z in np.ndindex(12,12)])
                    else:
                        self.assertIsNone(keep)
                    compact,mask,pos = h.compact(p,keep,True)
                    self.assertEqual(compact.shape,(1,181,3584))
                    self.assertEqual(pos[1:,0,153].tolist(),[32,32] if l else [21,21])
                    self.assertEqual(pos[:,0,154].tolist(),[34]*3 if l else [22]*3)
                    answers[w,r,l] = p,keep
        finally:
            hook.remove()
        self.assertEqual(observed,[576]*4)
        for bit in (0,1):
            p,keep = answers[bit,bit,bit]
            gt.check_diagonal(h,im,bit,p,keep)
            p2,k2,info = gt.prepare(h,im,bit,bit,bit)
            mt.assert_full(p,p2)
            self.assertEqual(info["w"],bit)
            self.assertEqual(info["r"],bit)
            if bit:
                gt._same(keep,k2)
            else:
                self.assertIsNone(k2)

    @torch.inference_mode()
    def test_reject_wrong_window_and_remove_hooks(self):
        h,im = fixture()
        batch = gt.inputs(h,im,check=True)
        def corrupt(block,args,kwargs):
            kwargs["cu_seqlens"] = torch.tensor([0,576],dtype=torch.int32)
        hook = h.vi.blocks[0].register_forward_pre_hook(corrupt,with_kwargs=True)
        try:
            with self.assertRaises(AssertionError):
                gt.tower(h,batch,0,1,check=True)
        finally:
            hook.remove()
        for m in (h.vi.patch_embed,*h.vi.blocks,h.vi.merger):
            self.assertFalse(m._forward_pre_hooks or m._forward_hooks)

    @torch.inference_mode()
    def test_no_high_pixel_path(self):
        h,im = fixture()
        high,low = mt.views(im)
        a = gt.inputs(h,(high,low),check=True)
        b = gt.inputs(h,(Image.new("RGB",high.size,"red"),low),check=True)
        c = gt.inputs(h,(high,Image.new("RGB",low.size,"red")),check=True)
        gt._same(a.pixels,b.pixels)
        self.assertNotEqual(a.packed_sha,c.packed_sha)
        for w,r in product(range(2),repeat=2):
            x,info = gt.tower(h,a,w,r,check=True)
            y,other = gt.tower(h,b,w,r,check=True)
            gt._same(x,y)
            self.assertEqual(info,other)
            for l in (0,1):
                p,_ = gt.prompt(h,a,x,l)
                q,_ = gt.prompt(h,b,y,l)
                mt.assert_full(p,q)
        # Bad suffix coordinates must fail even though the visible image IDs still agree.
        a.high.pos[:,:,-1] -= 1
        with self.assertRaises(AssertionError):
            gt.check_pair(h,a,x)
        for bad in (a.pixels[:-1],a.pixels.float(),a.pixels.T):
            with self.assertRaises(ValueError):
                gt.tower(h,a._replace(pixels=bad),0,0)
        for bad in (x[:-1],x.float()):
            with self.assertRaises(ValueError):
                gt.prompt(h,a,bad,0)
        with self.assertRaises(ValueError):
            gt.prepare(h,im,0,1,2)


if __name__=="__main__":
    unittest.main()
