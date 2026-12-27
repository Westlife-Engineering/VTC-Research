"""Exact FP16 pixel lookup and fixed geometry for the locked Qwen2.5-VL towers."""
import numpy as np
import torch
from PIL import Image
from kernels import packed
from vision import prefix


def unpack(px,side):
    g=side//28
    return px.reshape(g,g,2,2,3,2,14,14).permute(0,2,6,1,3,7,4,5).reshape(side,side,3,2)


class Layout:
    """All buffers belong to a single serial request stream, one tower and one grid."""
    def __init__(self,e,side):
        assert side in (392,672)
        self.side=side
        self.e=e
        device=e.device
        values=np.arange(side*side,dtype=np.int64)%256
        arr=np.repeat(values.astype(np.uint8).reshape(side,side,1),3,axis=2)
        im=Image.fromarray(arr)
        px,grid=prefix.pixels(e,im,side)
        sample=unpack(px,side)
        self.table=sample[0,:256,:,0].T.contiguous().reshape(-1)
        self.bias=torch.arange(3,dtype=torch.long,device=device)*256
        self.rgb=torch.empty_like(torch.from_numpy(arr),device=device)
        self.rgb.copy_(torch.from_numpy(arr))
        state=packed.geometry(e,px,grid,side,check=True)
        self.order=state.inverse.argsort()
        self.meta=state.rotary,state.window,state.full,state.inverse
        self.tile=0 if side==392 else None
        if side==392:
            packed.dense_masks(side,device)
        assert torch.equal(self.pixels(),px)
        assert torch.equal(self.state().x,state.x)

    def resize(self,im):
        assert im.mode=="RGB"
        return im.resize((self.side,self.side),Image.Resampling.BICUBIC)

    def send(self,resized):
        assert resized.mode=="RGB" and resized.size==(self.side,self.side)
        self.rgb.copy_(torch.from_numpy(np.array(resized,copy=True)))

    def pixels(self):
        g=self.side//28
        y=self.table[self.rgb.long()+self.bias]
        z=y.view(g,2,14,g,2,14,3).permute(0,3,1,4,6,2,5)
        return z.unsqueeze(5).expand(-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1176)

    def state(self):
        x=self.e.vi.patch_embed(self.pixels())
        x=x.reshape(-1,4,1280).index_select(0,self.order).reshape(-1,1280)
        return prefix.State(x,*self.meta,0,self.side)

    def begin(self,im):
        self.send(self.resize(im))
        return self.state()

    def resume(self,x,depth):
        return prefix.State(x,*self.meta,depth,self.side)

    def advance(self,state,target):
        return packed.advance(self.e,state,target,tile=self.tile)
