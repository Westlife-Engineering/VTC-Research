"""Repack an existing 392/7×7 bank exactly without re-encoding references."""
import torch
from accelerated.front import Layout
from retrieval.tiles import Tile
from synth.blocked import BlockBank


def unpack_references(original):
    assert isinstance(original,BlockBank) and original.shape==(196,4,1280) and original.tile==7
    assert tuple(original.keys.shape)==(4,9*9*8*4,1280)
    # The four 7x7 tile interiors contain each reference vector exactly once.
    matrix=original.keys.view(2,2,9,9,8,4,1280)
    core=matrix[:,:,1:8,1:8]
    return core.permute(4,0,2,1,3,5,6).reshape(8,196,4,1280)


def retile(original):
    refs=unpack_references(original)
    check=BlockBank(refs,7)
    for k in ("keys","order","inverse","far"):
        assert torch.equal(getattr(check,k),getattr(original,k))
    return Tile(refs,2,7)


class StripedLayout(Layout):
    """Caller owns the lifetime of the Stripes worker pool."""
    def __init__(self,engine,pool):
        self.pool=pool
        super().__init__(engine,392)

    def resize(self,im):
        return self.pool(im,self.side)
