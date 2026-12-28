"""Z2: four independent vision passes at native pixel scale, one global language grid."""
from functools import cached_property, partial
from hashlib import sha256
from types import SimpleNamespace

from PIL import Image
import torch

from .pixel_mirror import _checked_data, _ident, _publish, _read
from .resolution import LOW, window_order
from .routes import Routes

VERSION = "tile-views-v1"
PLANS = {name:tuple("whole" if x=="W" else "tile" for x in name)
         for name in ("WW","WT","TW","TT")}
BOXES = tuple((x,y,x+224,y+224) for y in (0,224) for x in (0,224))


def split_rgb(image):
    if image.mode!="RGB" or image.size!=(448,448):
        raise ValueError("expected 448 RGB after the single native resize")
    return tuple(image.crop(box) for box in BOXES)


def join_rgb(tiles):
    if len(tiles)!=4 or any(t.mode!="RGB" or t.size!=(224,224) for t in tiles):
        raise ValueError("expected four native 224 tiles")
    image=Image.new("RGB",(448,448))
    for tile,box in zip(tiles,BOXES,strict=True):
        image.paste(tile,box)
    return image


def split_flat(pixels):
    """Independent crop using Qwen's raster order of 2x2 patch groups."""
    if pixels.shape!=(1024,1176):
        raise ValueError("expected flattened processor output from one 448 image")
    grid=pixels.reshape(16,16,4,1176)
    return tuple(grid[i:i+8,j:j+8].reshape(256,1176) for i in (0,8) for j in (0,8))


def stitch(parts):
    """Four [64,...] local raster grids -> [256,...] original raster grid."""
    if len(parts)!=4 or any(p.shape[0]!=64 or p.shape!=parts[0].shape or
                             p.device!=parts[0].device or p.dtype!=parts[0].dtype for p in parts):
        raise ValueError("expected four aligned 8x8 grids")
    tiles=[p.reshape(8,8,*p.shape[1:]) for p in parts]
    return torch.cat([torch.cat(tiles[:2],1),torch.cat(tiles[2:],1)],0).flatten(0,1)


def join_flat(parts):
    if len(parts)!=4 or any(p.shape!=(256,1176) for p in parts):
        raise ValueError("expected flattened processor outputs from four 224 images")
    return stitch([p.reshape(64,4,1176) for p in parts]).flatten(0,1)


def cache_key(vid, source_sha, mode, taps=(16,)):
    if mode not in ("whole","tile") or tuple(taps)!=(16,):
        raise ValueError("unknown Z2 cache specification")
    key=LOW.key(vid,source_sha,taps)
    if mode=="tile":
        key.update(pixel_transform=VERSION,stage="after-448-rgb-before-processor",
                   boxes=[list(b) for b in BOXES],processor_resize=False,grid_thw=[1,16,16],
                   tower_calls=4,vision_positions="local",stitch="raster-8x8-to-16x16",
                   window_size=112,fullatt_block_indexes=[7,15,23,31])
    return key


def tile_encoder(host):
    """Share the frozen tower and processor. Never mutate global grid, hooks or language state."""
    vi=host.vi
    if (vi.window_size,vi.patch_size,vi.spatial_merge_size,tuple(vi.fullatt_block_indexes))!=(
            112,14,2,(7,15,23,31)):
        raise ValueError("unexpected tower geometry")
    grid=torch.tensor([[1,16,16]],dtype=torch.long)
    index,_=vi.get_window_index(grid)
    if index.tolist()!=window_order(224):
        raise ValueError("unexpected 224 vision window order")
    processor=partial(host.proc.image_processor,do_resize=False)
    return SimpleNamespace(vi=vi,proc=SimpleNamespace(image_processor=processor),grid=grid,
                           n=64,side=224,taps=(16,),device=host.device,
                           inverse=index.argsort().to(host.device))


class TileHost:
    """One-reference prepare/eval proxy. First plan letter is the query."""
    def __init__(self,host,name):
        if name not in PLANS or host.side!=448 or host.n!=256 or tuple(host.taps)!=(16,):
            raise ValueError("expected WW/WT/TW/TT on a 448 host with taps=[16]")
        self.host,self.name=host,name
        self.query,self.reference=PLANS[name]
        self.tile_calls=0

    def __getattr__(self,key):
        return getattr(self.host,key)

    def _images(self,row):
        ref=(row["supports"][0],row["support_view_ids"][0],row["support_sha256s"][0],self.reference)
        query=(row["image"],row["view_id"],row["image_sha256"],self.query)
        for uri,_,sha,_ in (ref,query):
            if len(sha)!=64 or not uri.endswith("#"+sha):
                raise ValueError("source digest mismatch")
        return ref,query

    def trace(self,row):
        def info(uri,vid,sha,mode):
            key=cache_key(vid,sha,mode)
            return dict(view_id=vid,sha256=sha,mode=mode,key=_ident(key),
                        native_key=LOW.ident(vid,sha,self.host.taps),resize=LOW.chain,
                        cold_tower_calls=4 if mode=="tile" else 1,
                        tower_side=224 if mode=="tile" else 448,pixels=448**2,
                        patches=1024,merged_tokens=256)
        ref,query=self._images(row)
        return dict(plan=self.name,version=VERSION,side=448,reference=info(*ref),
                    query=info(*query),language_grid=[16,16])

    @cached_property
    def encoder(self):
        return tile_encoder(self.host)

    @torch.no_grad()
    def _features(self,uri,vid,sha,mode,must_hit):
        key=cache_key(vid,sha,mode)
        ident=_ident(key)
        base=self.host.cache_dir
        path=(base if mode=="whole" else base/VERSION)/(ident+".pt")
        if path.exists():
            item=_read(path,key,ident)
            if mode=="tile" and item["native_rgb_sha256"]!=item["rgb_sha256"]:
                raise ValueError("tile RGB reassembly mismatch")
            self.host.hits+=1
            return {k:t.to(self.host.device) if torch.is_tensor(t) else t for k,t in item["data"].items()}
        if mode=="whole" or must_hit:
            raise FileNotFoundError(path)

        from .host import Host
        native=self.host.rgb(uri)
        tiles=split_rgb(native)
        if join_rgb(tiles).tobytes()!=native.tobytes():
            raise ValueError("lossy RGB split")
        outputs=[]
        for im in tiles:
            # Host.visual performs the local h16 inverse exactly once. z is already raster.
            part=Host.visual(self.encoder,im)
            self.tile_calls+=1
            if part["hw"]!=(8,8):
                raise ValueError("wrong tile output grid")
            outputs.append(part)
        data={k:stitch([d[k] for d in outputs]) for k in ("h16","z")}
        data["hw"]=(16,16)
        cpu={k:t.cpu() if torch.is_tensor(t) else t for k,t in data.items()}
        rgb=sha256(native.tobytes()).hexdigest()
        item=dict(key=key,id=ident,data=_checked_data(cpu),native_rgb_sha256=rgb,rgb_sha256=rgb)
        self.host.writes+=int(_publish(path,item))
        return data

    def images(self,row,slots=(0,),*,cache=True,must_hit=False):
        if tuple(slots)!=(0,) or not cache:
            raise ValueError("Z2 requires cached first reference")
        ref,query=self._images(row)
        return Routes(self._features(*query,must_hit),[self._features(*ref,must_hit)])

    def features(self,*args,**kwargs):
        raise ValueError("Z2 roles are fixed by images(row)")
