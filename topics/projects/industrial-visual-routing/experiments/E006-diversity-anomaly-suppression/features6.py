"""Frozen Qwen feature taps, product libraries and exact FP32 nearest neighbors."""
from __future__ import annotations

from time import perf_counter, time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from common6 import (REV, ENGINE, check_image, digest, hashfile, keyset, load, p, publish,
                     put, require)

BLOCKS = (8,16,24,32)
RANKS = (16,32,64,128,256)
WINDOWS = (1,3,5)
BANK_BLOCK = 2048  # verbatim E005 merger GEMM boundaries
PATCH_BLOCK = 4608
EPS = 1e-8


def normalize(x):
    return F.normalize(x.float(), dim=-1, eps=EPS)


def tensor_hash(x):
    import hashlib
    data = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def inverse_window(vi, grid):
    """Qwen groups four consecutive patch rows, then permutes the *groups* by window."""
    require(grid.tolist()==[[1,48,48]] and vi.spatial_merge_size==2 and vi.spatial_merge_unit==4,
            'only direct 672, single image')
    idx, _ = vi.get_window_index(grid.cpu())
    stride = vi.window_size//vi.patch_size//vi.spatial_merge_size
    require(stride == 4, 'unexpected visual window')
    # Independent numbered raster including row ends and both sides of each window.
    expected = [24*(by+dy)+bx+dx for by in range(0,24,stride) for bx in range(0,24,stride)
                for dy in range(stride) for dx in range(stride)]
    require(idx.tolist()==expected, 'window permutation')
    inv = idx.argsort()
    cells = torch.arange(48*48).view(24,2,24,2).permute(0,2,1,3).reshape(576,4)
    restored = cells[idx].reshape(2304).view(576,4)[inv]
    expected_patch = torch.tensor([[48*(2*(i//24)+y)+2*(i%24)+x for y in range(2)
                                    for x in range(2)] for i in range(576)])
    require(torch.equal(restored, expected_patch), 'wrong patch alignment')
    return inv


class Vision:
    def __init__(self, engine, specs):
        self.engine, self.specs = engine, specs
        self.vi = engine.model.visual
        require(len(self.vi.blocks)==32, 'unrecognized Qwen vision tower')
        self.inv = inverse_window(self.vi, torch.tensor([[1,48,48]])).to(engine.device)

    @torch.inference_mode()
    def __call__(self, sample, *, verify=False, capture=True):
        require(sample['prompt'] == p.PROMPT, 'wrong question')
        im = check_image(sample)
        blocks, hooks = {}, []
        if capture:
            for n in BLOCKS:
                def get(module, args, output, n=n):
                    blocks[n] = output
                hooks.append(self.vi.blocks[n-1].register_forward_hook(get))
        try:
            inp, mapping, _ = self.engine.prepare(sample, im, self.specs.spec('D'))
        finally:
            im.close()
            for handle in hooks:
                handle.remove()
        require(inp.visual_tokens.shape==(576,3584) and inp.visual_tokens.dtype==torch.bfloat16
                and mapping['grid']==[[1,48,48]] and len(mapping['input_ids'])==613
                and inp.input_ids.shape==(1,613), 'Qwen input drift')
        mapping['canvas'] = list(mapping['canvas'])
        if capture:
            require(tuple(blocks)==BLOCKS and all(x.shape==(2304,1280) and x.dtype==torch.bfloat16
                                                 for x in blocks.values()), 'unexpected tap output')
            if verify:
                check = self.vi.merger(blocks[32]).index_select(0, self.inv)
                require(torch.equal(check,inp.visual_tokens) and tensor_hash(check)==mapping['visual_hash'],
                        'block 32 merger/position mismatch')
            blocks = {n:x.view(576,4,-1).index_select(0,self.inv).reshape(2304,-1)
                      for n,x in blocks.items()}
        return inp, mapping, blocks


def stable_neighbors(x, normal, k=20, block=BANK_BLOCK):
    """Global stable ordering by (clamped FP32 distance, reference order, row)."""
    require(k <= len(normal) and x.dtype==normal.dtype==torch.float32, 'bad search input')
    values = indices = None
    best = x.new_full((len(x),), -torch.inf)
    for i, bank in enumerate(normal.split(block)):
        product = x @ bank.T
        best = torch.maximum(best, product.amax(dim=1))
        dist = 1. - product.clamp_(-1,1)
        pos = torch.argsort(dist, dim=1, stable=True)[:,:k].contiguous()
        vals = dist.gather(1,pos)
        pos.add_(i*block)
        if indices is None:
            values, indices = vals, pos
        else:
            # Earlier chunks precede later chunks in every equal-distance run.
            joined = torch.cat((values, vals), dim=1)
            order = torch.argsort(joined, dim=1, stable=True)[:,:k]
            indices = torch.cat((indices,pos), dim=1).gather(1,order)
            values = joined.gather(1,order)
    a0 = 1. - best.clamp(-1,1)
    require(torch.equal(a0, values[:,0]) and torch.isfinite(values).all(), 'NN merge drift')
    return a0, values, indices


def patch_scores(q, bank, need_template=False, block=PATCH_BLOCK):
    """2304 queries; exclude no references. R is max over four patches and first image."""
    q = normalize(q)
    best = q.new_full((len(q),), -torch.inf)
    ref = None
    for part, b in enumerate(bank.split(block)):
        sim = q @ b.T
        best = torch.maximum(best, sim.amax(dim=1))
        if part==0 and need_template:
            require(len(b)>=2304, 'split template')
            ref = sim[:,:2304].reshape(-1,4,2304).amax(dim=(1,2)).clamp(-1,1)
        del sim
    return (1.-best.clamp(-1,1)).reshape(-1,4).amax(dim=1), ref


def loo_distances(normal, rows=576, block=BANK_BLOCK):
    """Remove every row of the probe image; never just a diagonal or same-position row."""
    require(normal.size(0)%rows==0 and normal.size(0)>=2*rows, 'short LOO bank')
    out = []
    for i, x in enumerate(normal.split(rows)):
        best = x.new_full((rows,), -torch.inf)
        for j, b in enumerate(normal.split(block)):
            scores = x @ b.T
            start = max(0,i*rows-j*block)
            stop = min(len(b),(i+1)*rows-j*block)
            if stop>start:
                scores[:,start:stop] = -torch.inf
            best = torch.maximum(best, scores.amax(1))
        out.append(1.-best.clamp(-1,1))
    return torch.stack(out)


def local_stats(loo, side, shape=24):
    """Population standard deviation on the clipped local window over all bank images."""
    require(side in WINDOWS and loo.ndim==2 and loo.shape[1]==shape**2, 'bad window')
    x = loo.cpu().reshape(-1,shape,shape)
    r = side//2
    pairs = []
    for y in range(shape):
        for i in range(shape):
            v = x[:,max(0,y-r):y+r+1,max(0,i-r):i+r+1]
            sd, mu = torch.std_mean(v, unbiased=False)
            pairs.append(torch.stack((mu,sd)))
    return torch.stack(pairs,dim=1).contiguous()


def fit_pca(normal, max_rank=256):
    """One deterministic symmetric eigendecomposition per product, in FP32."""
    x = normal.cpu().float()
    center = x.mean(0)
    x = x-center
    cov = x.T @ x / (len(x)-1)
    spectrum, vectors = torch.linalg.eigh(cov,UPLO='L')
    spectrum = spectrum.flip(0).contiguous()
    basis = vectors[:,-max_rank:].flip(1).contiguous()
    # Fix the sign convention for the saved eigenvectors.
    pivots = basis.abs().argmax(0,keepdim=True)
    basis.mul_(basis.gather(0,pivots).sign())
    err = float((basis.T@basis - torch.eye(max_rank)).abs().max())
    require(torch.isfinite(spectrum).all() and (spectrum[1:]<=spectrum[:-1]).all()
            and err<=1e-4 and float(spectrum[max_rank-1])>0, 'bad PCA basis')
    return center.contiguous(), basis, spectrum, err


def pca_scores(unit, center, basis, ranks=RANKS):
    x = unit-center
    coeff = x @ basis
    out = {}
    for r in ranks:
        residual = x - coeff[:,:r] @ basis[:,:r].T
        value = torch.linalg.vector_norm(residual,dim=-1)
        out[r] = value
    stacked = torch.stack(list(out.values()))
    require(torch.isfinite(stacked).all() and (stacked[1:] <= stacked[:-1]+2.e-5).all(),
            'non-monotone PCA residual')
    return out


def build(vision, refs, historical, dest, stamp):
    t0 = perf_counter()
    data = {'merger':[]}
    for n in BLOCKS:
        data[f'layer{n}'] = []
    records = []
    for i, s in enumerate(refs):
        require(s['split']=='dev' and s['official']=='train' and s['gold']==0, 'wrong normal role')
        inp, mapping, blocks = vision(s, verify=True)
        data['merger'].append(inp.visual_tokens.cpu())
        for n in BLOCKS:
            data[f'layer{n}'].append(blocks[n].cpu())
        record = dict(id=s['id'], group_id=s['group_id'], image=s['sha256'],
                      visual_hash=mapping['visual_hash'])
        require(historical['references'][i]==record, 'historical reference mismatch')
        records.append(dict(**record, input_hash=mapping['input_hash'], position_hash=mapping['position_hash']))
        if i==0 or (i+1)%8==0:
            print('reference',s['category'],i+1,len(refs),time(),flush=True)
    torch.cuda.synchronize()
    t1 = perf_counter()
    tensors = {k: torch.cat(v) for k,v in data.items()}
    del data
    merger = tensors['merger']
    require(tensor_hash(merger)==historical['bank_hash'] and list(merger.shape)==historical['shape']
            and len(records)==len(historical['references']), 'bank does not reproduce E005')
    normalized = torch.cat([normalize(b) for b in merger.to(vision.engine.device).split(BANK_BLOCK)])
    loo = loo_distances(normalized)
    tensors['loo'] = loo.cpu()
    for n in WINDOWS:
        tensors[f'window{n}'] = local_stats(loo, n)
    t2 = perf_counter()
    center,basis,spectrum,orth = fit_pca(normalized)
    tensors.update(center=center,basis=basis,spectrum=spectrum)
    t3 = perf_counter()
    fingerprints = {k:dict(sha=tensor_hash(t), shape=list(t.shape), dtype=str(t.dtype),
                           bytes=t.numel()*t.element_size()) for k,t in tensors.items()}
    info = dict(revision=REV, engine=ENGINE, protocol=stamp, keyset=keyset(refs),
                product=refs[0]['category'], dataset=refs[0]['source'], order=records,
                bank_hash=historical['bank_hash'], tensors=fingerprints, orthogonality=orth,
                loo_std_floor={n:int((tensors[f'window{n}'][1]<1.e-6).sum()) for n in WINDOWS},
                layer32_remerges=len(refs), inv_window_hash=tensor_hash(vision.inv))
    temp = dest/'bank.partial'
    save_file(tensors, str(temp), metadata={'e006':digest(info)})
    info.update(sha256=hashfile(temp),size=temp.stat().st_size,
                timing=dict(vision=t1-t0,loo=t2-t1,pca=t3-t2,write=perf_counter()-t3))
    temp.chmod(0o400)
    publish(temp,dest/'bank.safetensors')
    put(dest/'bank.json',info,pretty=True)
    return info


class Bank:
    """Contains one product only. All routes use the same immutable normalized rows."""
    def __init__(self, path, expected, refs, device, protocol, receipt_hash):
        require(hashfile(path/'bank.json')==receipt_hash, 'wrong elected bank metadata')
        info = load(path/'bank.json')
        require(info['protocol']==protocol, 'stale intermediate feature cache')
        file = path/'bank.safetensors'
        require(info['keyset']==keyset(refs) and info['revision']==REV and info['engine']==ENGINE
                and info['bank_hash']==expected['bank_hash'] and info['size']==file.stat().st_size
                and info['sha256']==hashfile(file), 'bad cached bank')
        data = load_file(str(file),device='cpu')
        require(set(data)==set(info['tensors']), 'incomplete bank')
        self.hash = info['bank_hash']
        self.signature = info['sha256']
        self.merger = data['merger'].to(device)
        self.unit = torch.cat([normalize(x) for x in self.merger.split(BANK_BLOCK)])
        self.layers = {}
        for n in BLOCKS:
            # Keep no high dimensional pairwise matrix. Only one layer chunk is temporary.
            self.layers[n] = normalize(data[f'layer{n}'].to(device))
        self.center = data['center'].to(device)
        self.basis = data['basis'].to(device)
        self.windows = {n:data[f'window{n}'].to(device) for n in WINDOWS}

    def features(self, merger, blocks):
        x = normalize(merger)
        sim = x @ x.T
        a0, distances, indices = stable_neighbors(x,self.unit)
        layer_anomaly = {}
        for n in BLOCKS:
            score, ref = patch_scores(blocks[n],self.layers[n],n==16)
            layer_anomaly[n] = score
            if n==16:
                reference16 = ref
        a4 = pca_scores(x,self.center,self.basis)
        a5 = {n:(a0-pair[0])/pair[1].clamp_min(1.e-6) for n,pair in self.windows.items()}
        return dict(merger=merger, first_merger=self.merger[:576], unit_merger=x, sim=sim,
                    a0=a0, nn_distances=distances, nn_indices=indices, unit_bank=self.unit,
                    layer_anomaly=layer_anomaly, reference16=reference16,
                    patches16=blocks[16].view(576,4,-1), a4=a4, a5=a5)

