"""CPU-only checks on the first four warm rows and synthetic frozen-host features."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import PIL
import torch
import transformers
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration, Qwen2_5_VisionTransformerPretrainedModel)

from .data import load_rows
from .host import Host, Text, WIDTH, make_slots, tensor_hash
from .locks import MODEL, ROOT, REVISION, REAL, digest
from .resolution import PLANS, ResolutionHost, packed_positions, pool_groups, window_order

WARM = "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632"


class CpuHost:
    """Real text and placement path with fake embeddings and fake features. No model weights."""
    def __init__(self, proc, cfg, side):
        self.device = torch.device("cpu")
        self.side, self.n, self.taps = side, (side//28)**2, (16,)
        self.proc, self.config, self.model = proc, cfg, self
        self.text = Text(proc, self, side)

    get_rope_index = Qwen2_5_VLForConditionalGeneration.get_rope_index
    pack = Host.pack

    def get_input_embeddings(self):
        return lambda ids: torch.zeros(len(ids), WIDTH, dtype=torch.bfloat16)

    def visual(self, rgb):
        assert rgb.size == (self.side,)*2
        grid = self.side//28
        gen = torch.Generator().manual_seed(int(sha256(rgb.tobytes()).hexdigest()[:8], 16))
        return dict(hw=(grid, grid), z=torch.randn(self.n, WIDTH, generator=gen).bfloat16(),
                    h16=torch.randn(self.n, 4, 16, generator=gen).bfloat16())


def inspect_window(cfg, side):
    v = cfg.vision_config
    stub = SimpleNamespace(patch_size=v.patch_size, window_size=v.window_size,
                           spatial_merge_size=v.spatial_merge_size, spatial_merge_unit=v.spatial_merge_size**2)
    grid = torch.tensor([[1, side//14, side//14]])
    seq, cu = Qwen2_5_VisionTransformerPretrainedModel.get_window_index(stub, grid)
    assert seq.tolist() == window_order(side)
    raster = torch.arange((side//28)**2)
    assert torch.equal(raster[seq][seq.argsort()], raster)
    cu = torch.unique_consecutive(torch.tensor(cu))
    assert (cu[1:] - cu[:-1]).tolist() == [64] * (len(seq)//16)
    return dict(grid=grid.tolist(), cells=len(seq), windows=len(cu)-1, order_sha256=tensor_hash(seq))


def check_row(host, row, question):
    rgbs = host.rgb_pair(row)
    side = host.side
    geometry = [host.reference, host.query]
    for rgb, uri, spec in zip(rgbs, (row["supports"][0], row["image"]), geometry, strict=True):
        low = Host.rgb(SimpleNamespace(side=spec.chain[0]), uri)
        same = low if not spec.via else low.resize((side, side), PIL.Image.Resampling.BICUBIC)
        assert rgb.tobytes() == same.tobytes()
    ids, pos, spans, opts, raw = host.text.encode(question["prompt"], tuple(question["letters"]), 1)
    bare = host.proc.tokenizer.encode(raw, add_special_tokens=False)
    batch = host.proc(text=[raw], images=rgbs, return_tensors="pt")
    assert batch.image_grid_thw.tolist() == [list(s.grid_thw) for s in geometry]
    assert tuple(batch.pixel_values.shape) == (8*host.n, 1176)
    singles = [host.proc.image_processor(images=[im], return_tensors="pt").pixel_values for im in rgbs]
    assert torch.equal(batch.pixel_values, torch.cat(singles))
    assert torch.equal(ids, batch.input_ids[0]) and batch.attention_mask.all()
    assert [host.proc.tokenizer.decode([i]) for i in opts] == question["letters"]
    assert torch.equal(pos, packed_positions(bare, [side]*2, [range(host.n)]*2))
    assert len(ids) == len(bare) - 2 + 2*host.n
    assert len(spans) == 3
    routes = host.images(row)
    checks = {}
    for name in ("wide", "global", "pool", "full"):
        slots = make_slots(routes, name, 64, [16])
        assert slots[0]["sources"] == pool_groups(side, 16)
        if name == "pool":
            assert slots[1]["sources"] == pool_groups(side, 64)
        x, p, _, vis = host.pack(slots, question)
        idx = [s["idx"].tolist() for s in slots]
        assert torch.equal(p, packed_positions(bare, [side]*2, idx))
        count = host.n if name == "full" else 64
        assert len(x) == len(bare) - 2 + 16 + count
        assert [hi-lo for lo, hi in vis] == [16, count]
        for (lo, hi), s in zip(vis, slots, strict=True):
            assert torch.equal(x[lo:hi], s["z"])
        checks[name] = dict(query=count, reference=16, packed=len(x), positions=tensor_hash(p))
    return dict(**host.trace(row), field=question["question_id"], native_length=len(ids),
                native_positions=tensor_hash(pos), mock_checks=checks,
                rgb=[sha256(im.tobytes()).hexdigest() for im in rgbs],
                pixels=[tensor_hash(x) for x in singles])


def main():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only, assertions required")
    warm = ROOT / "manifests/warm.jsonl"
    assert digest(warm) == WARM
    rows = load_rows(warm)[:4]
    assert all(r["role"] == r["support_role"] == "train" for r in rows)
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    cfg = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    source = [Path(__file__).with_name(f + ".py") for f in
              ("resolution", "resolution_check", "data", "host", "routes", "routes_map", "locks")]
    source += [Path(inspect.getfile(cls)) for cls in
               (type(proc), type(proc.image_processor), Qwen2_5_VLForConditionalGeneration)]
    source += [MODEL / f for f in ("config.json", "preprocessor_config.json", "tokenizer.json")]
    hosts = {side: CpuHost(proc, cfg, side) for side in (448, 672)}
    results = []
    for i, r in enumerate(rows):
        field = ("vis", "type", "loc", "binding")[i]
        cases = {name: check_row(ResolutionHost(hosts[q.side], name), r, r["questions"][field])
                 for name, (q, _) in PLANS.items()}
        for key in ("pixels", "rgb"):
            for j, (low, high) in enumerate((("HL", "LH"), ("LH", "HL"))):
                assert cases["LL"][key][j] == cases[low][key][j]
                assert cases["HH"][key][j] == cases[high][key][j]
                assert cases["LL"][key][j] != cases["HH"][key][j]
        assert len({v["native_positions"] for k, v in cases.items() if k != "base"}) == 1
        assert len({v["mock_checks"]["pool"]["positions"] for k, v in cases.items() if k != "base"}) == 1
        assert len({v["mock_checks"]["wide"]["packed"] for v in cases.values()}) == 1
        results.append(dict(field=field, cases=cases))
    print(json.dumps(dict(python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
                          pillow=PIL.__version__, model=REVISION, dataset=REAL, warm=WARM,
                          source={str(p): digest(p) for p in source},
                          windows={s: inspect_window(cfg, s) for s in hosts}, results=results),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
