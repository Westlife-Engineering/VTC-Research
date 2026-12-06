"""Exercise the four operator paths without initializing CUDA."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel

from assets import REFCOCO, ready
from operators import dpp_indices, install_visionzip, source_module

ARMS = ("mqt", "tokenpacker", "visionzip", "cdpruner")


class TestTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = CLIPVisionModel(CLIPVisionConfig(
            hidden_size=32, intermediate_size=64, num_attention_heads=4,
            num_hidden_layers=24, image_size=336, patch_size=14,
        )).eval()
        self.device = torch.device("cpu")
        self.dtype = torch.float32


class TestLlava(nn.Module):
    def __init__(self):
        super().__init__()
        self.tower = TestTower()
        self.mm_projector = nn.Identity()

    def get_vision_tower(self):
        return self.tower

    def get_model(self):
        return self


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    opts = parser.parse_args()
    if not (REFCOCO / "inputs/000/task.yaml").is_file():
        raise FileNotFoundError("RefCOCO cached first shard is unavailable")
    torch.manual_seed(7)
    for arm in opts.arms:
        ready(arm)
        if arm == "mqt":
            cfg = SimpleNamespace(query_abstractor_type="matry_query", mm_hidden_size=1024, hidden_size=4096)
            projector = source_module(arm, "projector").build_matryoshka_query_transformer(cfg).float().eval()
            result = projector(torch.randn(1, 576, 1024), num_visual_tokens=144)
        elif arm == "tokenpacker":
            cfg = SimpleNamespace(mm_projector_type="tokenpacker", hidden_size=4096, scale_factor=2)
            projector = source_module(arm, "projector").build_vision_projector(cfg).eval()
            result = projector((torch.randn(1, 576, 1024), torch.randn(1, 576, 4096)))
        elif arm == "visionzip":
            fake = TestLlava()
            install_visionzip(fake, 120, 24)
            result = fake.encode_images(torch.randn(1, 3, 336, 336))
            assert fake.vtc_selected.shape == (1, 120)
        else:
            projected = torch.randn(1, 576, 512)
            indices, kernel, coefficients = dpp_indices(projected, torch.randn(1, 576, 32), torch.randn(1, 32), 144)
            assert indices.unique().numel() == 144
            assert torch.all(indices[:, 1:] > indices[:, :-1])
            assert torch.isfinite(kernel).all() and torch.isfinite(coefficients).all()
            result = projected[:, indices[0], :]
        assert result.shape[:2] == (1, 144) and torch.isfinite(result).all()
        print(f"CPU operator passed: {arm} {tuple(result.shape)}", flush=True)


if __name__ == "__main__":
    main()
