"""CPU integration fixture. Synthetic weights and answers, never benchmark results."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["FOURIER_PLACEMENT"] = "single"
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch
from protocol import ARMS, offline, checkpoint

offline()
import torch
from torch import nn
from transformers import AutoTokenizer, CLIPImageProcessor
from lmms_eval.api.model import lmms
from lmms_eval.models.simple.llava import Llava
from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
from llava_entry import install
from llava_compat import resolve_local_clip_dir
from quality import validate


def tiny(self, pretrained, **unused):
    lmms.__init__(self)
    torch.manual_seed(41)
    self._device = torch.device("cpu")
    self._rank = 0
    self._world_size = 1
    self.batch_size_per_gpu = 1
    self.use_cache = True
    self.conv_template = "vicuna_v1"
    self._max_length = 2048
    self.truncate_context = False
    self._tokenizer = AutoTokenizer.from_pretrained(
        checkpoint("vanilla"), use_fast=False
    )
    self._image_processor = CLIPImageProcessor.from_pretrained(resolve_local_clip_dir())
    self._config = LlavaConfig(
        vocab_size=len(self._tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        image_aspect_ratio="pad",
    )
    self._model = LlavaLlamaForCausalLM(self._config).eval()

    class Patches(nn.Module):
        def forward(self, x):
            return (
                nn.functional.avg_pool2d(x.float(), 14, 14)
                .flatten(2)
                .transpose(1, 2)
                .contiguous()
                .half()
            )

    self._model.model.vision_tower = Patches()
    self._model.model.mm_projector = nn.Linear(3, 16)
    self._model.half()

    # Deterministic nonempty answers for testing native log / scorer plumbing.
    def test_logits(m, args, out):
        out[..., 319] = out.max() + 1

    self._model.lm_head.register_forward_hook(test_logits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("task")
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    a.directory.mkdir(parents=True, exist_ok=False)
    os.environ["VTC_TRACE"] = str(a.directory / "trace.jsonl")
    install()
    from lmms_eval.__main__ import cli_evaluate

    sys.argv = [
        "lmms-eval",
        "--model",
        "llava",
        "--model_args",
        "arm=" + a.arm,
        "--tasks",
        a.task,
        "--limit",
        "2",
        "--batch_size",
        "1",
        "--log_samples",
        "--device",
        "cpu",
        "--gen_kwargs",
        "max_new_tokens=2",
        "--output_path",
        str(a.directory),
    ]
    with patch.object(Llava, "__init__", tiny):
        cli_evaluate()
    validate(a.directory, a.task, 2)
    print("CPU fixture passed", a.arm, a.task)


if __name__ == "__main__":
    main()
