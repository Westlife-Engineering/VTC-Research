"""Shared vanilla tokenizer/image processor and explicit per-arm compression."""
from fractions import Fraction
import os

from fourier_compressor.integrations.qwen_vl.qwen2_5 import apply_to_qwen2_5_vl
from lmms_eval.models.chat.qwen2_5_vl import Qwen2_5_VL
from transformers import AutoProcessor, AutoTokenizer
from v2plugin.models.observe import observe


class CalibrationChat(Qwen2_5_VL):
    def __init__(self, dtype, **kwargs):
        super().__init__(**kwargs)
        if dtype != "bfloat16" or str(self.model.dtype) != "torch.bfloat16":
            raise ValueError("Calibration requires BF16")
        if self.model.config._attn_implementation != "sdpa":
            raise ValueError("Calibration requires SDPA")
        base = os.environ["MODEL_DIR"]
        self.processor = AutoProcessor.from_pretrained(base, min_pixels=self.min_pixels,
                                                      max_pixels=self.max_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(base)
        ratio = Fraction(os.environ["E008_EVAL_RATIO"])
        if ratio != 1:
            apply_to_qwen2_5_vl(self._model, self.processor, ratio=float(ratio))
        observe(self)
