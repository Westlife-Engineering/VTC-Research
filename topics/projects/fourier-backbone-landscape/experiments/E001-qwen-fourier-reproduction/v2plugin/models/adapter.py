import os
from transformers import AutoProcessor, AutoTokenizer
from fourier_compressor.integrations.qwen_vl.qwen2_5 import apply_to_qwen2_5_vl
from lmms_eval.models.chat.qwen2_5_vl import Qwen2_5_VL as Chat
from lmms_eval.models.simple.qwen2_5_vl import Qwen2_5_VL as Simple
from .observe import observe


class SharedInput:
    fourier = False

    def __init__(self, dtype, **kwargs):
        super().__init__(**kwargs)
        assert dtype == "bfloat16" and str(self.model.dtype) == "torch.bfloat16"
        assert self.model.config._attn_implementation == "sdpa"
        base = os.environ["V2_PROCESSOR"]
        self.processor = AutoProcessor.from_pretrained(base, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(base)
        if self.fourier:
            apply_to_qwen2_5_vl(self._model, self.processor, ratio=2/3)
        observe(self)


class ObservedChat(SharedInput, Chat):
    pass


class FourierChat(ObservedChat):
    fourier = True


class ObservedSimple(SharedInput, Simple):
    pass


class FourierSimple(ObservedSimple):
    fourier = True
