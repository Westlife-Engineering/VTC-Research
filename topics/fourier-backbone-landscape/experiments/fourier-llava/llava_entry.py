"""Native simple CLI with a process-local implementation for the existing 'llava' name."""

import hashlib
import json
import math
import os
from copy import copy
from pathlib import Path

from protocol import ARMS, checkpoint, offline

offline()
import torch
from lmms_eval.models.simple.llava import Llava
from llava_compat import apply_llava_compat


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().contiguous().cpu().numpy().tobytes()
    ).hexdigest()


class FiveArmLlava(Llava):
    def __init__(self, arm="vanilla", **kwargs):
        from fourier_compressor.integrations.llava import apply_to_llava
        from llava.model.llava_arch import LlavaMetaForCausalLM

        if getattr(LlavaMetaForCausalLM, "_fourier_compressor_patched", False):
            raise RuntimeError("Start a fresh process for each arm")
        self.arm = arm
        self.compat = apply_llava_compat()
        if arm != "vanilla":
            apply_to_llava(reserve=math.isqrt(ARMS[arm]))
        super().__init__(pretrained=str(checkpoint(arm)), **kwargs)
        if self.config.image_aspect_ratio != "pad" or self.batch_size != 1:
            raise ValueError("Expected pad and batch size 1")

    def generate_until(self, requests):
        # Native Collator can reorder documents. Carry each ID on its visual callback.
        trace = Path(os.environ["VTC_TRACE"])
        current = {}
        wrapped = []
        for request in requests:
            context, params, visual, idx, name, split = request.args

            def observed(doc, visual=visual, idx=idx):
                images = visual(doc)
                current.clear()
                current.update(
                    doc_id=int(idx),
                    size=images[0].size,
                    source_rgb=hashlib.sha256(
                        images[0].convert("RGB").tobytes()
                    ).hexdigest(),
                )
                return images

            instance = copy(request)
            instance.arguments = (context, dict(params), observed, idx, name, split)
            wrapped.append(instance)
        model = self.model
        generate = model.generate

        def checked(ids, **kw):
            current.update(
                prompt=digest(ids),
                mask=digest(kw["attention_mask"]),
                pixels=digest(kw["images"]),
                options={
                    k: v
                    for k, v in kw.items()
                    if k not in ("images", "attention_mask", "image_sizes")
                },
            )
            output = generate(ids, **kw)
            assert current["vit"] == 576 and current["projected"] == ARMS[self.arm]
            assert current["prefill"] == ids.shape[-1] - 1 + ARMS[self.arm]
            stream.write(json.dumps(current) + "\n")
            return output

        def tower(module, args, output):
            current["vit"] = output.shape[-2]

        def projector(module, args, output):
            current["projected"] = output.shape[-2]

        def language(module, args, kw):
            embeds = kw.get("inputs_embeds")
            if embeds is not None and embeds.shape[1] > 1:
                current["prefill"] = embeds.shape[1]

        with trace.open("x", buffering=1) as stream:
            hooks = [
                model.get_vision_tower().register_forward_hook(tower),
                model.get_model().mm_projector.register_forward_hook(projector),
                model.get_model().register_forward_pre_hook(language, with_kwargs=True),
            ]
            model.generate = checked
            try:
                return super().generate_until(wrapped)
            finally:
                model.generate = generate
                for hook in hooks:
                    hook.remove()


def install():
    from lmms_eval.models import AVAILABLE_SIMPLE_MODELS

    AVAILABLE_SIMPLE_MODELS["llava"] = "llava_entry.FiveArmLlava"


if __name__ == "__main__":
    install()
    from lmms_eval.__main__ import cli_evaluate

    cli_evaluate()
