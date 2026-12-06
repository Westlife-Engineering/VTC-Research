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
        self.placement = os.environ.get("FOURIER_PLACEMENT", "single")
        if self.placement == "turing-pair":
            from placement import paired_loader, verify_placement, phase, snapshot, visible_uuids

            kwargs.update(device="cuda:0", device_map="auto")
            with paired_loader():
                self.free_before_load = [torch.cuda.mem_get_info(i)[0] for i in (0, 1)]
                floor = int(os.environ.get("FOURIER_MIN_FREE_MIB", "9000")) << 20
                self.visible_uuids = visible_uuids()
                requested = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                if requested[0].startswith("GPU-") and self.visible_uuids != requested:
                    raise RuntimeError(f"CUDA UUID order {self.visible_uuids} differs from {requested}")
                phase("load", arm=arm, free=self.free_before_load, devices=self.visible_uuids)
                if min(self.free_before_load) < floor:
                    raise RuntimeError(f"Need {floor} free bytes per card, got {self.free_before_load}")
                for i in (0, 1):
                    torch.cuda.reset_peak_memory_stats(i)
                try:
                    super().__init__(pretrained=str(checkpoint(arm)), **kwargs)
                except Exception:
                    phase("load-failed", arm=arm, memory=snapshot())
                    raise
            if self.accelerator.num_processes != 1:
                raise RuntimeError("Unexpected multiprocess accelerator")
            verify_placement(self.model)
            self.loaded_memory = snapshot()
            phase("loaded", arm=arm, memory=self.loaded_memory)
            self.load_peak_allocated = [torch.cuda.max_memory_allocated(i) for i in (0, 1)]
        elif self.placement == "single":
            super().__init__(pretrained=str(checkpoint(arm)), **kwargs)
        else:
            raise ValueError(f"Unknown FOURIER_PLACEMENT: {self.placement}")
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
            try:
                output = generate(ids, **kw)
            except Exception:
                if self.placement == "turing-pair":
                    from placement import phase, snapshot
                    phase("generate-failed", arm=self.arm, doc_id=current.get("doc_id"), memory=snapshot())
                raise
            for key, expected in (("vit", 576), ("projected", ARMS[self.arm]),
                                  ("prefill", ids.shape[-1] - 1 + ARMS[self.arm])):
                if current.get(key) != expected:
                    raise ValueError(f"{self.arm} doc_id={current['doc_id']} {key}={current.get(key)}, expected {expected}")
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
            if self.placement == "turing-pair" and os.environ.get("FOURIER_NATIVE_SMOKE") == "1":
                from placement import verify_kv
                def native_step(module, args, out):
                    step = current.get("verified_steps", 0)
                    if step < 2:
                        verify_kv(out.past_key_values, current["prefill"] + step, f"native step {step}")
                        if not torch.isfinite(out.logits[:, -1]).all():
                            raise ValueError(f"Nonfinite logits for doc {current.get('doc_id')}")
                        current["verified_steps"] = step + 1
                hooks.append(model.register_forward_hook(native_step))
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
