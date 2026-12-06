"""Preserve the pinned lmms-eval LLaVA task path for all comparison arms."""

import hashlib
import json
import os
import sys
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "fourier-llava"))

from protocol import offline
offline()

import torch
from lmms_eval.models.simple.llava import Llava
from llava_compat import apply_llava_compat
import placement

from assets import checkpoint, ready
from operators import (PROMPT, condition, install_cdpruner, install_mqt,
                       install_tokenpacker, install_visionzip, source_module)

ARMS = ("mqt", "tokenpacker", "visionzip", "cdpruner")
CONTROLS = ("vanilla", "f144")


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


class BaselineLlava(Llava):
    def __init__(self, arm="vanilla", budget="144", dominant=None, contextual=None, **kwargs):
        from llava.model import llava_arch
        from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM, LlavaLlamaModel

        if arm not in ARMS + CONTROLS:
            raise ValueError(arm)
        ready(arm)
        self.arm = arm
        self.budget = 576 if arm == "vanilla" else int(budget)
        self.placement = "turing-pair"
        check_numerics = os.environ.get("BASELINE_VERIFY_KV") == "1"
        if arm in ("f144", "tokenpacker") and self.budget != 144:
            raise ValueError(f"{arm} has a fixed 144-token checkpoint")
        if arm == "mqt" and not 1 <= self.budget <= 256:
            raise ValueError("MQT budget is outside 1–256")
        if arm == "visionzip":
            if dominant is None and contextual is None:
                dominant, contextual = {144: (120, 24), 64: (54, 10), 128: (108, 20), 192: (162, 30)}[self.budget]
            dominant, contextual = int(dominant), int(contextual)
            if dominant < 2 or contextual < 1 or dominant + contextual != self.budget or self.budget > 577:
                raise ValueError("VisionZip budget and dominant/contextual split disagree")
        apply_llava_compat()

        with ExitStack() as stack:
            if arm == "mqt":
                build = source_module(arm, "projector").build_matryoshka_query_transformer
                old_init = LlavaLlamaModel.__init__

                def mqt_init(self, config):
                    old_init(self, config)
                    del self.mm_projector
                    self.query_abstractor = build(config)

                stack.enter_context(patch.object(LlavaLlamaModel, "__init__", mqt_init))
                mapping = placement.layer_map()
                mapping["model.query_abstractor"] = mapping.pop("model.mm_projector")
                stack.enter_context(patch.object(placement, "layer_map", lambda: mapping))
            elif arm == "tokenpacker":
                build = source_module(arm, "projector").build_vision_projector
                stack.enter_context(patch.object(llava_arch, "build_vision_projector", build))
            elif arm == "f144":
                from fourier_compressor.integrations.llava import apply_to_llava
                apply_to_llava(reserve=12)

            original = LlavaLlamaForCausalLM.from_pretrained

            def load(*args, **kwargs):
                model, report = original(*args, output_loading_info=True, **kwargs)
                prefixes = ("model.layers.", "model.embed_tokens.", "model.norm.", "lm_head.",
                            "model.mm_projector.", "model.query_abstractor.")
                missing = [key for key in report["missing_keys"] if key.startswith(prefixes)]
                if missing or report["mismatched_keys"] or report["error_msgs"]:
                    raise ValueError(f"Language/projector checkpoint mismatch: {missing}; {report}")
                component = "query_abstractor" if arm == "mqt" else "mm_projector"
                if any(key.startswith(f"model.{component}.") for key in report["unexpected_keys"]):
                    raise ValueError(f"Unused learned projector parameters: {report}")
                return model

            stack.enter_context(patch.object(LlavaLlamaForCausalLM, "from_pretrained", load))
            stack.enter_context(placement.paired_loader())

            self.visible_uuids = placement.visible_uuids()
            floor = int(os.environ.get("FOURIER_MIN_FREE_MIB", "9000")) * 2**20
            requested = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            if all(x.startswith("GPU-") for x in requested) and requested != self.visible_uuids:
                raise RuntimeError(f"Requested {requested}, resolved {self.visible_uuids}")
            self.free_before_load = [torch.cuda.mem_get_info(i)[0] for i in (0, 1)]
            if min(self.free_before_load) < floor:
                raise RuntimeError(f"GPU free-memory floor {floor}: {self.free_before_load}")
            for i in (0, 1):
                torch.cuda.reset_peak_memory_stats(i)
            placement.phase("load", arm=arm, devices=self.visible_uuids)
            super().__init__(pretrained=str(checkpoint(arm)), model_name="llava-v1.5-7b",
                             device="cuda:0", device_map="auto", **kwargs)
            placement.verify_placement(self.model)
        if self.accelerator.num_processes != 1 or self.batch_size != 1 or self.config.image_aspect_ratio != "pad":
            raise ValueError("Expected one process, batch size 1 and the 336 padding path")
        if self.config._attn_implementation != "sdpa":
            raise ValueError(f"Unexpected LLM attention: {self.config._attn_implementation}")
        self.model.vtc_check_numerics = check_numerics
        if arm == "mqt":
            install_mqt(self.model, self.budget)
        elif arm == "tokenpacker":
            install_tokenpacker(self.model)
        elif arm == "visionzip":
            install_visionzip(self.model, dominant, contextual)
        elif arm == "cdpruner":
            placement.phase("clip-text", devices=install_cdpruner(self.model, self.budget))
        if check_numerics and arm in ("mqt", "tokenpacker"):
            module = self.model.get_model()
            projector = module.query_abstractor if arm == "mqt" else module.mm_projector
            if not all(torch.isfinite(p).all() for p in projector.parameters()):
                raise ValueError(f"{arm} has nonfinite FP16 projector parameters")
        self.loaded_memory = placement.snapshot()
        self.load_peak_allocated = [torch.cuda.max_memory_allocated(i) for i in (0, 1)]
        placement.phase("loaded", arm=arm, budget=self.budget, memory=self.loaded_memory)

    def generate_until(self, requests):
        current = {}
        wrapped = []
        for request in requests:
            context, params, visual, idx, task, split = request.args

            def observed(doc, visual=visual, idx=idx, task=task, split=split, context=context):
                images = visual(doc)
                if len(images) != 1:
                    raise ValueError(f"{task}/{idx} requires a single image")
                current.clear()
                rgb = images[0].convert("RGB")
                current.update(task=task, split=split, doc_id=int(idx), size=rgb.size,
                               source_rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),
                               selector_text=condition(context) if self.arm == "cdpruner" else None)
                return images

            instance = copy(request)
            instance.arguments = (context, dict(params), observed, idx, task, split)
            wrapped.append(instance)

        model = self.model
        tower = model.get_vision_tower()
        generate = model.generate

        def capture_clip(module, args, out):
            current["clip_sequence"] = out.last_hidden_state.shape[1]

        def capture_tower(module, args, output):
            features = output[0] if isinstance(output, tuple) else output
            current["tower_tokens"] = features.shape[-2]

        def capture_projector(module, args, output):
            current["projected_tokens"] = output.shape[-2]

        def capture_language(module, args, kwargs):
            embeds = kwargs.get("inputs_embeds")
            if embeds is not None and embeds.shape[1] > 1:
                current["prefill"] = embeds.shape[1]

        def capture_kv(module, args, out):
            step = current.get("verified_steps", 0)
            if step < 2:
                placement.verify_kv(out.past_key_values, current["prefill"] + step, f"{self.arm} step {step}")
                if not torch.isfinite(out.logits[:, -1]).all():
                    raise ValueError(f"{self.arm} nonfinite logits: {current['task']}/{current['doc_id']}")
                current["verified_steps"] = step + 1

        def checked(ids, **kwargs):
            pixels = kwargs["images"]
            if ids.shape[0] != 1 or pixels.ndim != 4 or tuple(pixels.shape) != (1, 3, 336, 336):
                raise ValueError(f"Unexpected image/request shape {pixels.shape}/{ids.shape}")
            current.update(prompt=digest(ids), mask=digest(kwargs["attention_mask"]), pixels=digest(pixels),
                           max_new_tokens=kwargs["max_new_tokens"])
            model.vtc_selected = None
            token = PROMPT.set(current["selector_text"])
            try:
                output = generate(ids, **kwargs)
            finally:
                PROMPT.reset(token)
            projected = 576 if self.arm == "cdpruner" else self.budget
            tower_length = self.budget if self.arm == "visionzip" else 576
            for field, expected in (("clip_sequence", 577), ("tower_tokens", tower_length),
                                    ("projected_tokens", projected), ("prefill", ids.shape[1] - 1 + self.budget)):
                if current.get(field) != expected:
                    raise ValueError(f"{self.arm}/{current['task']}/{current['doc_id']} {field} "
                                     f"{current.get(field)} != {expected}")
            current["generated_tokens"] = output.shape[-1]
            if model.vtc_selected is not None and model.vtc_check_numerics:
                current["selection"] = model.vtc_selected.tolist()
            if model.vtc_check_numerics and not current.get("verified_steps"):
                raise ValueError("No KV verification on the short native run")
            trace.write(json.dumps(current, ensure_ascii=False) + "\n")
            return output

        with ExitStack() as stack:
            trace = stack.enter_context(Path(os.environ["VTC_TRACE"]).open("a", buffering=1))
            stack.callback(tower.vision_tower.register_forward_hook(capture_clip).remove)
            stack.callback(tower.register_forward_hook(capture_tower).remove)
            core = model.get_model()
            projector = core.query_abstractor if self.arm == "mqt" else core.mm_projector
            stack.callback(projector.register_forward_hook(capture_projector).remove)
            stack.callback(core.register_forward_pre_hook(capture_language, with_kwargs=True).remove)
            if model.vtc_check_numerics:
                stack.callback(model.register_forward_hook(capture_kv).remove)
            stack.enter_context(patch.object(model, "generate", checked))
            return super().generate_until(wrapped)


if __name__ == "__main__":
    from lmms_eval.models import AVAILABLE_SIMPLE_MODELS
    from lmms_eval.__main__ import cli_evaluate
    AVAILABLE_SIMPLE_MODELS["llava"] = "baseline_entry.BaselineLlava"
    cli_evaluate()
