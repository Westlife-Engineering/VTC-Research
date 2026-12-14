"""R2 sensitivity. Invoke the pinned VLMEvalKit VQA text builder, locally only."""

from __future__ import annotations
from shared.engine import *
import importlib.util, transformers

KIT = R / "peer/VLMEvalKit"
KITREV = "cb1b907680808ffb3c314b8a34e0c90a7a3db1de"


def prompt_mixin():
    p = KIT / "vlmeval/vlm/qwen2_vl/prompt.py"
    assert digest(p) == "93c0ad1563291ff14c0a1e85a7cb02ce2b495b2906683b62a9ceac0924fb0df9"
    spec_ = importlib.util.spec_from_file_location("kit_prompt", p)
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    helper = module.Qwen2VLPromptMixin(use_custom_prompt=True)
    helper.dump_image = lambda line, dataset: line["image_path"]
    return helper


class PeerEngine(Engine):
    def __init__(self, scale, variant):
        assert scale == "7B"
        assert torch.__version__.split("+")[0] == "2.7.0" and transformers.__version__ == "4.51.3"
        assert variant in ("stack", "vqa", "kit")
        self.variant = variant
        self.kit = prompt_mixin()
        print("sensitivity", variant, torch.__version__, transformers.__version__, KITREV, flush=True)
        super().__init__(scale)

    def prepare(self, s, im, arm, trace=True, meter=None, store_pixels=False):
        assert arm.label in R2 and s["source"] == "OCRBench"
        actual = s.copy()
        if self.variant in ("vqa", "kit"):
            prompt = self.kit._build_vqa_prompt(s, "OCRBench")
            assert [row["type"] for row in prompt] == ["image", "text"]
            actual["prompt"] = prompt[-1]["value"]
            assert actual["prompt"].startswith(s["question"] + "\n")
        x = im
        if self.variant == "kit":
            from qwen_vl_utils import process_vision_info

            messages = [
                dict(
                    role="user",
                    content=[
                        dict(type="image", image=im, min_pixels=10 * 10 * 28 * 28),
                        dict(type="text", text=actual["prompt"]),
                    ],
                )
            ]
            images, videos = process_vision_info([messages])
            assert videos is None and len(images) == 1
            x = images[0]
        p, m, pixels0 = super().prepare(
            actual, x, arm, trace=trace, meter=meter, store_pixels=store_pixels
        )
        m.update(
            peer=self.variant,
            prompt=actual["prompt"],
            before_padding=list(x.size),
            original=list(im.size),
        )
        return p, m, pixels0
