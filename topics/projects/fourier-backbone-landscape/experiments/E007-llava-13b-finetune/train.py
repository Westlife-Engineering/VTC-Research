"""Apply the fixed-budget Fourier operator, then enter the upstream trainer."""
import os
import time

import torch
from transformers import TrainerCallback, set_seed
from transformers.trainer import DEFAULT_CALLBACKS

from fourier_compressor.integrations.llava import apply_to_llava
from llava.train.train import train
from llava_compat import patch_llava_local_vision_tower


class SmokeMeasurements(TrainerCallback):
    """Observe real optimizer steps, including gradient accumulation."""

    def on_train_begin(self, args, state, control, model, **kwargs):
        budget = int(os.environ["BUDGET"])

        def check_tokens(projector, inputs):
            features, = inputs
            if features.shape[-2:] != (budget, 1024) or features.dtype != torch.bfloat16:
                raise RuntimeError(f"Unexpected projector input: {features.shape}, {features.dtype}")
            print(f"rank={args.process_index} projector_input={features.shape} {features.dtype}", flush=True)
            handle.remove()

        handle = model.get_model().mm_projector.register_forward_pre_hook(check_tokens)

        torch.cuda.synchronize()
        self.last_update = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        finished = time.monotonic()
        elapsed = finished - self.last_update
        self.last_update = finished
        print(f"rank={args.process_index} step={state.global_step} "
              f"seconds={elapsed:.3f} "
              f"peak_allocated={torch.cuda.max_memory_allocated()} "
              f"peak_reserved={torch.cuda.max_memory_reserved()}", flush=True)
        if state.global_step == int(os.environ.get("STOP_AFTER", "0")):
            control.should_save = True
            control.should_training_stop = True


if __name__ == "__main__":
    set_seed(42)  # Seed the projector and LoRA before Trainer constructs its sampler.
    patch_llava_local_vision_tower(os.environ["CLIP_DIR"])
    apply_to_llava(reserve={256: 16, 64: 8}[int(os.environ["BUDGET"])], norm="ortho")
    if os.environ.get("SMOKE_STEPS"):
        DEFAULT_CALLBACKS.append(SmokeMeasurements)
    train(attn_implementation="sdpa")
