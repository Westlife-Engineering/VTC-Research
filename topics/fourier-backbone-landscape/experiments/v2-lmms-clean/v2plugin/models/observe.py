import atexit
import hashlib
import json
import os
import time
from pathlib import Path
import torch


def observe(adapter):
    path = Path(os.environ["V2_TRACE"])
    stream = path.open("x", buffering=1)
    def record(**values):
        stream.write(json.dumps(values) + "\n")
    record(model=adapter.model.config._name_or_path, adapter=type(adapter).__name__,
           generate_until=adapter.generate_until.__qualname__, generate_module=adapter.generate_until.__module__,
           dtype=str(adapter.model.dtype), attention=adapter.model.config._attn_implementation,
           processor=type(adapter.processor.image_processor).__name__, pixels=[adapter.min_pixels,adapter.max_pixels],
           generation_config=adapter.model.generation_config.to_dict())
    original = adapter.model.generate
    first = True
    def generate(*args, **kwargs):
        nonlocal first
        if first:
            record(generate_args={k:v for k,v in kwargs.items() if not isinstance(v,torch.Tensor)})
            first = False
        return original(*args, **kwargs)
    adapter.model.generate = generate
    state = {}
    def before(module,args,kwargs):
        grid = kwargs["grid_thw"].tolist()
        assert len(grid)==1
        pixels = args[0] if args else kwargs["pixel_values"]
        state["image"] = hashlib.sha256(pixels.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
        state["grid"] = grid[0]
    def after(module,args,kwargs,output):
        t,h,w = state["grid"]
        record(**state,original=t*h*w//4,actual=output.shape[0])
    visual=adapter.model.visual
    visual.register_forward_pre_hook(before,with_kwargs=True)
    visual.register_forward_hook(after,with_kwargs=True)
    atexit.register(lambda: record(peak_bytes=torch.cuda.max_memory_allocated(),ended=time.time()))
