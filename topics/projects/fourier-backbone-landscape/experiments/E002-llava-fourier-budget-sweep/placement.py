"""Fixed FP16 placement for a pair of 11 GiB Turing GPUs."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import json
import os
from pathlib import Path


def visible_uuids():
    # CUDA driver ordinals use the same visible ordering as the runtime.
    import ctypes
    import uuid
    lib = ctypes.CDLL("libcuda.so.1")
    result = []
    for ordinal in (0, 1):
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte * 16)()
        if lib.cuDeviceGet(ctypes.byref(device), ordinal) or lib.cuDeviceGetUuid(ctypes.byref(raw), device):
            raise RuntimeError(f"Cannot resolve CUDA UUID for device {ordinal}")
        result.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return result


def snapshot():
    import torch
    return [dict(free=torch.cuda.mem_get_info(i)[0], allocated=torch.cuda.memory_allocated(i),
                 reserved=torch.cuda.memory_reserved(i), peak_allocated=torch.cuda.max_memory_allocated(i),
                 peak_reserved=torch.cuda.max_memory_reserved(i)) for i in (0, 1)]


def phase(name, **fields):
    rec = dict(stage=name, **fields)
    print(json.dumps(rec), flush=True)
    if os.environ.get("VTC_ATTEMPT"):
        path = Path(os.environ["VTC_ATTEMPT"]) / "phase.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(path)


def verify_kv(cache, length, stage):
    import torch
    if len(cache) != 32:
        raise ValueError(f"{stage}: expected 32 KV layers, got {len(cache)}")
    for i, pair in enumerate(cache):
        expected = torch.device("cuda", int(i >= 16))
        if len(pair) != 2 or any(x.device != expected or x.dtype != torch.float16
                                 or x.shape[-2] != length for x in pair):
            raise ValueError(f"{stage}: layer {i} expected FP16 KV on {expected}, length {length}; "
                             f"got {[(str(x.device), str(x.dtype), tuple(x.shape)) for x in pair]}")


def layer_map():
    # Input, multimodal splice and final logits all live on the input device.
    return {
        "model.embed_tokens": 0,
        "model.vision_tower": 0,
        "model.mm_projector": 0,
        **{f"model.layers.{i}": int(i >= 16) for i in range(32)},
        "model.norm": 0,
        "lm_head": 0,
    }


@contextmanager
def paired_loader():
    import torch
    from transformers import CLIPVisionModel
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM

    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or int(os.environ.get("LOCAL_RANK", "-1")) > 0:
        raise RuntimeError("turing-pair requires a single process; clear distributed launch settings")
    if torch.cuda.device_count() != 2 or any(
        torch.cuda.get_device_capability(i) != (7, 5) for i in (0, 1)
    ):
        raise RuntimeError("turing-pair requires two visible sm_75 devices")
    # The pinned builder reuses its outer device_map for a separate CLIP load.
    # Keep the native adapter's single-process 'auto' branch, then give each
    # from_pretrained call its own explicit map before any weights are loaded.
    llm = LlavaLlamaForCausalLM.from_pretrained
    clip = CLIPVisionModel.from_pretrained

    def load_llm(*args, **kwargs):
        kwargs.update(device_map=layer_map(), torch_dtype=torch.float16)
        return llm(*args, **kwargs)

    def load_clip(*args, **kwargs):
        kwargs.update(device_map={"": 0}, torch_dtype=torch.float16)
        return clip(*args, **kwargs)

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(LlavaLlamaForCausalLM, "from_pretrained", load_llm))
        hooks.enter_context(patch.object(CLIPVisionModel, "from_pretrained", load_clip))
        yield


def verify_placement(model):
    import torch

    modules = dict(model.named_modules())
    if len(model.get_model().layers) != 32:
        raise RuntimeError("Unexpected number of decoder layers")
    for name, device in layer_map().items():
        params = list(modules[name].parameters())
        if not params or any(
            p.device != torch.device("cuda", device) or p.dtype != torch.float16
            for p in params
        ):
            details = {(str(p.device), str(p.dtype)) for p in params}
            raise RuntimeError(f"Expected FP16 on cuda:{device} for {name}; got {details}")
        for key, buf in modules[name].named_buffers():
            if buf.device != torch.device("cuda", device):
                raise RuntimeError(f"{name}.{key} on {buf.device}, expected cuda:{device}")
