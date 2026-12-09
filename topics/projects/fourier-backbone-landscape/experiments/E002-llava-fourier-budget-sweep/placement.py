"""Fixed LLaVA placement for latency and paired quality runs."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import json
import os
from pathlib import Path


def ordinals(layout):
    if layout in ("turing-pair", "ampere-pair"):
        return (0, 1)
    if layout in ("single", "single-3090"):
        return (0,)
    raise ValueError(f"Unknown GPU placement: {layout}")


def visible_uuids(layout="turing-pair"):
    # CUDA driver ordinals use the same visible ordering as the runtime.
    import ctypes
    import uuid
    lib = ctypes.CDLL("libcuda.so.1")
    result = []
    for ordinal in ordinals(layout):
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte * 16)()
        if lib.cuDeviceGet(ctypes.byref(device), ordinal) or lib.cuDeviceGetUuid(ctypes.byref(raw), device):
            raise RuntimeError(f"Cannot resolve CUDA UUID for device {ordinal}")
        result.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return result


def snapshot(layout="turing-pair"):
    import torch
    return [dict(free=torch.cuda.mem_get_info(i)[0], allocated=torch.cuda.memory_allocated(i),
                 reserved=torch.cuda.memory_reserved(i), peak_allocated=torch.cuda.max_memory_allocated(i),
                 peak_reserved=torch.cuda.max_memory_reserved(i)) for i in ordinals(layout)]


def phase(name, **fields):
    rec = dict(stage=name, **fields)
    print(json.dumps(rec), flush=True)
    if os.environ.get("VTC_ATTEMPT"):
        path = Path(os.environ["VTC_ATTEMPT"]) / "phase.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(path)


def verify_kv(cache, length, stage, layout="turing-pair", *, batch=1, layers=32, heads=32, head_dim=128):
    import torch

    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    if cache is None or len(cache) != layers:
        raise ValueError(f"{stage}: expected {layers} KV layers, got {0 if cache is None else len(cache)}")
    shape = (batch, heads, length, head_dim)
    total = 0
    mapping = layer_map(layout, layers=layers)
    for i, pair in enumerate(cache):
        ordinal = mapping[f"model.layers.{i}"]
        expected = torch.device("cuda", ordinals(layout)[ordinal])
        if len(pair) != 2 or any(x.device != expected or x.dtype != torch.float16
                                 or tuple(x.shape) != shape for x in pair):
            raise ValueError(f"{stage}: layer {i} expected FP16 KV on {expected}, shape {shape}; "
                             f"got {[(str(x.device), str(x.dtype), tuple(x.shape)) for x in pair]}")
        total += sum(x.numel() * x.element_size() for x in pair)
    expected_bytes = layers * 2 * batch * heads * length * head_dim * 2
    if total != expected_bytes:
        raise ValueError(f"{stage}: {total} KV bytes != {expected_bytes}")
    return total


def layer_map(layout="turing-pair", projector="mm_projector", *, layers=32):
    # Input, multimodal splice and final logits all live on the input device.
    split = layers // 2 if len(ordinals(layout)) == 2 else layers
    return {
        "model.embed_tokens": 0,
        "model.vision_tower": 0,
        f"model.{projector}": 0,
        **{f"model.layers.{i}": int(i >= split) for i in range(layers)},
        "model.norm": 0,
        "lm_head": 0,
    }


def validate_devices(layout):
    import torch

    devices = ordinals(layout)
    if (int(os.environ.get("WORLD_SIZE", "1")) != 1
            or int(os.environ.get("LOCAL_RANK", "-1")) > 0):
        raise RuntimeError(f"{layout} requires a single process")
    if torch.cuda.device_count() != len(devices):
        raise RuntimeError(f"{layout} requires {len(devices)} visible GPU(s)")
    capability = {"turing-pair": (7, 5), "single-3090": (8, 6), "ampere-pair": (8, 6)}.get(layout)
    if capability and any(torch.cuda.get_device_capability(i) != capability for i in devices):
        raise RuntimeError(f"{layout} requires capability {capability}")
    if layout in ("single-3090", "ampere-pair") and any(
        "RTX 3090" not in torch.cuda.get_device_name(i) for i in devices
    ):
        raise RuntimeError(f"{layout} requires RTX 3090 GPUs")


def paired_loader():
    return fixed_loader("turing-pair")


@contextmanager
def fixed_loader(layout, projector="mm_projector", *, layers=32, loading_info=None):
    import torch
    from transformers import CLIPVisionModel
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM

    validate_devices(layout)
    # The pinned builder reuses its outer device_map for a separate CLIP load.
    # Keep the native adapter's single-process 'auto' branch, then give each
    # from_pretrained call its own explicit map before any weights are loaded.
    llm = LlavaLlamaForCausalLM.from_pretrained
    clip = CLIPVisionModel.from_pretrained

    def load_llm(*args, **kwargs):
        kwargs.update(device_map=layer_map(layout, projector, layers=layers), torch_dtype=torch.float16)
        if loading_info is None:
            return llm(*args, **kwargs)
        model, details = llm(*args, output_loading_info=True, **kwargs)
        loading_info["llm"] = details
        return model

    def load_clip(*args, **kwargs):
        kwargs.update(device_map={"": 0}, torch_dtype=torch.float16)
        if loading_info is None:
            return clip(*args, **kwargs)
        model, details = clip(*args, output_loading_info=True, **kwargs)
        loading_info["clip"] = details
        return model

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(LlavaLlamaForCausalLM, "from_pretrained", load_llm))
        hooks.enter_context(patch.object(CLIPVisionModel, "from_pretrained", load_clip))
        yield


def verify_placement(model, layout="turing-pair", projector="mm_projector", *, layers=32):
    import torch

    modules = dict(model.named_modules())
    if len(model.get_model().layers) != layers:
        raise RuntimeError("Unexpected number of decoder layers")
    for name, device in layer_map(layout, projector, layers=layers).items():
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

    if len(ordinals(layout)) == 1:
        for name, tensor in (*model.named_parameters(), *model.named_buffers()):
            if tensor.device != torch.device("cuda:0"):
                raise RuntimeError(f"{name} on {tensor.device}, expected cuda:0")


def before_load(layout, arm):
    import torch

    visible = visible_uuids(layout)
    requested = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if requested[0].startswith("GPU-") and requested != visible:
        raise RuntimeError(f"Requested GPU UUIDs {requested}, resolved {visible}")
    devices = ordinals(layout)
    default_floor = "9000" if layout == "turing-pair" else "18000"
    floor = int(os.environ.get("FOURIER_MIN_FREE_MIB", default_floor)) << 20
    free = [torch.cuda.mem_get_info(i)[0] for i in devices]
    if min(free) < floor:
        raise RuntimeError(f"Need {floor} free bytes per GPU, got {free}")
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    phase("load", arm=arm, free=free, devices=visible)
    return visible, free
