"""Shared single-page input and cached-generation probe."""

import sys, json
from contextlib import ExitStack
from pathlib import Path
from protocol import ARMS, offline

offline()
import torch
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava_entry import FiveArmLlava, digest
from offline_tasks import LOCK, check_revision, native
from placement import phase, verify_kv, verify_placement


def inputs(adapter, image, text):
    conv = conv_templates["vicuna_v1"].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + text)
    conv.append_message(conv.roles[1], None)
    ids = tokenizer_image_token(
        conv.get_prompt(), adapter.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    )[None].to(adapter.device)
    pixels = process_images([image], adapter._image_processor, adapter.config).to(
        adapter.device, torch.float16
    )
    return ids, dict(
        images=pixels,
        image_sizes=[image.size],
        attention_mask=ids.ne(
            adapter.tokenizer.pad_token_id
            if adapter.tokenizer.pad_token_id is not None
            else adapter.tokenizer.eos_token_id
        ),
    )


def page():
    t = native("docvqa_val")
    ds = t.test_docs()
    lock = next(row for row in LOCK if row["repo"] == "lmms-lab/DocVQA")
    check_revision(ds, lock)
    indices = [i for i, value in enumerate(ds["questionId"]) if str(value) == "56438"]
    if len(indices) != 1:
        raise ValueError(f"Expected a unique DocVQA question 56438, found {indices}")
    (image,) = t.doc_to_visual(ds[indices[0]])
    if image.size != (1531, 1468):
        raise ValueError(f"Unexpected DocVQA 56438 image size: {image.size}")
    return image.convert("RGB"), t.doc_to_text(ds[indices[0]])


def prepare(arm, mode, length):
    image, text = page()
    obj = FiveArmLlava(
        arm=arm, attn_implementation="eager" if mode == "counts" else "sdpa"
    )
    ids, kw = inputs(obj, image, text)
    return image, text, obj, ids, kw, profile_info(arm, mode, length, image, text, obj, ids, kw)


def profile_info(arm, mode, length, image, text, obj, ids, kw):
    import hashlib

    if tuple(kw["images"].shape) != (1, 3, 336, 336) or int(ids.eq(IMAGE_TOKEN_INDEX).sum()) != 1:
        raise ValueError("Expected one image placeholder and 336x336 pixels")
    info = dict(
        arm=arm,
        mode=mode,
        length=length,
        question_id=56438,
        pixels=digest(kw["images"]),
        prompt=digest(ids),
        mask=digest(kw["attention_mask"]),
        size=image.size,
        source_rgb=hashlib.sha256(image.tobytes()).hexdigest(),
        question_text=hashlib.sha256(text.encode()).hexdigest(),
        compat=getattr(obj, "compat", None),
        nonvisual=int(ids.numel() - 1),
        device=torch.cuda.get_device_name(),
        placement=obj.placement,
        dtype=str(obj.model.dtype),
        backend=obj.config._attn_implementation,
    )
    assert obj.model.dtype == torch.float16 and info["backend"] == (
        "eager" if mode == "counts" else "sdpa"
    )
    if hasattr(obj, "visible_uuids"):
        info.update(visible_uuids=obj.visible_uuids, load_memory=obj.loaded_memory,
                    free_before_load_bytes=obj.free_before_load,
                    load_peak_allocated_bytes=obj.load_peak_allocated)
    if obj.placement == "turing-pair":
        info.update(peer_access_0_to_1=torch.cuda.can_device_access_peer(0, 1),
                    peer_access_1_to_0=torch.cuda.can_device_access_peer(1, 0))
    return info


def component_shapes(adapter):
    arm = adapter.arm
    tower = adapter.model.get_vision_tower()
    core = adapter.model.get_model()
    budget = adapter.budget if hasattr(adapter, "budget") else ARMS[arm]
    projector = core.query_abstractor if arm == "mqt" else core.mm_projector
    return tower, core, projector, budget


def observe(arm, obj, ids, kw, info):
    model = obj.model
    tower, core, projector, budget = component_shapes(obj)
    verify_placement(model, obj.placement, "query_abstractor" if arm == "mqt" else "mm_projector")
    if arm == "cdpruner":
        projection = model.vtc_clip_text.vtc_visual_projection
        if projection.device != ids.device or any(
            tensor.device != ids.device
            for tensor in (*model.vtc_clip_text.parameters(), *model.vtc_clip_text.buffers())
        ):
            raise ValueError("CDPruner text tower and visual projection must be on the input GPU")
        info["cdpruner_precision"] = {
            "clip_text": str(model.vtc_clip_text.dtype), "visual_projection": str(projection.dtype),
        }

    def save_length(key):
        def capture(module, args, output):
            output = output[0] if isinstance(output, tuple) else output
            output = getattr(output, "last_hidden_state", output)
            info[key] = int(output.shape[-2])

        return capture

    def save_prefill(module, args, kwargs):
        embeds = kwargs.get("inputs_embeds")
        if embeds is not None:
            info["prefill_length"] = embeds.shape[-2]

    expected = ids.numel() - 1 + budget
    with ExitStack() as hooks:
        hooks.callback(tower.vision_tower.register_forward_hook(save_length("clip_sequence")).remove)
        hooks.callback(tower.register_forward_hook(save_length("vit")).remove)
        hooks.callback(projector.register_forward_hook(save_length("projected")).remove)
        hooks.callback(core.register_forward_pre_hook(save_prefill, with_kwargs=True).remove)
        phase("vision", arm=arm)
        result = model(input_ids=ids, **kw, use_cache=True, return_dict=True)
    shapes = {"clip_sequence": 577, "vit": budget if arm == "visionzip" else 576,
              "projected": 576 if arm == "cdpruner" else budget, "prefill_length": expected}
    for name, length in shapes.items():
        if info.get(name) != length:
            raise ValueError(f"{arm}: {name}={info.get(name)}, expected {length}")

    cache = result.past_key_values
    prefill_bytes = verify_kv(cache, expected, "prefill", obj.placement)
    if not torch.isfinite(result.logits).all():
        raise ValueError("Non-finite prefill logits")
    next_id = result.logits[:, -1].argmax(-1)[:, None]
    phase("cached_decode", arm=arm)
    decoded = model(
        input_ids=next_id, past_key_values=cache, use_cache=True,
        attention_mask=ids.new_ones(1, expected + 1), return_dict=True,
    )
    if not torch.isfinite(decoded.logits).all():
        raise ValueError("Non-finite cached decode logits")
    decode_bytes = verify_kv(decoded.past_key_values, expected + 1, "decode", obj.placement)
    info.update(
        visual=budget, cache_bytes=prefill_bytes, decode_cache_bytes=decode_bytes, layers=32,
        cache_length=expected, cache_dtype="torch.float16", verified_kv=True,
        first_token=int(next_id.item()),
    )


def profile_probe(arm, obj, ids, kw, info):
    cpu = torch.profiler.ProfilerActivity.CPU
    activities = [cpu]
    if obj.placement == "single-3090":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        observe(arm, obj, ids, kw, info)
    sdpa = [event for event in prof.events() if "scaled_dot_product" in event.name]
    info["sdpa_operators"] = sorted({event.name for event in sdpa})
    dispatches = [event for event in sdpa if event.name.startswith("aten::_scaled_dot_product")]
    details = {}
    for event in dispatches:
        shapes = event.input_shapes
        if not shapes or len(shapes[0]) != 4 or shapes[0][1] != 32:
            continue
        key = (event.name, tuple(shapes[0]), tuple(shapes[1]))
        row = details.setdefault(key, dict(op=event.name, query=shapes[0], key=shapes[1],
                                           calls=0, kernels=set()))
        row["calls"] += 1
        row["kernels"].update(kernel.name for kernel in event.kernels)
    info["sdpa_shapes"] = [dict(op=e.key, inputs=e.input_shapes) for e in
                           prof.key_averages(group_by_input_shape=True) if "scaled_dot_product" in e.key]
    info["llm_sdpa_dispatch"] = [dict(row, kernels=sorted(row["kernels"])) for row in details.values()]
    for query_length, key_length in ((info["cache_length"], info["cache_length"]),
                                     (1, info["cache_length"] + 1)):
        matching = [row for row in details.values() if row["query"][-2] == query_length
                    and row["key"][-2] == key_length]
        if not matching or sum(row["calls"] for row in matching) != 32:
            raise RuntimeError(f"Probe could not verify 32 SDPA dispatches at {query_length}/{key_length}")
    # Some dispatch op wrappers have CUDA kernels attached to child events.
    if obj.placement == "single-3090":
        gpu_names = sorted({event.name for event in prof.events()
                            if event.device_type == torch.autograd.DeviceType.CUDA
                            and any(label in event.name.lower() for label in ("flash", "fmha", "attention", "sdp"))})
        info["attention_cuda_kernels"] = gpu_names
        if not gpu_names:
            raise RuntimeError("Profiler did not capture an attention CUDA kernel")


@torch.inference_mode()
def main():
    arm, mode, length, path = sys.argv[1:]
    if mode != "probe" or length != "1":
        raise ValueError("Expected single-page probe")
    _, _, obj, ids, kw, info = prepare(arm, mode, 1)
    profile_probe(arm, obj, ids, kw, info)
    Path(path).write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
