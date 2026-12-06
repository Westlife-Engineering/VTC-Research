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
from offline_tasks import native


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
    index = [str(v) for v in ds["questionId"]].index("56438")
    doc = ds[index]
    (image,) = t.doc_to_visual(doc)
    assert image.width != image.height
    return image, t.doc_to_text(doc)


def cache_bytes(cache):
    pairs = list(cache)
    assert pairs and all(len(p) == 2 for p in pairs)
    return sum(x.numel() * x.element_size() for pair in pairs for x in pair)


def prepare(arm, mode, length):
    image, text = page()
    obj = FiveArmLlava(
        arm=arm, attn_implementation="eager" if mode == "counts" else "sdpa"
    )
    ids, kw = inputs(obj, image, text)
    info = dict(
        arm=arm,
        mode=mode,
        length=length,
        question_id=56438,
        pixels=digest(kw["images"]),
        prompt=digest(ids),
        mask=digest(kw["attention_mask"]),
        size=image.size,
        compat=obj.compat,
        nonvisual=int(ids.numel() - 1),
        device=torch.cuda.get_device_name(),
        placement=obj.placement,
        dtype=str(obj.model.dtype),
        backend=obj.config._attn_implementation,
    )
    assert obj.model.dtype == torch.float16 and info["backend"] == (
        "eager" if mode == "counts" else "sdpa"
    )
    if obj.placement == "turing-pair":
        info.update(peer_access_0_to_1=torch.cuda.can_device_access_peer(0, 1),
                    peer_access_1_to_0=torch.cuda.can_device_access_peer(1, 0),
                    visible_uuids=obj.visible_uuids, load_memory=obj.loaded_memory,
                    free_before_load_bytes=obj.free_before_load,
                    load_peak_allocated_bytes=obj.load_peak_allocated)
    return image, text, obj, ids, kw, info


def observe(arm, obj, ids, kw, info):
    model = obj.model

    def save_length(key):
        def observe(module, args, output):
            info[key] = int(output.shape[-2])

        return observe

    with ExitStack() as hooks:
        hooks.callback(
            model.get_vision_tower().register_forward_hook(save_length("vit")).remove
        )
        hooks.callback(
            model.get_model()
            .mm_projector.register_forward_hook(save_length("projected"))
            .remove
        )
        if obj.placement == "turing-pair":
            from placement import phase
            phase("vision", arm=arm)
            hooks.callback(model.get_model().register_forward_pre_hook(
                lambda *_: phase("prefill", arm=arm)).remove)
        result = model(input_ids=ids, **kw, use_cache=True, return_dict=True)
    if (info["vit"], info["projected"]) != (576, ARMS[arm]):
        raise ValueError(f"{arm}: ViT={info['vit']}, projected={info['projected']}, expected 576/{ARMS[arm]}")
    cache = result.past_key_values
    expected = ids.numel() - 1 + ARMS[arm]
    if obj.placement == "turing-pair":
        from placement import verify_kv, phase
        verify_kv(cache, expected, "prefill")
        phase("cached_decode", arm=arm)
    assert cache[0][0].shape[-2] == expected, (arm, expected, cache[0][0].shape)
    prefill_bytes = cache_bytes(cache)
    if not torch.isfinite(result.logits[:, -1]).all():
        raise ValueError("Non-finite prefill logits")
    next_id = result.logits[:, -1].argmax(-1)[:, None]
    decoded = model(
        input_ids=next_id,
        past_key_values=cache,
        use_cache=True,
        attention_mask=ids.new_ones(1, expected + 1),
        return_dict=True,
    )
    if not torch.isfinite(decoded.logits[:, -1]).all():
        raise ValueError("Non-finite cached decode logits")
    after = decoded.past_key_values
    if obj.placement == "turing-pair":
        verify_kv(after, expected + 1, "cached_decode")
    assert after[0][0].shape[-2] == expected + 1, (arm, expected, after[0][0].shape)
    info.update(
        visual=ARMS[arm],
        cache_bytes=prefill_bytes,
        decode_cache_bytes=cache_bytes(after),
        layers=len(cache),
        cache_length=expected,
        cache_dtype=str(cache[0][0].dtype),
    )


@torch.inference_mode()
def main():
    arm, mode, length, path = sys.argv[1:]
    if mode != "probe" or length != "1":
        raise ValueError("Expected single-page probe")
    _, _, obj, ids, kw, info = prepare(arm, mode, 1)
    if obj.placement == "turing-pair":
        # Capture ATen dispatch for this input in the untimed probe only.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as prof:
            observe(arm, obj, ids, kw, info)
        info["sdpa_operators"] = sorted(
            e.key for e in prof.key_averages() if "scaled_dot_product" in e.key
        )
        info["sdpa_shapes"] = [dict(op=e.key, inputs=e.input_shapes) for e in
                               prof.key_averages(group_by_input_shape=True) if "scaled_dot_product" in e.key]
        if not info["sdpa_operators"]:
            raise RuntimeError("Probe did not observe an SDPA operation")
    else:
        observe(arm, obj, ids, kw, info)
    Path(path).write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
