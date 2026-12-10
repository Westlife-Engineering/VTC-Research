"""E007 single-GPU QLoRA. Run one budget and one mode per process."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from uuid import uuid4

import bitsandbytes as bnb
import numpy as np
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import BitsAndBytesConfig, LlamaTokenizer

from llava import conversation
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from llava.model.llava_arch import LlavaMetaForCausalLM
from llava.train.train import DataArguments, LazySupervisedDataset
from fourier_compressor.integrations.llava import apply_to_llava

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E002-llava-fourier-budget-sweep"))
from llava_compat import apply_llava_compat


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_files(directory, files):
    for name, spec in files.items():
        path = directory / name
        if isinstance(spec, dict):
            require(path.stat().st_size == spec["bytes"], f"Size mismatch: {path}")
            spec = spec["sha256"]
        require(digest(path) == spec, f"Hash mismatch: {path}")


def verify_snapshot(directory, asset):
    """Only cache full hashes of large, immutable blobs on this host."""
    cache = Path.home() / "vtc-runs/e007-llava-13b-finetune/verified"
    cache.mkdir(parents=True, exist_ok=True)
    receipt = cache / (asset["revision"] + ".json")
    previous = read(receipt) if receipt.is_file() else {}
    checked = {}
    for name, spec in asset["files"].items():
        path = (directory / name).resolve(strict=True)
        stat = path.stat()
        identity = [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                    stat.st_ctime_ns, spec["sha256"]]
        require(stat.st_size == spec["bytes"], f"Size mismatch: {path}")
        if stat.st_size < 1 << 28 or previous.get(name) != identity or os.getenv("E007_REHASH") == "1":
            verify_files(directory, {name: spec})
        checked[name] = identity
    if previous != checked:
        temp = cache / uuid4().hex
        temp.write_text(json.dumps(checked, indent=2) + "\n")
        temp.replace(receipt)


def parameter_digest(parameters):
    sha = hashlib.sha256()
    for name, param in parameters:
        sha.update(name.encode())
        sha.update(param.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def load_model(base, clip, tokens, recipe, bundle=None, training=False, scaled=False):
    """Return tokenizer, model, processor. Direct arms use the untouched projector."""
    base, clip = Path(base), Path(clip)
    lock = read(HERE / recipe["assets"])
    spec = recipe["model"]
    require(spec["repo"] == lock["base"]["repo"] == "liuhaotian/llava-v1.5-13b", "Wrong base")
    require(spec["revision"] == lock["base"]["revision"], "Wrong revision")
    require(not scaled or (tokens in (64, 256) and not training and bundle is None),
            "Amplitude probes are direct inference only")
    verify_snapshot(base, lock["base"])
    verify_snapshot(clip, lock["clip"])
    verify_files(HERE, lock["workspace_sha256"])
    for directory, key in ((base, "base"), (clip, "clip")):
        for pattern in ("*.safetensors", "*.safetensors.index.json", "pytorch_model*.bin",
                        "pytorch_model*.bin.index.json", "adapter_config.json", "added_tokens.json"):
            for path in directory.glob(pattern):
                require(path.name in lock[key]["files"], f"Unpinned file could override weights: {path}")
    require(not getattr(LlavaMetaForCausalLM, "_fourier_compressor_patched", False),
            "Launch each arm in a fresh process")
    apply_llava_compat(clip)
    if tokens != 576:
        reserve = recipe["vision"]["reserve_by_tokens"][str(tokens)]
        require((tokens, reserve) in ((64, 8), (256, 16)), "Wrong Fourier budget")
        apply_to_llava(reserve=reserve, norm=recipe["vision"]["norm"])
    else:
        require(not training and bundle is None, "576 is the direct reference only")

    tokenizer = LlamaTokenizer.from_pretrained(base, legacy=False, local_files_only=True)
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "right"
    require((tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id) == (0, 1, 2),
            "Unexpected tokenizer")
    quant = BitsAndBytesConfig(
        load_in_4bit=spec["load_in_4bit"], bnb_4bit_quant_type=spec["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=spec["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=list(spec["llm_int8_skip_modules"]),
    )
    model, info = LlavaLlamaForCausalLM.from_pretrained(
        str(base), local_files_only=True, use_safetensors=False, output_loading_info=True,
        torch_dtype=torch.float16, quantization_config=quant, device_map={"": 0},
        attn_implementation=spec["attn_implementation"], low_cpu_mem_usage=True,
    )
    old_buffers = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(40)}
    require(not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
            and not set(info["unexpected_keys"]) - old_buffers, f"Load mismatch: {info}")
    tower = model.get_vision_tower()
    tower.load_model()
    tower.to(device="cuda:0", dtype=torch.float16)
    model.requires_grad_(False)
    projector = model.get_model().mm_projector.float()
    if scaled:
        # Rescale reconstructed CLIP features, before either projector layer.
        projector.register_forward_pre_hook(lambda module, args: (args[0] * (reserve / 24),))
    targets = {name for name, module in model.named_modules() if isinstance(module, bnb.nn.Linear4bit)}
    expected = {f"model.layers.{i}.{block}.{proj}_proj" for i in range(40)
                for block, names in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
                for proj in names}
    require(targets == expected, f"Bad NF4 scope: {targets ^ expected}")
    for name in targets:
        weight = model.get_submodule(name).weight
        require(weight.quant_state is not None and weight.quant_state.quant_type == "nf4"
                and weight.quant_state.nested, f"Expected nested NF4: {name}")
    require(sum(p.numel() for p in projector.parameters()) == 31467520, "Wrong projector")
    model.config.use_cache = not training
    if training or bundle is not None:
        model = get_peft_model(model, LoraConfig(**recipe["lora"]))
        adapters = [p for n, p in model.named_parameters() if ".lora_" in n]
        require(len(adapters) == 560 and sum(p.numel() for p in adapters) == 31293440,
                "Wrong LoRA scope")
        for param in adapters:
            param.data = param.data.float()
        if bundle is not None:
            restore_bundle(model, Path(bundle), tokens, recipe)
    if training:
        if bundle is None:
            lora = [(n, p) for n, p in model.named_parameters() if ".lora_" in n]
            require(all(not p.detach().count_nonzero() for n, p in lora if ".lora_B." in n),
                    "Fresh LoRA must have zero initial delta")
            print(json.dumps({"initial_projector": parameter_digest(projector.named_parameters()),
                              "initial_lora": parameter_digest(lora)}), flush=True)
        model.get_base_model().gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        projector.requires_grad_(True)
        model.train()
        tower.eval()
    else:
        model.requires_grad_(False)
        model.eval()
    return tokenizer, model, tower.image_processor


def restore_bundle(model, bundle, tokens, recipe):
    manifest = read(bundle / "manifest.json")
    require(manifest["base_revision"] == recipe["model"]["revision"]
            and manifest["budget"] == tokens and manifest["recipe_sha256"] == digest(HERE / "recipe.json")
            and manifest["assets_sha256"] == digest(HERE / recipe["assets"]), "Incompatible bundle")
    files = manifest["files"]
    require(set(files) == {"adapter/adapter_config.json", "adapter/adapter_model.safetensors",
                           "projector.safetensors"}, "Incomplete bundle")
    verify_files(bundle, files)
    config = read(bundle / "adapter/adapter_config.json")
    require(all(config.get(k) == v for k, v in recipe["lora"].items()), "LoRA config mismatch")
    adapter = load_file(str(bundle / "adapter/adapter_model.safetensors"))
    weights = load_file(str(bundle / "projector.safetensors"))
    projector = model.get_base_model().get_model().mm_projector
    projector.load_state_dict(weights, strict=True)
    set_peft_model_state_dict(model, adapter)
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    for saved, current in ((adapter, actual), (weights, projector.state_dict())):
        require(saved.keys() == current.keys(), "Weight names differ")
        for key, tensor in saved.items():
            require(tensor.dtype == current[key].dtype == torch.float32 and torch.isfinite(tensor).all()
                    and torch.equal(tensor, current[key].cpu()), f"Invalid restored tensor: {key}")


class UnpaddedTokenizer:
    """Keep real ID 0 in preprocess_v1's length count for one unpadded example."""
    pad_token_id = -100

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def samples(path, images, tokenizer, processor, expected_count):
    conversation.default_conversation = conversation.conv_templates["v1"]
    args = DataArguments(data_path=str(path), image_folder=str(images),
                         image_aspect_ratio="pad", is_multimodal=True)
    args.image_processor = processor
    args.mm_use_im_start_end = False
    data = LazySupervisedDataset(str(path), UnpaddedTokenizer(tokenizer), args)
    require(len(data) == expected_count, f"Unexpected number of rows in {path}")
    seen = set()
    for row in data.list_data_dict:
        image = images / row["image"]
        require(image.resolve().is_relative_to(images.resolve()), f"Invalid image path: {image}")
        require(row["image_sha256"] not in seen and digest(image) == row["image_sha256"],
                f"Repeated or changed image: {image}")
        seen.add(row["image_sha256"])
    return data


def forward(model, sample, budget):
    ids = sample["input_ids"].unsqueeze(0).cuda()
    labels = sample["labels"].unsqueeze(0).cuda()
    require(ids.size(1) <= 769 and ids.eq(-200).sum() == 1, "Invalid length or image count")
    offset = int(ids[0].eq(-200).nonzero().item())
    require(labels[0, offset] == -100 and labels[0, 0] == -100, "Invalid prompt mask")
    image = sample["image"].unsqueeze(0).to(device="cuda", dtype=torch.float16)
    with torch.autocast("cuda", dtype=torch.float16):
        root = model.get_base_model()
        _, pos, mask, _, embeds, expanded = root.prepare_inputs_labels_for_multimodal(
            ids, None, torch.ones_like(ids, dtype=torch.bool), None, labels, image)
        expected = torch.cat((labels[:, :offset], labels.new_full((1, budget), -100),
                              labels[:, offset + 1:]), dim=1)
        require(embeds.shape == (1, expected.size(1), 5120) and embeds.dtype == torch.float16
                and mask.all() and torch.equal(expanded, expected),
                "Visual slots or supervised tokens changed")
        return model(inputs_embeds=embeds, position_ids=pos, attention_mask=mask,
                     labels=expanded, use_cache=False, return_dict=True)


def groups_for(model, spec):
    adapter, projector = {}, {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        require(param.dtype == torch.float32, f"Unexpected trainable dtype: {name}")
        if ".lora_" in name:
            adapter[name] = param
        elif ".mm_projector." in name:
            projector[name] = param
        else:
            raise ValueError(f"Unexpected trainable: {name}")
    require(len(adapter) == 560 and len(projector) == 4, "Incomplete optimizer")
    return [{"params": list(group.values()), "param_names": list(group), "lr": lr}
            for group, lr in ((adapter, spec["lora_lr"]), (projector, spec["projector_lr"]))]


@torch.no_grad()
def generate_tokens(model, prompt, images, *, generate_fn=None, **kwargs):
    require(prompt.size(0) == 1 and prompt.eq(-200).sum() == 1, "Expected one unpadded image prompt")
    kwargs["attention_mask"] = torch.ones_like(prompt, dtype=torch.bool)
    with torch.autocast("cuda", dtype=torch.float16):
        generate = model.generate if generate_fn is None else generate_fn
        return generate(prompt, images=images, **kwargs)


@torch.no_grad()
def probe(model, sample, budget):
    """Save a small numerical witness independent of dropout and optimizer state."""
    was_training = model.training
    model.eval()
    first_answer = int(sample["labels"].ne(-100).nonzero()[0].item())
    prompt = sample["input_ids"][:first_answer].unsqueeze(0).cuda()
    image = sample["image"].unsqueeze(0).to(device="cuda", dtype=torch.float16)
    output = generate_tokens(model, prompt, image, max_new_tokens=2, min_new_tokens=2,
                             do_sample=False, num_beams=1, use_cache=True,
                             output_logits=True, return_dict_in_generate=True)
    logits = torch.stack(output.logits).float().cpu()
    cache = output.past_key_values
    require(len(cache) == 40 and all(k.size(-2) == prompt.size(1) + budget for k, _ in cache),
            "Expected expanded prefill and one cached decode")
    require(torch.isfinite(logits).all(), "Nonfinite probe")
    if was_training:
        model.train()
        model.get_base_model().get_vision_tower().eval()
    return {"logits": logits, "ids": output.sequences.cpu()}


def optimizer_snapshot(optimizer):
    # CUDA managed tensors have process-local storage. Persist plain CPU copies.
    torch.cuda.synchronize()
    snapshot = optimizer.state_dict()
    snapshot["state"] = {
        key: {name: value.detach().to("cpu", copy=True) if torch.is_tensor(value) else value
              for name, value in state.items()}
        for key, state in snapshot["state"].items()
    }
    return snapshot


def restore_optimizer(optimizer, snapshot, step):
    # bnb 0.43.3 load_state_dict moves saved moments to CUDA without re-creating UVM.
    for gi, (group, saved) in enumerate(zip(optimizer.param_groups, snapshot["param_groups"], strict=True)):
        require(group["param_names"] == saved["param_names"], "Optimizer order changed")
        group["lr"] = saved["lr"]
        for pi, (param, key) in enumerate(zip(group["params"], saved["params"], strict=True)):
            optimizer.init_state(group, param, gi, pi)
            target = optimizer.state[param]
            source = snapshot["state"][key]
            require(target.keys() == source.keys() and source["step"] == step, "Optimizer state mismatch")
            for name, value in source.items():
                if name == "step":
                    target[name] = step
                else:
                    require(value.dtype == target[name].dtype and value.shape == target[name].shape,
                            f"Unexpected optimizer buffer: {name}")
                    target[name].copy_(value)
            for name in ("state1", "state2"):
                require(getattr(target[name], "is_paged", False) == (param.numel() >= 100000),
                        "Paged moment allocation mismatch")
    torch.cuda.synchronize()


def checkpoint(out, step, provenance, model, optimizer, scheduler, scaler, witness):
    temp = out / f".partial-{uuid4().hex}"
    bundle = temp / "bundle"
    bundle.mkdir(parents=True)
    model.save_pretrained(str(bundle / "adapter"), safe_serialization=True, save_embedding_layers=False)
    save_file(model.get_base_model().get_model().mm_projector.state_dict(),
              str(bundle / "projector.safetensors"))
    files = {name: digest(bundle / name) for name in
             ("adapter/adapter_config.json", "adapter/adapter_model.safetensors", "projector.safetensors")}
    manifest = {**provenance, "step": step, "files": files}
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    torch.save({"optimizer": optimizer_snapshot(optimizer), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(), "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(), "step": step, "probe": witness},
               temp / "state.pt")
    hashes = {name: digest(temp / name) for name in ("state.pt", "bundle/manifest.json")}
    (temp / "checksums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    temp.rename(out / f"step-{step:04d}")


def learning_rate_factor(index, warmup, total):
    if index < warmup:
        return (index + 1) / warmup
    return (1 + math.cos(math.pi * (index + 1 - warmup) / (total + 1 - warmup))) / 2


def log_metrics(**values):
    clean = {k: None if isinstance(v, float) and not math.isfinite(v) else v
             for k, v in values.items()}
    print(json.dumps(clean, allow_nan=False), flush=True)


@torch.no_grad()
def evaluate_dev(model, data, budget, step):
    begin = time.monotonic()
    model.eval()
    total = 0
    loss_sum = 0.0
    for row in data:
        count = int(row["labels"][1:].ne(-100).sum())
        require(count > 0, "Empty dev supervision")
        loss = forward(model, row, budget).loss.item()
        require(math.isfinite(loss), "Nonfinite dev loss")
        total += count
        loss_sum += count * loss
    model.train()
    model.get_base_model().get_vision_tower().eval()
    log_metrics(dev_at=step, dev_loss=loss_sum / total, dev_targets=total,
                dev_seconds=time.monotonic() - begin)


def update(model, rows, optimizer, scheduler, scaler, budget, spec):
    counts = [int(row["labels"][1:].ne(-100).sum()) for row in rows]
    require(min(counts) > 0, "Empty supervision")
    total = sum(counts)
    optimizer.zero_grad(set_to_none=True)
    scale_before = scaler.get_scale()
    loss_sum = 0.0
    for row, count in zip(rows, counts):
        loss = forward(model, row, budget).loss
        scaled_loss = scaler.scale(loss * (count / total))
        if not torch.isfinite(loss):
            scaler.update(new_scale=scale_before * scaler.get_backoff_factor())
            return dict(skipped=True, reason="nonfinite_loss", loss=None, scale=scaler.get_scale())
        scaled_loss.backward()
        loss_sum += loss.item() * count
    scaler.unscale_(optimizer)
    groups = optimizer.param_groups
    params = [param for group in groups for param in group["params"]]
    require(all(p.grad is not None for p in params), "Disconnected trainable tensor")
    group_norms = [torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in group["params"]]))
                   for group in groups]
    norm = torch.nn.utils.clip_grad_norm_(params, spec["max_grad_norm"], error_if_nonfinite=False)
    lrs = [g["lr"] for g in groups]
    # unscale_ records nonfinite elements before clipping. A norm reduction alone
    # can also overflow with entirely finite gradients, which GradScaler cannot see.
    if not torch.isfinite(norm) and all(torch.isfinite(p.grad).all() for p in params):
        scaler.update(new_scale=scale_before * scaler.get_backoff_factor())
        return dict(skipped=True, reason="norm_overflow", grad_norm=None, scale=scaler.get_scale())
    snapshots = []
    if scheduler.last_epoch == 0 and torch.isfinite(norm):
        for group in groups:
            param = next(p for p in group["params"] if p.grad.ne(0).any())
            snapshots.append((param, param.detach().clone()))
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < scale_before:
        return dict(skipped=True, reason="gradient_overflow", grad_norm=norm.item(),
                    scale=scaler.get_scale(), loss=loss_sum / total)
    require(torch.isfinite(norm), "Invalid norm after successful optimizer step")
    for param, before in snapshots:
        require(torch.isfinite(param).all() and not torch.equal(param, before), "No optimizer update")
    scheduler.step()
    return dict(skipped=False, loss=loss_sum / total, targets=total, grad_norm=norm.item(), lr=lrs,
                lora_grad_norm=group_norms[0].item(), projector_grad_norm=group_norms[1].item(),
                scale=scaler.get_scale(), checked_updates=len(snapshots))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(64, 256), required=True)
    parser.add_argument("--mode", choices=("smoke", "throughput", "train"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Frozen LLaVA JSON array")
    parser.add_argument("--dataset-sha256", required=True, help="Frozen dataset_manifest.json SHA-256")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, default=Path.home() / "vtc-assets")
    parser.add_argument("--out", type=Path, required=True, help="New attempt directory")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", type=Path, help="Trusted step directory from this run")
    action.add_argument("--verify", type=Path, help="Reload a step in a fresh process, no updates")
    args = parser.parse_args()
    dataset_manifest = args.data.with_name("dataset_manifest.json")
    require(digest(dataset_manifest) == args.dataset_sha256, "Dataset manifest changed")
    data_sha = digest(args.data)
    require(data_sha == read(dataset_manifest)["files"][args.mode + ".json"]["sha256"],
            "Dataset does not match the frozen split")
    recipe = read(HERE / "recipe.json")
    spec = recipe["training"]
    require(args.budget in spec["visual_tokens"] and spec["world_size"] == spec["micro_batch_size"] == 1,
            "This runner supports only the two single-GPU arms")
    require(spec["updates"] * spec["gradient_accumulation_steps"] == recipe["data"]["train_conversations"]
            and spec["updates"] == spec["export_update"] and spec["epochs"] == 1, "Invalid exposure")
    seed = recipe["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    require(torch.cuda.device_count() == 1, "Expose exactly one GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=False)
    provenance = dict(run_id=args.out.resolve().parent.name, budget=args.budget,
                      mode=args.mode, base_revision=recipe["model"]["revision"],
                      recipe_sha256=digest(HERE / "recipe.json"), data_sha256=data_sha,
                      dataset_sha256=args.dataset_sha256,
                      assets_sha256=digest(HERE / recipe["assets"]), code_sha256=digest(__file__))
    source = args.resume or args.verify
    bundle = None
    if source:
        require(source.resolve().parent.parent == args.out.resolve().parent, "Different logical Run")
        hashes = read(source / "checksums.json")
        require(set(hashes) == {"state.pt", "bundle/manifest.json"}, "Missing checkpoint digests")
        verify_files(source, hashes)
        bundle = source / "bundle"
        manifest = read(bundle / "manifest.json")
        require(all(manifest[k] == v for k, v in provenance.items()), "Cross-run checkpoint mismatch")
    lock = read(HERE / recipe["assets"])
    models = args.assets_root / "models"
    tokenizer, model, processor = load_model(models / lock["base"]["repo"], models / lock["clip"]["repo"],
                                             args.budget, recipe, bundle, training=not args.verify)
    print(json.dumps({"load_peak_allocated": torch.cuda.max_memory_allocated(),
                      "load_peak_reserved": torch.cuda.max_memory_reserved()}), flush=True)
    steps = {"smoke": spec["smoke_updates"], "throughput": spec["throughput_updates"],
             "train": spec["updates"]}[args.mode]
    accum = spec["gradient_accumulation_steps"]
    data = samples(args.data, args.images, tokenizer, processor, steps * accum)
    dev = None
    if args.mode == "train" and not args.verify:
        path = args.data.with_name("dev.json")
        verify_files(path.parent, {"dev.json": read(dataset_manifest)["files"]["dev.json"]})
        dev = samples(path, args.images, tokenizer, processor, recipe["data"]["dev_conversations"])
        training_images = {r["image_sha256"] for r in data.list_data_dict}
        require(training_images.isdisjoint(r["image_sha256"] for r in dev.list_data_dict),
                "Train/dev image overlap")
    start = 0
    if source:
        # Only local, trusted E007 states contain Python/NumPy RNG objects.
        state = torch.load(source / "state.pt", map_location="cpu", weights_only=False)
        start = state["step"]
        require(start == manifest["step"] and 0 < start <= steps, "Invalid checkpoint step")
        witness = probe(model, data[0], args.budget)
        torch.testing.assert_close(witness["logits"], state["probe"]["logits"], atol=1e-3, rtol=1e-3)
        require(torch.equal(witness["ids"], state["probe"]["ids"]), "Probe token mismatch")
        if args.verify:
            print(json.dumps({**provenance, "verified_step": start,
                              "manifest_sha256": digest(bundle / "manifest.json")}), flush=True)
            return
        require(start < steps, "Run already complete")
    require(spec["optimizer"] == "bnb.optim.PagedAdamW8bit", "Unsupported optimizer")
    optimizer = bnb.optim.PagedAdamW8bit(groups_for(model, spec), betas=tuple(spec["betas"]),
                                        eps=spec["eps"], weight_decay=spec["weight_decay"],
                                        min_8bit_size=4096, block_wise=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: learning_rate_factor(i, spec["warmup_steps"], spec["updates"]))
    scaler = torch.amp.GradScaler("cuda", init_scale=float(spec["grad_scaler_init_scale"]))
    if source:
        restore_optimizer(optimizer, state["optimizer"], start)
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        del state
    print(json.dumps(provenance), flush=True)
    if dev is not None and start == 0 and 0 in spec["dev_at_updates"]:
        evaluate_dev(model, dev, args.budget, start)
    for step in range(start + 1, steps + 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        rows = [data[i] for i in range((step - 1) * accum, step * accum)]
        lengths = [len(row["input_ids"]) for row in rows]
        if args.mode == "smoke":
            require(max(lengths) >= recipe["data"]["smoke_long_raw_min"], "Missing long sample")
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()
        for retry in range(spec["max_consecutive_skips"]):
            metrics = update(model, rows, optimizer, scheduler, scaler, args.budget, spec)
            if not metrics["skipped"]:
                break
            log_metrics(pending_step=step, consecutive_skips=retry + 1, **metrics)
            torch.set_rng_state(rng)
            torch.cuda.set_rng_state(cuda_rng)
        else:
            raise FloatingPointError(f"Repeated nonfinite gradients or loss at update {step}")
        if step == 1:
            require(all(m.compute_dtype == torch.float16 for m in model.modules()
                        if isinstance(m, bnb.nn.Linear4bit)), "Unexpected 4-bit compute dtype")
        torch.cuda.synchronize()
        metrics.update(step=step, seconds=time.monotonic() - begin, max_length=max(lengths) + args.budget - 1,
                       peak_allocated=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved())
        log_metrics(retries=retry, **metrics)
        if dev is not None and step in spec["dev_at_updates"]:
            optimizer.zero_grad(set_to_none=True)
            evaluate_dev(model, dev, args.budget, step)
        if (step == steps or step % spec["save_every_updates"] == 0 or
                (args.mode == "smoke" and step == spec["smoke_resume_at"])):
            begin = time.monotonic()
            witness = probe(model, data[0], args.budget)
            checkpoint(args.out, step, provenance, model, optimizer, scheduler, scaler, witness)
            print(json.dumps({"step": step, "save_and_probe_seconds": time.monotonic() - begin}), flush=True)


if __name__ == "__main__":
    main()
