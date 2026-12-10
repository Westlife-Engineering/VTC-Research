"""Single-process E007 adapter for the pinned lmms-eval Simple LLaVA CLI."""
import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E002-llava-fourier-budget-sweep"))
from protocol import ASSETS, offline
from offline_tasks import LOCK, check_revision

offline()
import torch
from lmms_eval.models import AVAILABLE_SIMPLE_MODELS
from lmms_eval.models.simple import llava
from train import digest, generate_tokens, load_model, read, require, verify_files


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def cli_options():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--tasks", choices=("ocrbench", "gqa"), required=True)
    return parser.parse_known_args()[0]


class E007Llava(llava.Llava):
    def __init__(self, arm, **kwargs):
        options = cli_options()
        self.task = options.tasks
        self.out = options.output_path
        self.out.mkdir(parents=True, exist_ok=True)
        self.arm = arm
        recipe = read(HERE / "recipe.json")
        self.settings = recipe["benchmark"]
        valid = set(self.settings["arms"])
        if self.task == "ocrbench":
            valid.update(self.settings["initial_ocr_arms"])
        require(arm in valid and torch.cuda.device_count() == 1, "Unexpected arm or GPU count")
        self.tokens = 576 if arm == "vanilla-576" else int(arm.split("-")[0][1:])
        bundle = os.environ.get("E007_BUNDLE")
        manifest = None
        reload_hash = None
        if arm.endswith("-adapted"):
            require(bundle, "Missing bundle")
            manifest = read(Path(bundle) / "manifest.json")
            reload_log = Path(os.environ["E007_RELOAD_LOG"])
            receipt = json.loads(reload_log.read_text().strip().splitlines()[-1])
            require(receipt["verified_step"] == manifest["step"]
                    and receipt["manifest_sha256"] == digest(Path(bundle) / "manifest.json"),
                    "Missing matching reload verification")
            reload_hash = digest(reload_log)
            dataset = Path(os.environ["E007_TRAIN_MANIFEST"])
            require(manifest["mode"] == "train" and manifest["step"] == recipe["training"]["export_update"]
                    and manifest["dataset_sha256"] == digest(dataset)
                    and manifest["data_sha256"] == read(dataset)["files"]["train.json"]["sha256"]
                    and manifest["code_sha256"] == digest(HERE / "train.py"), "Wrong training artifact")
        else:
            require(not bundle, "Direct arms cannot load adapters")
        lock = read(HERE / recipe["assets"])
        verify_files(Path(llava.__file__).resolve().parents[2], lock["lmms_sha256"])
        base = ASSETS / "models" / lock["base"]["repo"]
        clip = ASSETS / "models" / lock["clip"]["repo"]
        tokenizer, model, processor = load_model(base, clip, self.tokens, recipe, bundle=bundle,
                                                 scaled=arm.endswith("-scaled"))
        kwargs.update(device="cuda:0", device_map="auto", tie_weights=False, conv_template="vicuna_v1",
                      attn_implementation="sdpa", use_cache=True)
        with patch.object(llava, "load_pretrained_model",
                          return_value=(tokenizer, model, processor, model.config.max_position_embeddings)):
            super().__init__(pretrained=str(base), **kwargs)
        require(self.batch_size == 1 and self.accelerator.num_processes == 1, "One unpadded example per process")
        multiplier = 1.0
        if arm.endswith("-scaled"):
            multiplier = recipe["vision"]["reserve_by_tokens"][str(self.tokens)] / 24
        record = dict(multiplier=multiplier, arm=arm, task=self.task, budget=self.tokens,
                      bundle=manifest, reload_sha256=reload_hash,
                      argv=sys.argv, recipe=recipe, assets_sha256=digest(HERE / recipe["assets"]),
                      train_sha256=digest(HERE / "train.py"), bench_sha256=digest(__file__),
                      gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                      device=torch.cuda.get_device_name(), load_peak=torch.cuda.max_memory_allocated())
        with (self.out / "e007.json").open("x") as stream:
            json.dump(record, stream, indent=2)

    def generate_until(self, requests):
        # Keep the native prompt/Collator and carry IDs through its length sort.
        current = {}
        wrapped = []
        checked_revision = False
        repo = "echo840/OCRBench" if self.task == "ocrbench" else "lmms-lab/GQA"
        sources = {row["config"]: row for row in LOCK if row["repo"] == repo}
        instructions = sources[None if self.task == "ocrbench" else "testdev_balanced_instructions"]
        for request in requests:
            context, params, visual, idx, task, split = request.args

            def observe(doc, visual=visual, idx=idx, split=split):
                nonlocal checked_revision
                images = visual(doc)
                if not checked_revision:
                    require(split == instructions["split"], "Unexpected evaluation split")
                    check_revision(self.task_dict[self.task][split], instructions)
                    if self.task == "gqa":
                        function = visual.__self__.config.doc_to_visual
                        check_revision(function.__globals__["GQA_RAW_IMAGE_DATASET"], sources["testdev_balanced_images"])
                    checked_revision = True
                require(len(images) == 1, "Expected one image")
                current.clear()
                current.update(doc_id=int(idx), split=split, size=images[0].size,
                               image_id=str(doc["imageId"]) if self.task == "gqa" else None,
                               source_rgb=hashlib.sha256(images[0].convert("RGB").tobytes()).hexdigest())
                return images

            item = copy(request)
            item.arguments = (context, dict(params), observe, idx, task, split)
            wrapped.append(item)

        model = self.model
        original_generate = model.generate

        def checked(ids, images, **kw):
            for key in ("do_sample", "num_beams", "use_cache", "temperature", "top_p"):
                require(kw[key] == self.settings[key], f"Unexpected generation option: {key}")
            require(kw["max_new_tokens"] == self.settings["max_new_tokens"][self.task], "Wrong token cap")
            kw["attention_mask"] = torch.ones_like(ids, dtype=torch.bool)
            current.update(prompt=fingerprint(ids), prompt_length=ids.size(1), mask=fingerprint(kw["attention_mask"]),
                           pixels=fingerprint(images), unknown_ids=int(ids.eq(0).sum()),
                           options={k: v for k, v in kw.items() if k not in ("attention_mask", "image_sizes")})
            torch.cuda.synchronize()
            start = time.monotonic()
            output = generate_tokens(model, ids, images, generate_fn=original_generate, **kw)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            eos = self.tokenizer.eos_token_id
            current.update(seconds=elapsed, generated=output.shape[-1], eos_id=eos,
                           first_eos=bool(output[0, 0] == eos), hit_cap=output.size(1) == kw["max_new_tokens"],
                           peak_allocated=torch.cuda.max_memory_allocated(),
                           peak_reserved=torch.cuda.max_memory_reserved())
            require(current.get("vit") == 576 and current.get("projected") == self.tokens
                    and current.get("prefill") == ids.size(1) - 1 + self.tokens, "Incorrect visual budget")
            trace.write(json.dumps(current, allow_nan=False) + "\n")
            return output

        def tower(module, args, output):
            current["vit"] = output.shape[-2]

        def projector(module, args, output):
            features = args[0]
            current.update(projected=output.shape[-2], feature_dtype=str(features.dtype),
                           feature_rms=features.float().square().mean().sqrt().item(),
                           projected_dtype=str(output.dtype))

        def language(module, args, kwargs):
            embeds = kwargs.get("inputs_embeds")
            if embeds is not None and embeds.size(1) > 1:
                current["prefill"] = embeds.size(1)

        root = model.get_base_model() if self.arm.endswith("-adapted") else model
        with (self.out / "trace.jsonl").open("x", buffering=1) as trace:
            with root.get_vision_tower().register_forward_hook(tower), \
                    root.get_model().mm_projector.register_forward_hook(projector), \
                    root.get_model().register_forward_pre_hook(language, with_kwargs=True), \
                    patch.object(model, "generate", checked):
                return super().generate_until(wrapped)


if __name__ == "__main__":
    from lmms_eval.__main__ import cli_evaluate

    AVAILABLE_SIMPLE_MODELS["llava"] = "__main__.E007Llava"
    cli_evaluate()
