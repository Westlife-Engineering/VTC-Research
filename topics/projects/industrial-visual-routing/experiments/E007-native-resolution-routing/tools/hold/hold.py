import argparse
import glob
import sys
import time

import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel

E002 = "/home/zengzx/VTC-Research/topics/projects/fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep"
sys.path.insert(0, E002)
from llava_compat import apply_llava_compat, resolve_local_clip_dir  # noqa: E402

clip_dir = resolve_local_clip_dir()
apply_llava_compat(clip_dir)

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX  # noqa: E402
from llava.conversation import conv_templates  # noqa: E402
from llava.mm_utils import process_images, tokenizer_image_token  # noqa: E402
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--image-glob", required=True)
parser.add_argument("--batch", type=int, default=1)
parser.add_argument("--new-tokens", type=int, default=64)
parser.add_argument("--minutes", type=float, required=True)
args = parser.parse_args()

deadline = time.time() + args.minutes * 60
paths = sorted(glob.glob(args.image_glob))[: args.batch]
assert len(paths) == args.batch, (len(paths), args.batch)
images = [Image.open(path).convert("RGB") for path in paths]

tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
model = LlavaLlamaForCausalLM.from_pretrained(
    args.model,
    low_cpu_mem_usage=True,
    torch_dtype=torch.float16,
    device_map="auto",
)
model.eval()
tower = model.get_model().get_vision_tower()
if not tower.is_loaded:
    tower.image_processor = CLIPImageProcessor.from_pretrained(tower.vision_tower_name)
    tower.vision_tower = CLIPVisionModel.from_pretrained(
        tower.vision_tower_name, device_map={"": 0}, torch_dtype=torch.float16
    )
    tower.vision_tower.requires_grad_(False)
    tower.is_loaded = True

conv = conv_templates["vicuna_v1"].copy()
conv.append_message(
    conv.roles[0],
    DEFAULT_IMAGE_TOKEN + "\nWhat text is in the image?\n"
    "Answer the question using a single word or phrase.",
)
conv.append_message(conv.roles[1], None)
sequence = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
input_ids = sequence.unsqueeze(0).repeat(args.batch, 1).to("cuda:0")
image_tensors = process_images(images, tower.image_processor, model.config)
image_tensors = image_tensors.to("cuda:0", dtype=torch.float16)
image_sizes = [image.size for image in images]
print(
    f"{time.strftime('%F %T')} loaded input_ids={tuple(input_ids.shape)}"
    f" images={tuple(image_tensors.shape)}"
    f" peak_alloc_MiB={torch.cuda.max_memory_allocated() / 2**20:.0f}",
    flush=True,
)

iterations, window_start, start = 0, time.time(), time.time()
while time.time() < deadline:
    with torch.inference_mode():
        model.generate(
            input_ids,
            images=image_tensors,
            image_sizes=image_sizes,
            do_sample=False,
            max_new_tokens=args.new_tokens,
            min_new_tokens=args.new_tokens,
        )
    torch.cuda.synchronize()
    iterations += 1
    if time.time() - window_start >= 30 or iterations == 1:
        now = time.time()
        print(
            f"{time.strftime('%F %T')} iter={iterations} it/s={iterations / (now - start):.2f}"
            f" peak_alloc_MiB={torch.cuda.max_memory_allocated() / 2**20:.0f}",
            flush=True,
        )
        window_start = now
print(f"{time.strftime('%F %T')} deadline reached, exiting iter={iterations}", flush=True)
