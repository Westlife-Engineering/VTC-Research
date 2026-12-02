"""Run from the remote experiment root in a fresh process for each arm."""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path("/home/zengzx/vtc-fourier-eval")
def one(pattern):
    path, = ROOT.glob(pattern)
    return path

def sample():
    parquet = sorted(ROOT.glob("data/RefCOCO/*/data/val-*.parquet"))[0]
    row = next(pq.ParquetFile(parquet).iter_batches(batch_size=1)).to_pylist()[0]
    image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    spec = importlib.util.spec_from_file_location("refcoco_rec", one("src/lmms-eval-*/lmms_eval/tasks/refcoco/utils_rec.py"))
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    x, y, w, h = row["bbox"]
    W, H = image.size
    gt = [x/W, y/H, (x+w)/W, (y+h)/H]
    doc = dict(question_id=row["question_id"], answer=row["answer"][0], bbox=gt)
    return image, doc, scorer, [row.get("image_id",row["image"].get("path")),row["question_id"],0]

def assess(scorer, doc, raw):
    result = scorer.refcoco_bbox_rec_process_result(doc, [raw])["refcoco_IoU"]
    box = result["pred"]
    valid = 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
    return dict(pred_box=box, valid_bbox=valid, iou=scorer.refcoco_bbox_rec_iou([result]) if valid else 0.0)

def run(arm, digits_control=False):
    image, doc, scorer, key = sample()
    prompt = scorer.refcoco_bbox_rec_doc_to_text(doc)
    loop = assess(scorer, doc, json.dumps(doc["bbox"]))
    assert loop["iou"] == 1.0
    report = dict(arm=arm, sample_key=key, img_wh=image.size, prompt=prompt, gt=doc["bbox"], loopback=loop)
    if digits_control:
        from PIL import ImageDraw, ImageFont
        image = Image.new("RGB", (640,428), "white")
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 90)
        ImageDraw.Draw(image).text((320,214), "730582", anchor="mm", fill="black", font=font)
        prompt = "Read the number shown. Output only the digits."
        report = dict(arm=arm, sample_key="synthetic-digits-730582", img_wh=image.size, prompt=prompt, gt="730582")
    if arm == "loop":
        return report
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    sys.path.insert(0,str(one("src/Fourier-Compressor-*")))
    from fourier_compressor.integrations.qwen_vl import helpers, apply_to_qwen2_5_vl

    dense = one("models/Qwen2.5-VL-3B-Instruct/*")
    weights = one("models/Fourier-*/*") if arm == "fourier" else dense
    processor = AutoProcessor.from_pretrained(dense, min_pixels=256*784, max_pixels=256*784)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(weights, torch_dtype=torch.float16, attn_implementation="sdpa", device_map={"":"cuda:0"}).eval()
    def finite(value):
        assert torch.isfinite(value).all().item(), "nonfinite tensor"
    original = model.visual.forward
    def visual(*args, **kwargs):
        out = original(*args, **kwargs)
        finite(out)
        report["orig_vis_tokens"] = out.shape[0]
        return out
    model.visual.forward = visual
    if arm in ("fourier","dct","spatial"):
        if arm == "spatial":
            def pool(features, grid, ratio, norm):
                t,h,w = grid.tolist()
                h,w = h//2,w//2
                out_hw = max(1,int(h*ratio)),max(1,int(w*ratio))
                x = features.reshape(t,h,w,-1).permute(0,3,1,2)
                out = F.adaptive_avg_pool2d(x,out_hw).permute(0,2,3,1)
                return out.reshape(-1,features.shape[-1]),out_hw
            helpers.compress_one_image = pool
        apply_to_qwen2_5_vl(model, processor, ratio=2/3)
    text = processor.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}], tokenize=False, add_generation_prompt=True)
    batch = processor(images=[image],text=[text],return_tensors="pt")
    pixels = batch["pixel_values"]
    report.update(pixel_sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest(), orig_grid=batch["image_grid_thw"].tolist(), weights=str(weights), dtype="fp16", backend="sdpa")
    batch = batch.to("cuda")
    pad = int((batch.input_ids == model.config.image_token_id).sum())
    def verify(mod, args, kwargs, out):
        finite(out)
        assert out.shape[0] == pad
        grid = kwargs["grid_thw"]
        assert int(grid.prod().item()) // 4 == pad
        report["comp_grid"] = grid.tolist()
        report["comp_vis_tokens"] = pad
        if arm == "zero":
            return torch.zeros_like(out)
    model.visual.register_forward_hook(verify, with_kwargs=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**batch, do_sample=False,max_new_tokens=64,return_dict_in_generate=True,output_logits=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-t0
    for logits in generated.logits:
        finite(logits)
    ids = generated.sequences[:,batch.input_ids.shape[1]:]
    raw = processor.batch_decode(ids,skip_special_tokens=True)[0]
    score = {"exact_match":raw.strip() == "730582"} if digits_control else assess(scorer,doc,raw)
    report.update(image_pad=pad,raw=raw,gen_tokens=ids.shape[1],generation_seconds=elapsed,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),**score)
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=["loop","dense","fourier","dct","spatial","zero"])
    parser.add_argument("--digits-control",action="store_true")
    args = parser.parse_args()
    report = run(args.arm, args.digits_control)
    print(json.dumps(report),flush=True)


