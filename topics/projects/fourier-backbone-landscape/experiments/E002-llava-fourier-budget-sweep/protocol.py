"""Shared constants and machine-local path selection."""

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("VTC_ASSETS_HOME", "~/vtc-assets")).expanduser()
RUNS = Path(
    os.environ.get("FOURIER_RUNS_HOME", "~/vtc-runs/fourier-llava")
).expanduser()
LOCK = json.loads((HERE / "weights.lock.json").read_text())
ARMS = {"vanilla": 576, "f144": 144, "f256": 256, "f64": 64, "f36": 36}
TASKS = {"gqa": 12578, "scienceqa_img": 2017, "ocrbench": 1000, "docvqa_val": 5349}
ANCHORS = dict(
    gqa=dict(zip(ARMS, [62, 61.7, 62.7, 60.4, 59.5])),
    scienceqa_img=dict(zip(ARMS, [66.8, 69, 69.9, 69.3, 69])),
)
METRICS = dict(
    gqa="exact_match",
    scienceqa_img="exact_match",
    ocrbench="ocrbench_accuracy",
    docvqa_val="anls",
)
REV = "9a895c4424b71c65745cf260c6a6b25b25c3e428"


def offline():
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_EVALUATE_OFFLINE="1"
    )
    for key, folder in [
        ("HF_HUB_CACHE", "hf-hub"),
        ("HF_DATASETS_CACHE", "hf-datasets"),
    ]:
        if key == "HF_DATASETS_CACHE":
            os.environ[key] = str(ASSETS / "cache/fourier-llava-arrow-v2")
        else:
            os.environ.setdefault(key, str(ASSETS / "cache" / folder))


def checkpoint(arm):
    ident = (
        "liuhaotian/llava-v1.5-7b"
        if arm == "vanilla"
        else "whyisverysmart/Fourier-LLaVA-v1.5-7B-" + str(ARMS[arm])
    )
    alias = ASSETS / "models" / ident
    if alias.resolve(strict=True).name != LOCK[ident]["revision"]:
        raise ValueError(f"Wrong checkpoint revision: {alias}")
    return alias
