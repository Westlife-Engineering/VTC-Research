"""Fixed small source and tokenizer assets for the gpu39 baseline adapters."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ASSETS = Path(os.environ.get("VTC_ASSETS_HOME", "~/vtc-assets")).expanduser()
SOURCES = ASSETS / "baseline-sources"
REFCOCO = Path(os.environ.get("FOURIER_RUNS_HOME", "~/vtc-runs/fourier-llava")).expanduser() / "refcoco-val-v1"
LMMS = "9a895c4424b71c65745cf260c6a6b25b25c3e428"

ORIGINS = {
    "mqt": ("gordonhu608/MQT-LLaVA", "92c35d063912fd5e21d64713b710dfb6bdbdf95a", {
        "projector.py": "llava/model/multimodal_projector/builder.py",
    }),
    "tokenpacker": ("CircleRadon/TokenPacker", "771a16e7462c3afb908a0c429513ba43f709f2c1", {
        "projector.py": "llava/model/multimodal_projector/builder.py",
        "clip_encoder.py": "llava/model/multimodal_encoder/clip_encoder.py",
    }),
    "visionzip": ("JIA-Lab-research/VisionZip", "8f86b55c6f000eb033e6912538af2dd7dcb30502", {
        "visionzip/clip_encoder.py": "visionzip/clip_encoder.py",
        "visionzip/utils.py": "visionzip/utils.py",
    }),
}
MODELS = {
    "mqt": ("gordonhu/MQT-LLaVA-7b", "089bfb3094e9c8c27c8cc557fc3e1a54bd3394ee"),
    "tokenpacker": ("sunshine-lwt/TokenPacker-7b-144token", "204173b35d1ada0e996aae72a445714a4704597a"),
    "vanilla": ("liuhaotian/llava-v1.5-7b", "4481d270cc22fd5c4d1bb5df129622006ccd9234"),
    "f144": ("whyisverysmart/Fourier-LLaVA-v1.5-7B-144", "00087a79da8cfc2c1bdb797a1bb186ece02a3991"),
    "clip": ("openai/clip-vit-large-patch14-336", "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"),
}
TOKENIZER_FILES = {
    "merges.txt": 524657,
    "tokenizer.json": 2224041,
    "tokenizer_config.json": 844,
    "vocab.json": 862328,
    "special_tokens_map.json": 389,
}


def checkpoint(arm):
    repo, rev = MODELS["vanilla" if arm in ("visionzip", "cdpruner") else arm]
    alias = ASSETS / "models" / repo
    if alias.resolve(strict=True).name != rev:
        raise ValueError(f"Wrong revision for {alias}: expected {rev}")
    return alias


def code_path(arm):
    return SOURCES / f"{arm}-{ORIGINS[arm][1]}"


def ready(arm):
    checkpoint(arm)
    if arm in ORIGINS:
        source = code_path(arm)
        manifest = json.loads((source / "sha256.json").read_text())
        for name in ORIGINS[arm][2]:
            exists = hashlib.sha256((source / name).read_bytes()).hexdigest()
            if exists != manifest[name]:
                raise ValueError(f"Source integrity failure: {source / name}")
    if arm == "cdpruner":
        clip = checkpoint("clip")
        for name, size in TOKENIZER_FILES.items():
            if (clip / name).stat().st_size != size:
                raise ValueError(f"Wrong CLIP tokenizer file: {name}")


def fetch_bytes(url):
    return subprocess.check_output(["curl", "-fLsS", "--connect-timeout", "7", "--max-time", "22", url], timeout=25)


def fetch_sources(arm):
    repo, rev, files = ORIGINS[arm]
    root = code_path(arm)
    if (root / "sha256.json").exists():
        ready(arm)
        return
    checksums = {}
    for name, upstream in files.items():
        url = f"https://raw.githubusercontent.com/{repo}/{rev}/{upstream}"
        try:
            data = fetch_bytes(url)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            data = fetch_bytes(f"https://cdn.jsdelivr.net/gh/{repo}@{rev}/{upstream}")
        if len(data) > 256 * 1024:
            raise ValueError(f"Unexpected source size: {url}")
        compile(data, str(upstream), "exec")
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        checksums[name] = hashlib.sha256(data).hexdigest()
    (root / "sha256.json").write_text(json.dumps(checksums, indent=2) + "\n")
    print(f"Prepared {arm}: {root}", flush=True)


def fetch_tokenizer():
    repo, rev = MODELS["clip"]
    clip = checkpoint("clip").resolve()
    endpoint = "https://hf-mirror.com"
    info = json.loads(fetch_bytes(f"{endpoint}/api/models/{repo}/revision/{rev}?blobs=true"))
    if info["sha"] != rev:
        raise RuntimeError("Unexpected CLIP tokenizer metadata revision")
    files = {row["rfilename"]: row for row in info["siblings"]}
    for name, size in TOKENIZER_FILES.items():
        if (clip / name).is_file():
            continue
        data = fetch_bytes(f"{endpoint}/{repo}/resolve/{rev}/{name}")
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if len(data) != size or digest != files[name]["blobId"]:
            raise ValueError(f"CLIP tokenizer digest mismatch: {name}")
        blob = clip.parent.parent / "blobs" / digest
        if not blob.is_file():
            tmp = blob.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(blob)
        (clip / name).symlink_to(Path("../../blobs") / digest)
    ready("cdpruner")
    print(f"Prepared CDPruner tokenizer: {clip}", flush=True)

if __name__ == "__main__":
    import concurrent.futures
    if shutil.disk_usage(ASSETS).free < 30 * 2**30:
        raise SystemExit("Asset filesystem has less than 30 GiB free")
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_OFFLINE="0")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch_sources, arm) for arm in ORIGINS]
        futures.append(pool.submit(fetch_tokenizer))
        for future in futures:
            future.result()
