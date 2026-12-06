"""Build revision-named native caches from the existing parquet snapshots."""

import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path

from protocol import ASSETS, REV, TASKS, offline


LOCK = json.loads(Path(__file__).with_name("datasets.lock.json").read_text())
ARCHIVE_SHA = "b29f13c18df2f013371b51cc7a36e84530f57f2c03df0f5118f543a5c01b07a0"


def fetch_assets():
    from huggingface_hub import hf_hub_download
    from urllib.request import urlretrieve
    dest = ASSETS / "datasets"
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"lmms-eval-{REV}.tgz"
    if not archive.is_file():
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=dest) as tmp:
            file = Path(tmp) / "source.tgz"
            urlretrieve(f"https://codeload.github.com/EvolvingLMMs-Lab/lmms-eval/tar.gz/{REV}", file)
            if hashlib.sha256(file.read_bytes()).hexdigest() != ARCHIVE_SHA:
                raise ValueError("Unexpected lmms-eval source archive")
            file.replace(archive)
    for row in LOCK:
        for name in row["files"]:
            hf_hub_download(repo_type="dataset", repo_id=row["repo"], revision=row["revision"],
                            filename=name, cache_dir=os.environ["HF_HUB_CACHE"])
    return archive


def check_revision(dataset, row):
    files = [Path(entry["filename"]).resolve() for entry in dataset.cache_files]
    root = Path(os.environ["HF_DATASETS_CACHE"]).resolve()
    if not files or any(not f.is_relative_to(root) or row["revision"] not in f.parts for f in files):
        raise ValueError(f"Unexpected Arrow files for {row['config']}: {files}")


def prepare(archive):
    import lmms_eval
    from datasets.data_files import DataFilesDict
    from datasets.naming import camelcase_to_snakecase
    from datasets.packaged_modules.parquet.parquet import Parquet, ParquetConfig

    files = [
        "gqa/gqa.yaml",
        "scienceqa/scienceqa_img.yaml",
        "ocrbench/ocrbench.yaml",
        "docvqa/docvqa_val.yaml",
        "docvqa/_default_template_docvqa_yaml",
    ]
    root = Path(lmms_eval.__file__).parent / "tasks"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected lmms-eval source archive")
    with tarfile.open(archive) as tar:
        for name in files:
            target = root / name
            data = tar.extractfile(f"lmms-eval-{REV}/lmms_eval/tasks/{name}").read()
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"Upstream task definition differs: {target}")
            if not target.exists():
                target.write_bytes(data)
    entries = LOCK
    for row in entries:
        dataset = row["repo"].split("/")[-1]
        cfg = row["config"] or "default"
        snapshot = (Path(os.environ["HF_HUB_CACHE"]) / ("datasets--" + row["repo"].replace("/", "--"))
                    / "snapshots" / row["revision"])
        paths = []
        for name, expected in row["files"].items():
            path = snapshot / name
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block)
            if h.hexdigest() != expected:
                raise ValueError(f"Shard checksum mismatch: {path}")
            paths.append(str(path))
        files = DataFilesDict.from_patterns({row["split"]: paths})
        config = ParquetConfig(name=cfg, data_files=files)
        Parquet.BUILDER_CONFIGS = [config]
        Parquet.builder_configs = {cfg: config}
        builder = Parquet(
            dataset_name=camelcase_to_snakecase(dataset),
            repo_id=row["repo"],
            config_name=cfg,
            hash=row["revision"],
            cache_dir=os.environ["HF_DATASETS_CACHE"],
        )
        if builder.config_id != cfg:
            raise ValueError(builder.config_id)
        builder.download_and_prepare()


def native(name):
    from lmms_eval.tasks import TaskManager, get_task_dict

    return get_task_dict([name], task_manager=TaskManager(model_name="llava"))[name]


def audit():
    from PIL import Image

    rows = {}
    for name, count in TASKS.items():
        task = native(name)
        docs = task.test_docs()
        repo = {"gqa": "lmms-lab/GQA", "scienceqa_img": "lmms-lab/ScienceQA",
                "docvqa_val": "lmms-lab/DocVQA", "ocrbench": "echo840/OCRBench"}[name]
        row = next(r for r in LOCK if r["repo"] == repo)
        check_revision(docs, row)
        assert len(docs) == count
        for i in (0, count // 2, count - 1):
            doc = docs[i]
            (image,) = task.doc_to_visual(doc)
            if name == "gqa" and i == 0:
                raw = task.config.doc_to_visual.__globals__["GQA_RAW_IMAGE_DATASET"]
                check_revision(raw, next(r for r in LOCK if r["config"] == "testdev_balanced_images"))
            prompt = task.doc_to_text(doc)
            target = task.doc_to_target(doc)
            answer = target[0] if isinstance(target, list) else target
            metrics = task.process_results(doc, [str(answer)])
            assert isinstance(image, Image.Image) and prompt and metrics
            print(
                name,
                count,
                i,
                image.size,
                hashlib.sha256(image.tobytes()).hexdigest()[:12],
                sorted(metrics),
                flush=True,
            )
        rows[name] = count
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=Path, metavar="PINNED_LMMS_TARBALL")
    parser.add_argument("--fetch", action="store_true", help="Fetch and verify the locked assets, then build and audit offline")
    args = parser.parse_args()
    if args.fetch:
        os.environ.setdefault("HF_HUB_CACHE", str(ASSETS / "cache/hf-hub"))
        import sys
        archive = fetch_assets()
        offline()
        os.execv(sys.executable, [sys.executable, __file__, "--prepare", str(archive)])
    offline()
    if args.prepare:
        prepare(args.prepare)
    audit()
