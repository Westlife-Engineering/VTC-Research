"""Build revision-named native caches from the existing parquet snapshots."""

import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path

from protocol import ASSETS, REV, TASKS, offline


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
    with tarfile.open(archive) as tar:
        for name in files:
            target = root / name
            data = tar.extractfile(f"lmms-eval-{REV}/lmms_eval/tasks/{name}").read()
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"Upstream task definition differs: {target}")
            if not target.exists():
                target.write_bytes(data)
    entries = json.loads((ASSETS / "datasets/fourier-llava-snapshots.json").read_text())
    for row in entries:
        dataset = row["repo"].split("/")[-1]
        cfg = row["config"] or "default"
        paths = row["files"]
        for p in paths:
            if row["revision"] not in Path(p).parts or not Path(p).is_file():
                raise ValueError(p)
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
        assert len(docs) == count
        for i in (0, count // 2, count - 1):
            doc = docs[i]
            (image,) = task.doc_to_visual(doc)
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
    offline()
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=Path, metavar="PINNED_LMMS_TARBALL")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    audit()
