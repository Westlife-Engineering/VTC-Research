"""Frozen sample loader. Every path and hash is re-checked here before a model sees an image."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch

from .config import REALIAD_DATA, digest, run_dir

SIDES = ("normal", "visible")
KINDS = ("binary", "type", "location")


def read_lines(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def view_key(view_id: str) -> str:
    return hashlib.sha256(view_id.encode()).hexdigest()[:20]


class Sample:
    def __init__(self, run: Path | None = None):
        self.run = run or run_dir()
        self.data = self.run / "data"
        recorded = dict(line.split("  ", 1)[::-1] for line in (self.data / "MANIFEST.sha256").read_text().split("\n") if line)
        for name, sha in recorded.items():
            if digest(self.data / name) != sha:
                raise ValueError(f"{name} differs from MANIFEST.sha256")
        self.manifest_sha256 = digest(self.data / "MANIFEST.sha256")
        self.manifest = json.loads((self.data / "manifest.json").read_text())
        self.pairs = read_lines(self.data / "pairs.jsonl")
        self.items = {row["view_id"]: row for row in read_lines(self.data / "items.jsonl")}
        self.support_rows = {row["view_id"]: row for row in read_lines(self.data / "supports.jsonl")}
        self.questions = read_lines(self.data / "questions.jsonl")
        self.gaps = read_lines(self.data / "gaps.jsonl")
        self.by_question = {row["question_id"]: row for row in self.questions}
        if len(self.by_question) != len(self.questions):
            raise ValueError("duplicate question ids")
        self.by_pair = defaultdict(list)
        for question in self.questions:
            self.by_pair[question["pair_id"]].append(question)
        self.support_of = {pair["support"]["R1"]: pair for pair in self.pairs}
        self.verify()

    def verify(self) -> dict:
        """Independent of the preparing code: files exist, hashes match, pair and menu rules hold."""
        catalog = {}
        wanted = set(self.support_rows) | set(self.items)
        with (REALIAD_DATA / "catalog.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["view_id"] in wanted:
                    catalog[row["view_id"]] = row
        if set(catalog) != wanted:
            raise ValueError("some sample views are absent from the frozen catalog")
        for view_id, item in self.items.items():
            row = catalog[view_id]
            if (row["role"] != "train" or row["visibility"] != item["role"]
                    or digest(self.data / item["image"]) != row["source_sha256"]
                    or item["image"] != "originals/" + view_id):
                raise ValueError(f"item file or role disagrees with the catalog: {view_id}")
            if item["mask"] and digest(self.data / item["mask"]) != row["mask_sha256"]:
                raise ValueError(f"mask file disagrees with the catalog: {view_id}")
        for view_id, support in self.support_rows.items():
            row = catalog[view_id]
            if (row["role"] != "train" or row["visibility"] != "normal" or row["object_defect_code"] != "OK"
                    or support["image"] != "originals/" + view_id
                    or digest(self.data / support["image"]) != row["source_sha256"]
                    or support["image_sha256"] != row["source_sha256"]):
                raise ValueError(f"support file is not the catalogued normal view: {view_id}")
        for pair in self.pairs:
            normal, visible = self.items[pair["normal"]["view_id"]], self.items[pair["visible"]["view_id"]]
            if (normal["role"] != "normal" or visible["role"] != "visible" or normal["camera"] != pair["camera"]
                    or visible["camera"] != pair["camera"] or normal["group_id"] == visible["group_id"]):
                raise ValueError(f"pair violates the same-camera, different-group rule: {pair['pair_id']}")
            for label, view_id in pair["support"].items():
                if view_id is not None and catalog[view_id]["camera"] != pair["camera"]:
                    raise ValueError(f"{label} support is not on the pair camera: {pair['pair_id']}")
            menus = defaultdict(set)
            for side in SIDES:
                for question in self.by_pair[pair["pair_id"]]:
                    if question["view_id"] == pair[side]["view_id"]:
                        menus[question["kind"]].add(json.dumps(question["menu"], sort_keys=True))
            if any(len(values) != 1 for values in menus.values()):
                raise ValueError(f"the two items of a pair do not share one menu: {pair['pair_id']}")
        return dict(pairs=len(self.pairs), items=len(self.items), supports=len(self.support_rows),
                    questions=len(self.questions))

    def sides(self, pair) -> list[tuple[str, dict]]:
        return [(side, self.items[pair[side]["view_id"]]) for side in SIDES]

    def support_image(self, view_id: str) -> Path:
        return self.data / "originals" / view_id

    def questions_of(self, view_id: str) -> list[dict]:
        return [question for question in self.questions if question["view_id"] == view_id]

    def small_pairs(self) -> list[dict]:
        return [pair for pair in self.pairs if pair["small_batch"]]


def facts(sample: Sample) -> dict[str, dict]:
    """Question id -> item facts needed by the scorer."""
    return {question["question_id"]: dict(question, tiny=question["area_bin"] == "tiny",
                                          coverage=sample.items[question["view_id"]]["coverage"],
                                          image=str(sample.data / sample.items[question["view_id"]]["image"]))
            for question in sample.questions}


def coverage_tensor(item: dict) -> torch.Tensor:
    return torch.tensor(item["coverage"], dtype=torch.float32)
