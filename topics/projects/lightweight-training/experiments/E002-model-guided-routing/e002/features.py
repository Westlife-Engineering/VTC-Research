"""Selection signals written by the extract stage, and the selections the main table builds from them."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from . import signals
from .cohort import view_key

HW = (24, 24)
KEEP = 72
TAPS = (7, 8, 15, 16, 23, 24, 31, 32)
DEPTH = {"q8": ("qwen", 8), "q16-global": ("qwen", 16), "q24": ("qwen", 24), "q32": ("qwen", 32),
         "ad8": ("ad", 8), "ad16": ("ad", 16), "ad24": ("ad", 24), "ad32": ("ad", 32),
         "q-merger": ("qwen", "merger_dev"), "ad-merger": ("ad", "merger_dev"), "ad-compare": ("ad", "cmp_dev")}
QWEN_ARMS = ("full-576", "div", "q8", "q16-global", "q24", "q32", "q-merger")
AD_ARMS = ("ad8", "ad16", "ad24", "ad32", "ad-merger", "ad-compare")
ALL_ARMS = ("qwen", "ad-paired", "ad-self", *QWEN_ARMS, *AD_ARMS, "q-attn", "ad-attn")


def select_scores(scores) -> dict:
    """Cells by descending FP32 score, ties to the smaller index; the boundary is reported for the 72nd cell."""
    values = scores.detach().float().reshape(-1)
    order = signals.topk_stable(values, KEEP + 1)
    cut = float(values[order[KEEP - 1]])
    return dict(order=order[:KEEP], cells=sorted(order[:KEEP]), cut=cut, gap=float(cut - values[order[KEEP]]),
                tied=int((values == cut).sum()))


class Features:
    def __init__(self, run: Path, support: str = "R1"):
        """`support` names the normal image the deviation signals were computed against (R1, or R2 for the small batch)."""
        self.support = support
        folder = run / ("features" if support == "R1" else f"features-{support.lower()}")
        self.folders = {model: folder / model for model in ("qwen", "ad")}
        self.index = {model: (json.loads((folder / "index.json").read_text()) if (folder / "index.json").exists() else {})
                      for model, folder in self.folders.items()}
        self.by_view = {model: {entry["view_id"]: key for key, entry in index.items()} for model, index in self.index.items()}
        self.cache: dict = {}

    select_scores = staticmethod(select_scores)

    def get(self, model: str, view_id: str) -> dict:
        key = self.by_view[model][view_id]
        if (model, key) not in self.cache:
            self.cache[model, key] = torch.load(self.folders[model] / f"{key}.pt", weights_only=True)
        return self.cache[model, key]

    def scores(self, view_id: str, arm: str):
        model, name = DEPTH[arm]
        data = self.get(model, view_id)
        if isinstance(name, int):
            return data["dev"][TAPS.index(name)]
        return data[name]

    def select(self, view_id: str, arm: str) -> dict:
        """72 query cells in raster order, with the ranked order and the boundary diagnostics."""
        if arm == "div":
            order = self.get("qwen", view_id)["div"].tolist()
            return dict(cells=sorted(order), order=order, signal=arm)
        return dict(self.select_scores(self.scores(view_id, arm)), signal=arm, model=DEPTH[arm][0])

    def from_cells(self, cells, signal) -> dict:
        return dict(cells=sorted(int(c) for c in cells), signal=signal)


RAW = 576


def attention_order(record: dict, layers=(7, 21)) -> list[int]:
    """All 576 raw query cells by the prediction row's mean attention over the 0-based layer range `layers`.

    AD-Copilot's 100 comparison rows follow the raw rows in the query slot and are never ranked: a selection names cells.
    """
    pred = record["pred"][layers[0]:layers[1]].float().mean(0)
    return signals.topk_stable(pred.index_select(0, record["query_rows"][:RAW]), RAW)


def attention_cells(record: dict, layers=(7, 21)) -> dict:
    """The first 72 cells of `attention_order` with the same boundary diagnostics as the feature signals."""
    order = attention_order(record, layers)
    values = record["pred"][layers[0]:layers[1]].float().mean(0)
    values = values.index_select(0, record["query_rows"][:RAW])
    cut = float(values[order[KEEP - 1]])
    return dict(order=order[:KEEP], cells=sorted(order[:KEEP]), cut=cut, gap=float(cut - values[order[KEEP]]),
                tied=int((values == cut).sum()), signal="attention", layers=list(layers))


class Attention:
    """Per-question attention summaries of the full-pair arms: [layers, L] for the prediction row, stem and options."""

    def __init__(self, run: Path):
        self.folder = run / "answers" / "attention"
        self.folder.mkdir(parents=True, exist_ok=True)

    def path(self, host: str, question_id: str, variant: str = "base") -> Path:
        return self.folder / f"{host}-{variant}-{view_key(question_id)}.pt"

    def put(self, host, question_id, record, variant: str = "base") -> None:
        torch.save(record, self.path(host, question_id, variant))

    def get(self, host, question_id, variant: str = "base") -> dict:
        return torch.load(self.path(host, question_id, variant), weights_only=True)

    def has(self, host, question_id, variant: str = "base") -> bool:
        return self.path(host, question_id, variant).exists()


def summarise_attention(probs: torch.Tensor, packed, slots: dict[str, torch.Tensor]) -> dict:
    """Head-mean attention per layer for each reader row group, and the mass each group puts on each slot."""
    n_stem, n_opt = len(packed.stem_rows), len(packed.option_rows)
    pred = probs[:, 0].float().mean(1)
    stem = probs[:, 1:1 + n_stem].float().mean((1, 2)) if n_stem else None
    options = probs[:, 1 + n_stem:1 + n_stem + n_opt].float().mean((1, 2)) if n_opt else None
    readers = {name: per for name, per in (("pred", pred), ("stem", stem), ("options", options)) if per is not None}
    mass = {name: {slot: per.index_select(1, rows).sum(1).cpu() for slot, rows in slots.items()}
            for name, per in readers.items()}
    return dict(pred=pred.cpu(), stem=None if stem is None else stem.cpu(),
                options=None if options is None else options.cpu(), mass=mass,
                slot_rows={slot: int(rows.numel()) for slot, rows in slots.items()})
