"""E002 deep ViT capture and native-Qwen readout on the two frozen development batches."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import signals, vision
from .cohort import Sample
from .config import load_pilot
from .features import RAW, TAPS, Features, select_scores
from .images import load
from .main_table import grid, support_rows
from .nested import Nested, binary, compare_orders
from .propagation import _cosine, summarise
from .records import Store
from .runlog import Ledger, progress, stage

HW = (24, 24)
LAYERS = (8, 16, 24, 32)


class DeepSample(Sample):
    """Verify the entire worker manifest while limiting interventions to selected pairs."""

    def __init__(self, pairs_json: Path | None = None):
        super().__init__()
        self.ids = None
        if pairs_json is not None:
            pairs = json.loads(pairs_json.read_text())
            if not isinstance(pairs, list) or not all(isinstance(value, str) for value in pairs):
                raise ValueError("--pairs-json must contain a JSON list of pair IDs")
            self.ids = set(pairs)
            if not pairs or len(pairs) != len(self.ids) or not self.ids <= {p["pair_id"] for p in self.pairs}:
                raise ValueError("pair list is empty or contains unknown or duplicated IDs")

    def small_pairs(self):
        if self.ids is None:
            return super().small_pairs()
        return [pair for pair in self.pairs if pair["pair_id"] in self.ids]


@torch.no_grad()
def swap_trace(tower, normal, visible, choices, layers=LAYERS):
    """Replay one block from both directions, using the same raster cell for donor and recipient."""
    grid_thw = torch.tensor(vision.GRID, device=normal.device)
    initial = [vision.prefix(tower, pixels, grid_thw) for pixels in (normal, visible)]
    first, second = initial
    metadata = [row[1:4] for row in initial]
    hidden = [first[0], second[0]]
    if not torch.equal(first[-1], second[-1]):
        raise ValueError("the two ViT inputs use different cell permutations")
    order = vision.inverse(first[-1]).to(normal.device)
    result = {}
    stop = max(layers)
    for block in range(1, stop + 1):
        before = hidden
        hidden = [vision.blocks(tower, value, block - 1, block, cu, window, pos)
                  for value, (pos, cu, window) in zip(before, metadata)]
        if block not in layers:
            continue
        for name, cell in choices.items():
            tick = time.monotonic()
            idx = 4 * int(order[cell])
            rows = slice(idx, idx + 4)
            identity = name == "identity"
            swapped = [value.clone() for value in before]
            for side in range(2):
                swapped[side][rows] = before[side if identity else 1 - side][rows]
                changed = (swapped[side] != before[side]).any(-1)
                if bool(changed[:rows.start].any()) or bool(changed[rows.stop:].any()):
                    raise ValueError("more than the named cell was replaced")
            outputs = [vision.blocks(tower, value, block - 1, block, cu, window, pos)
                       for value, (pos, cu, window) in zip(swapped, metadata)]
            exact = all(torch.equal(value, baseline) for value, baseline in zip(outputs, hidden))
            if identity and not exact:
                raise ValueError(f"same-value replay differs at ViT block {block}")
            traces = [(1 - _cosine(value, baseline)).index_select(0, order)
                      for value, baseline in zip(outputs, hidden)]
            # Bitwise unchanged rows get exactly zero rather than the FP32 cosine roundoff floor.
            for trace, value, baseline in zip(traces, outputs, hidden):
                changed = (value != baseline).any(-1).view(-1, 4).any(-1).index_select(0, order)
                trace.masked_fill_(~changed, 0).clamp_min_(0)
            source = before[0][rows] if identity else before[1][rows]
            comparison = 0.0 if identity else float((1 - _cosine(before[0][rows], source)).clamp_min(0).item())
            report = summarise(dict(a=traces[0], b=traces[1], input_change=comparison, replay_exact=exact,
                                    replay=max(float((value - baseline).abs().amax())
                                               for value, baseline in zip(outputs, hidden))), cell)
            result[block, name] = dict(
                cell=cell, input_change=comparison, replay_exact=exact, output_max_abs=report["replay_max"],
                full_attention=block - 1 in tower.fullatt_block_indexes,
                normal=report["a"], visible=report["b"],
                normal_distance=traces[0].tolist(), visible_distance=traces[1].tolist(),
                seconds=round(time.monotonic() - tick, 5))
    return result, 2 * stop + 2 * len(layers) * len(choices)


def fixed_merger(query, support):
    """Hold reference cell and subpatch coordinates fixed through all three readouts."""
    if query["h32"].shape != support["h32"].shape or query["z"].shape != support["z"].shape:
        raise ValueError("unmatched fixed-position inputs")
    per_sub = 1 - F.cosine_similarity(query["h32"].float(), support["h32"].float(), dim=-1)
    per_row = 1 - F.cosine_similarity(query["z"].float(), support["z"].float(), dim=-1)
    return dict(sub_max=per_sub.amax(-1), concat=per_sub.mean(-1), merger=per_row)


class DeepViT(Nested):
    def __init__(self, host, model, sample, ledger):
        super().__init__(host, model, sample)
        self.store = Store(sample.run / "answers" / f"deep-vit-{model}.jsonl")
        self.stored = {tuple(row["key"]): row for row in self.store.all() if row.get("status") == "passed"}
        self.ledger = ledger
        self.main_by_key = {(row["arm"], row["question_id"]): row for row in self.main if row["status"] == "passed"}

    def base(self, arm, question_id):
        return self.main_by_key[arm, question_id]

    def put(self, test, setting, key, record):
        if test == "d7-gradxact":
            question = self.sample.by_question[key]
            view = question["view_id"]
            feature = self.features.get(self.model, view)
            dev = feature["dev"][TAPS.index(16)].float().tolist()
            merger = feature["merger_dev"].float().tolist()
            grad = [abs(value) for value in record["gradxact"]]
            attn = record["attention"]
            record.update(question_id=key, view_id=view, pair_id=question["pair_id"],
                          role=question["role"], product=question["product"],
                          block16_deviation=dev, merger_deviation=merger)
            for name, values in (("block16", dev), ("merger", merger)):
                record["comparisons"][f"gradxact_vs_{name}"] = compare_orders(grad, values)
                record["comparisons"][f"attention_vs_{name}"] = compare_orders(attn, values)
        identity = (test, setting, key)
        payload = dict(record, arm=test, setting=setting, test=test, variant="deep")
        self.store.put(identity, payload)
        self.stored[identity] = payload
        self.ledger.add(records=1)

    def direction2(self):
        seed = load_pilot()["seed"]
        for pair in self.sample.small_pairs():
            pair_id = pair["pair_id"]
            normal, visible = (item for _, item in self.sample.sides(pair))
            top = self.features.select(visible["view_id"], "q16-global")["order"][0]
            random = signals.random_control(visible["view_id"], "deep-d2", RAW, {top}, 1, seed=seed)[0]
            choices = dict(global_top=top, random=random, identity=top)
            requested = [f"L{block}:{name}" for block in LAYERS for name in choices]
            if all(self.has("deep-d2", setting, pair_id) for setting in requested):
                continue
            inputs = [load(self.sample.data / item["image"], self.host.device)[0] for item in (normal, visible)]
            tick = time.monotonic()
            rows, forwards = swap_trace(self.host.vi, *inputs, choices)
            self.ledger.add(pairs=1, vit_block_forwards=forwards)
            seconds = round(time.monotonic() - tick, 5)
            for (block, name), value in rows.items():
                setting = f"L{block}:{name}"
                if not self.has("deep-d2", setting, pair_id):
                    self.put("deep-d2", setting, pair_id, dict(
                        value, pair_id=pair_id, block=block, model=self.model, control=name,
                        normal_view=normal["view_id"], visible_view=visible["view_id"],
                        product=pair["product"], camera=pair["camera"], pair_seconds=seconds))

    @torch.no_grad()
    def capture_direction3(self):
        for pair in self.sample.small_pairs():
            pending = [item for _, item in self.sample.sides(pair) if
                       not self.has("deep-d3-signal", self.model, item["view_id"])]
            if not pending:
                continue
            support_id = pair["support"]["R1"]
            support = load(self.sample.support_image(support_id), self.host.device)
            if self.model == "qwen":
                ref = self.host.features(*support, taps=(32,))
                self.ledger.add(vision_passes=1)
            for item in pending:
                view = item["view_id"]
                qry = load(self.sample.data / item["image"], self.host.device)
                if self.model == "qwen":
                    feat = self.host.features(*qry, taps=(32,))
                    self.ledger.add(vision_passes=1)
                else:
                    (ref, feat), _ = self.host.vision(torch.cat([support[0], qry[0]]), 2, taps=(32,))
                    self.ledger.add(vision_passes=2)
                maps = fixed_merger(feat, ref)
                selected = {name: select_scores(values) for name, values in maps.items()}
                self.put("deep-d3-signal", self.model, view, dict(
                    view_id=view, support_view_id=support_id, model=self.model, pair_id=pair["pair_id"],
                    role=item["role"], product=item["product"], camera=item["camera"],
                    matcher="same raster cell and same subpatch coordinates",
                    scores={name: values.tolist() for name, values in maps.items()}, selections=selected))

    @torch.no_grad()
    def read_direction3(self):
        sources = {}
        for model in ("qwen", "ad"):
            store = Store(self.sample.run / "answers" / f"deep-vit-{model}.jsonl")
            sources[model] = {row["view_id"]: row for row in store.all()
                              if row["test"] == "deep-d3-signal" and row["status"] == "passed"}
        for pair in self.sample.small_pairs():
            support = pair["support"]["R1"]
            pooled, anchors = signals.pool_reference(support_rows(self.host, self.sample, support), HW)
            self.ledger.add(vision_passes=1)
            for _, item in self.sample.sides(pair):
                view = item["view_id"]
                z_qry = self.features.get("qwen", view)["z"].to(self.host.device)
                for question in self.sample.questions_of(view):
                    qid = question["question_id"]
                    ids = self.lm.ids_for(self.lm.template(question["body"]), [RAW, RAW])
                    pos = self.lm.positions(ids, grid(self.host.device))
                    for model, records in sources.items():
                        source = records[view]
                        if source["support_view_id"] != support or source["pair_id"] != pair["pair_id"]:
                            raise ValueError("fixed-merger signal provenance differs from the readout")
                        for name, select in source["selections"].items():
                            setting = f"{model}:{name}"
                            if self.has("deep-d3-read", setting, qid):
                                continue
                            index = torch.tensor(select["cells"], device=self.host.device)
                            if len(index) != 72 or len(set(select["cells"])) != 72:
                                raise ValueError("invalid merger readout budget")
                            packed = self.lm.assemble(ids, pos, [pooled, z_qry.index_select(0, index)],
                                                      [anchors, index], prompt=question["body"])
                            selection = dict(ref_mode="pool16", query_mode="cells", query_cells=select["cells"],
                                             ref_anchors=anchors.tolist(), signal=setting)
                            record = self.reading(packed, question, selection)
                            self.put("deep-d3-read", setting, qid, record)

    @torch.no_grad()
    def normal_to_normal(self):
        """Cross the donors at A/B while preserving R1, the 70 cells, indices and 72-row budget."""
        for pair, item, question in binary(self.sample):
            if item["role"] != "normal":
                continue
            qid, view = question["question_id"], item["view_id"]
            sets = ("own-own", "r2-own", "own-r2", "r2-r2")
            if all(self.has("deep-d7-normal-donor", arm, qid) for arm in sets):
                continue
            plan = self.four_group_plan(view)
            r1, r2 = pair["support"]["R1"], pair["support"].get("R2")
            reason = "no-independent-R2" if not r2 else plan.get("missing")
            if reason:
                for arm in sets:
                    if not self.has("deep-d7-normal-donor", arm, qid):
                        self.put("deep-d7-normal-donor", arm, qid,
                                 dict(question_id=qid, view_id=view, missing=reason, plan=plan))
                continue
            donor = self.sample.support_rows[r2]
            if (r2 == r1 or donor["camera"] != item["camera"] or donor["product"] != item["product"]
                    or donor["group_id"] in {item["group_id"], self.sample.support_rows[r1]["group_id"]}):
                raise ValueError("normal donor is not an independent normal on the same camera")
            pooled, anchors = signals.pool_reference(support_rows(self.host, self.sample, r1), HW)
            donor_rows = support_rows(self.host, self.sample, r2)
            self.ledger.add(vision_passes=2)
            query_rows = self.features.get("qwen", view)["z"].to(self.host.device)
            coords = sorted(plan["base70"] + [plan["A"], plan["B"]])
            index = torch.tensor(coords, device=self.host.device)
            ids = self.lm.ids_for(self.lm.template(question["body"]), [RAW, RAW])
            pos = self.lm.positions(ids, grid(self.host.device))
            observed = self.stored.get(("d7-swap", "A+B", qid))
            for arm in sets:
                if self.has("deep-d7-normal-donor", arm, qid):
                    continue
                changed = [plan[cell] for source, cell in zip(arm.split("-"), ("A", "B")) if source == "r2"]
                mixed = query_rows.clone()
                mixed[changed] = donor_rows[changed]
                packed = self.lm.assemble(ids, pos, [pooled, mixed.index_select(0, index)],
                                          [anchors, index], prompt=question["body"])
                record = self.reading(packed, question, dict(
                    query_cells=coords, donor_cells=changed, donor_view_id=r2, support_view_id=r1, plan=plan))
                if not changed and (not observed or record["answer"]["ids"] != observed["answer"]["ids"]
                                    or record["scores"] != observed["scores"]):
                    raise ValueError("normal-donor baseline failed own-value replay")
                distances = (1 - F.cosine_similarity(query_rows[changed].float(), donor_rows[changed].float(), dim=-1)).tolist()
                self.put("deep-d7-normal-donor", arm, qid, dict(record, donor_distances=distances))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("qwen", "ad"))
    parser.add_argument("--stage", required=True, choices=("capture", "importance", "readout"))
    parser.add_argument("--pairs-json", type=Path)
    args = parser.parse_args()
    if args.stage == "readout" and args.model != "qwen":
        parser.error("readout always uses native Qwen")
    sample = DeepSample(args.pairs_json)
    if not sample.small_pairs():
        raise ValueError("no pairs selected for deep ViT")
    ledger = Ledger(f"deep-vit:{args.model}:{args.stage}", run=sample.run)
    with stage(ledger):
        if args.model == "qwen":
            from .qwen import QwenHost
            host = QwenHost()
        else:
            from .adcopilot import ADHost
            host = ADHost()
        runner = DeepViT(host, args.model, sample, ledger)
        if args.stage == "capture":
            runner.direction2()
            runner.capture_direction3()
        elif args.stage == "importance":
            runner.direction7()
            if args.model == "qwen":
                runner.normal_to_normal()
        else:
            runner.read_direction3()
        ledger.notes(pairs=len(sample.small_pairs()), manifest_sha256=sample.manifest_sha256)
        progress(f"deep-vit:{args.model}:{args.stage} finished on {len(sample.small_pairs())} pairs", run=sample.run)


if __name__ == "__main__":
    main()
