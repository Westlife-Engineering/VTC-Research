"""E002 extension directions 4–6 on the frozen, disjoint deep cohorts.

Each output file has one owner (model, direction, batch, shard). The main table and
its attention records must already exist in E002_RUN. Verification uses CPU only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import signals
from .cohort import Sample
from .features import Attention, Features, RAW, attention_order, select_scores, summarise_attention
from .images import load
from .lm import EdgeBlock
from .main_table import answer_record, grid, support_rows
from .nested import DOSES, HW, RANDOM_DOSES, TARGETS
from .questions import reordered
from .records import Store
from .scoring import outcome
from .runlog import Ledger, progress, stage, tensor_digest

BASE_ARM = {"qwen": "qwen", "ad": "ad-paired"}
ATTENTION_ARM = {"qwen": "q-attn", "ad": "ad-attn"}
BANDS = ((1, 7), (8, 14), (15, 21), (22, 28))
READERS = ("pred", "stem", "options")
MASK_BANDS = BANDS[1:]
MASK_SETS = ("none", "top4", "random4", "top72", "all576")
D4_SETTINGS = tuple(f"{direction}:{group}{dose}" for direction in ("p2s", "s2p")
                    for group, doses in (("top", DOSES), ("random", RANDOM_DOSES), ("low", RANDOM_DOSES))
                    for dose in doses)
D6_SETTINGS = tuple(f"{target}:{name}:L{lo}-{hi}"
                    for lo, hi in MASK_BANDS for target in TARGETS for name in MASK_SETS)
D5_SETTINGS = tuple(f"{source}:{name}" for source in BASE_ARM for name in ("maps", "per-question", "shared"))


def selected_pairs(sample, batch: int, shard: int, shards: int):
    cohorts = sample.manifest["cohorts"]
    ids = cohorts[f"deep_{batch}"]
    if len(ids) != len(set(ids)) or set(cohorts["deep_1"]) & set(cohorts["deep_2"]):
        raise ValueError("deep cohorts contain repeated pair IDs")
    wanted = set(ids[shard::shards])
    return [pair for pair in sample.pairs if pair["pair_id"] in wanted]


def output_path(run, task: str, batch: int, model: str, shard: int, shards: int):
    return run / "answers" / "deep-llm" / f"{task}-b{batch}-{model}-s{shard}-of-{shards}.jsonl"


def answer_matches(a: dict, b: dict) -> bool:
    return a["scores"] == b["scores"] and a["answer"]["ids"] == b["answer"]["ids"]


def d4_cells(scores: torch.Tensor, view: str, direction: str) -> dict:
    top = signals.topk_stable(scores, RAW)
    low = signals.topk_stable(-scores, RAW)
    return ({f"top{k}": top[:k] for k in DOSES}
            | {f"random{k}": signals.random_control(view, f"d4-{direction}", RAW, top[:k], k)
               for k in RANDOM_DOSES}
            | {f"low{k}": low[:k] for k in RANDOM_DOSES})


def query_map(record: dict) -> torch.Tensor:
    """The pilot readout, averaged over prediction-row layers 8–21."""
    return record["pred"][7:21].float().mean(0).index_select(0, record["query_rows"][:RAW])


def shared_map(scores: list[torch.Tensor]) -> torch.Tensor:
    """Give every valid question equal weight after normalizing its mass on raw query rows."""
    maps = torch.stack(scores)
    mass = maps.sum(1, keepdim=True)
    if not bool((mass > 0).all()):
        raise ValueError("a question has zero attention on all raw query cells")
    return (maps / mass).mean(0)


def band_maps(record: dict) -> list[dict]:
    result = []
    for lo, hi in BANDS:
        for reader in READERS:
            read = record[reader]
            if read is None:
                result.append(dict(reader=reader, layers=[lo, hi], status="absent-reader"))
                continue
            values = read[lo - 1:hi].float().mean(0)
            rank = select_scores(values.index_select(0, record["query_rows"][:RAW]))
            mass = {slot: float(per[lo - 1:hi].mean()) for slot, per in record["mass"][reader].items()}
            result.append(dict(reader=reader, layers=[lo, hi], status="present", mass=mass,
                               mean_per_key={slot: val / record["slot_rows"][slot] for slot, val in mass.items()},
                               nonvisual_mass=float(values.sum()) - sum(mass.values()), **rank))
    return result


class Deep:
    def __init__(self, sample, host, model, task, batch, shard, shards, ledger):
        self.sample, self.host, self.lm = sample, host, host.lm
        self.model, self.task, self.batch, self.ledger = model, task, batch, ledger
        self.store = Store(output_path(sample.run, task, batch, model, shard, shards))
        self.features = Features(sample.run)
        self.attention = Attention(sample.run)
        self.baselines = {}
        for row in Store(sample.run / "answers" / "main.jsonl").all():
            if row.get("status") == "passed" and row["variant"] == "base":
                self.baselines[row["arm"], row["question_id"]] = row

    def pending(self, question, settings) -> bool:
        return any(not self.store.has(setting, question["question_id"]) for setting in settings)

    def put(self, setting, question, record) -> None:
        qid = question["question_id"]
        metadata = {key: question[key] for key in ("question_id", "view_id", "pair_id", "product", "role", "kind",
                                                   "area_bin", "defect_code")}
        payload = {key: value for key, value in record.items() if key not in ("key", "status")}
        self.store.put((setting, qid), metadata | payload | dict(
            arm=self.task, test=self.task, setting=setting, deep_batch=self.batch, model=self.model,
            manifest_sha256=self.sample.manifest_sha256))
        self.ledger.add(records=1)

    def base(self, arm, question):
        return self.baselines[arm, question["question_id"]]

    def answer(self, packed, question, selection, block=None):
        record = answer_record(self.lm, packed, question, selection, f"deep-{self.batch}", "R1", block=block)
        self.ledger.add(answer_forwards=1, decode_forwards=record["answer"]["steps"] - 1)
        return record

    def qwen_pair(self, pair):
        rows = support_rows(self.host, self.sample, pair["support"]["R1"])
        self.ledger.add(vision_passes=1)
        return rows

    def ad_pixels(self, pair, item):
        return tuple(load(path, self.host.device)[0] for path in (
            self.sample.support_image(pair["support"]["R1"]), self.sample.data / item["image"]))

    def direction4(self, pair, item, question):
        host = self.host
        ref, qry = self.ad_pixels(pair, item)
        feats, stock = host.vision(torch.cat([ref, qry]), 2, taps=())
        paired = host.compare([feats[0]["pre"], feats[1]["pre"]])
        alone = host.self_compare(feats[1]["pre"])
        self.ledger.add(vision_passes=2, comparison_encodes=3, comparison_aggregates=3)
        if not torch.equal(paired["rows"], stock):
            raise RuntimeError("AD paired comparison decomposition differs from stock")
        scores = signals.compare_signal(paired["encoded"][1], alone["encoded"][1], host.inverse)
        width = 1 - F.cosine_similarity(stock[1].float(), alone["rows"][1].float(), dim=-1)
        endpoint_width = dict(rows_cos_mean=float(width.mean()), rows_cos_max=float(width.max()))
        reference = (feats[0]["z"], stock[0])
        starts = {"p2s": (paired, alone, "ad-paired", "ad-self"),
                  "s2p": (alone, paired, "ad-self", "ad-paired")}
        for direction, (start, end, start_arm, end_arm) in starts.items():
            start_base, end_base = self.base(start_arm, question), self.base(end_arm, question)
            for name, cells in d4_cells(scores, item["view_id"], direction).items():
                setting = f"{direction}:{name}"
                if not self.pending(question, (setting,)):
                    continue
                mixed = start["encoded"].clone()
                where = (4 * host.inverse[cells][:, None] + torch.arange(4, device=host.device)).flatten()
                mixed[1].index_copy_(0, where, end["encoded"][1].index_select(0, where))
                rows = host.aggregate(mixed)[1]
                self.ledger.add(comparison_aggregates=1)
                packed = host.pack(question["body"], reference, (feats[1]["z"], rows))
                row = self.answer(packed, question, dict(cells=cells, raster_cell_count=RAW))
                start_exact = bool(torch.equal(rows, start["rows"][1]))
                end_exact = bool(torch.equal(rows, end["rows"][1]))
                n = len(cells)
                if not n and (not start_exact or not answer_matches(row, start_base)):
                    raise RuntimeError(f"AD zero-dose replay differs on {question['question_id']} {direction}")
                if n == RAW and (not end_exact or not answer_matches(row, end_base)):
                    raise RuntimeError(f"AD full-dose replay differs on {question['question_id']} {direction}")
                distance = 1 - F.cosine_similarity(rows.float(), start["rows"][1].float(), dim=-1)
                self.put(setting, question, row | dict(
                    direction=direction, controls=name.rstrip("0123456789"), n_cells=n, start_arm=start_arm,
                    end_arm=end_arm, reaggregation_matches_endpoint=(start_exact if not n else end_exact if n == RAW else None),
                    baseline_margin=start_base["margin"], end_margin=end_base["margin"],
                    delta=row["margin"] - start_base["margin"],
                    changed_score_cells=[float(scores[cell]) for cell in cells],
                    changed_rows=int((rows != start["rows"][1]).any(-1).sum()),
                    comparison_rows_sha256=tensor_digest(rows), endpoint_width=endpoint_width,
                    rows_cos_mean=float(distance.mean()), rows_cos_max=float(distance.max())))

    def direction5(self, pair, item, questions, z_ref):
        z_qry = self.features.get("qwen", item["view_id"])["z"].to(self.host.device)
        pooled, anchors = signals.pool_reference(z_ref, HW)
        for source, source_arm in ATTENTION_ARM.items():
            records = {q["question_id"]: self.attention.get(source, q["question_id"]) for q in questions}
            maps = {qid: query_map(record) for qid, record in records.items()}
            shared = select_scores(shared_map(list(maps.values())))
            for question in questions:
                qid = question["question_id"]
                if self.pending(question, (f"{source}:maps",)):
                    self.put(f"{source}:maps", question, dict(
                        readout=band_maps(records[qid]), common_question_ids=list(maps), shared_cells=shared["cells"]))
                own = select_scores(maps[qid])
                base = self.base(source_arm, question)
                if own["cells"] != base["selection"]["query_cells"]:
                    raise RuntimeError(f"per-question attention selection does not reproduce {source_arm} for {qid}")
                same_cells = own["cells"] == shared["cells"]
                selection = dict(ref_mode="pool16", ref_anchors=anchors.tolist(), source=source,
                                 layers=[8, 21], query_mode="cells")
                if self.pending(question, (f"{source}:per-question",)):
                    self.put(f"{source}:per-question", question, base | dict(
                        selection=selection | dict(query_cells=own["cells"], order=own["order"]), reused_from=source_arm, seconds=0.0))
                if self.pending(question, (f"{source}:shared",)):
                    selected = dict(query_cells=shared["cells"], order=shared["order"])
                    if same_cells:
                        row = base | dict(selection=selection | selected, reused_from=source_arm, seconds=0.0)
                    else:
                        index = torch.tensor(shared["cells"], device=self.host.device)
                        ids = self.lm.ids_for(self.lm.template(question["body"]), [RAW, RAW])
                        pos = self.lm.positions(ids, grid(self.host.device))
                        packed = self.lm.assemble(ids, pos, [pooled, z_qry.index_select(0, index)], [anchors, index],
                                                  prompt=question["body"])
                        row = self.answer(packed, question, selection | selected)
                    self.put(f"{source}:shared", question, row | dict(
                        common_question_ids=list(maps), reference_arm=source_arm,
                        overlap72=len(set(own["cells"]) & set(shared["cells"]))))

    def direction6(self, pair, item, question, z_ref):
        host = self.host
        qid = question["question_id"]
        if self.model == "qwen":
            z_qry = self.features.get("qwen", item["view_id"])["z"].to(host.device)
            ids = self.lm.ids_for(self.lm.template(question["body"]), [RAW, RAW])
            packed = self.lm.assemble(ids, self.lm.positions(ids, grid(host.device)), [z_ref, z_qry],
                                      prompt=question["body"])
        else:
            feats = host.pair(*self.ad_pixels(pair, item), taps=())
            self.ledger.add(vision_passes=2, comparison_encodes=1, comparison_aggregates=1)
            packed = host.pack(question["body"], (feats["ref"]["z"], feats["cmp_ref"]),
                               (feats["qry"]["z"], feats["cmp_qry"]))
        record = self.attention.get(self.model, qid)
        if (not torch.equal(record["query_rows"], packed.query_rows.cpu())
                or not torch.equal(record["ref_rows"], packed.ref_rows.cpu())
                or record["pred_row"] != packed.pred_row):
            raise RuntimeError("the full packed input does not match the attention slots")
        order = attention_order(record)
        sets = dict(none=[], top4=order[:4], top72=order[:72], all576=list(range(RAW)),
                    random4=signals.random_control(item["view_id"], "d6", RAW, order[:4], 4))
        pred = torch.tensor([packed.pred_row], device=host.device)
        targets = dict(pred=pred, stem=packed.stem_rows, joint=torch.cat([pred, packed.stem_rows]).unique())
        if not len(targets["stem"]):
            raise RuntimeError(f"binary question has an empty stem: {qid}")
        arm = BASE_ARM[self.model]
        base = self.base(arm, question)
        for lo, hi in MASK_BANDS:
            layers = range(lo, hi + 1)
            for target, trows in targets.items():
                for name, cells in sets.items():
                    setting = f"{target}:{name}:L{lo}-{hi}"
                    if not self.pending(question, (setting,)):
                        continue
                    cols = packed.query_rows[:RAW][cells]
                    pred_mass = record["pred"][:, cols.cpu()].sum(1)
                    stem_mass = record["stem"][:, cols.cpu()].sum(1) * len(targets["stem"])
                    mass = {"pred": pred_mass, "stem": stem_mass, "joint": pred_mass + stem_mass}[target]
                    block = EdgeBlock(frozenset(layers), trows, cols)
                    row = self.answer(packed, question, dict(
                        target=target, cells=cells, layers=[lo, hi], ranking_layers=[8, 21]), block=block)
                    actual = self.lm.last_block
                    if set(actual) != (set(layers) if cells else set()):
                        raise RuntimeError("unexpected layers reached by edge block")
                    if not cells and not answer_matches(row, base):
                        raise RuntimeError(f"empty edge block differs from baseline for {qid}")
                    self.put(setting, question, row | dict(
                        baseline_arm=arm, baseline_margin=base["margin"], delta=row["margin"] - base["margin"],
                        blocked_mass={str(layer): float(mass[layer - 1]) for layer in layers},
                        in_forward={str(layer): list(v) for layer, v in actual.items()},
                        target_rows=trows.tolist(), source_rows=cols.tolist(), n_edges=len(trows) * len(cols) * len(layers)))

    def comparison_cross(self, pair):
        """Match both query donors by camera, with the original support and prompt fixed."""
        host = self.host
        sides = self.sample.sides(pair)
        features = {}
        for side, item in sides:
            features[side] = host.pair(*self.ad_pixels(pair, item), taps=())
            self.ledger.add(vision_passes=2, comparison_encodes=1, comparison_aggregates=1)
        for side, item in sides:
            question = next(q for q in self.sample.questions_of(item["view_id"]) if q["kind"] == "binary")
            other = "normal" if side == "visible" else "visible"
            own = features[side]
            reference = (own["ref"]["z"], own["cmp_ref"])
            base = self.base("ad-paired", question)
            for raw in (side, other):
                for cmp in (side, other):
                    setting = f"raw-{raw}:cmp-{cmp}"
                    if not self.pending(question, (setting,)):
                        continue
                    selection = dict(raw_source=pair[raw]["view_id"], comparison_source=pair[cmp]["view_id"])
                    packed = host.pack(question["body"], reference, (features[raw]["qry"]["z"], features[cmp]["cmp_qry"]))
                    row = self.answer(packed, question, selection)
                    if raw == cmp == side and not answer_matches(row, base):
                        raise RuntimeError(f"comparison cross replay differs for {question['question_id']}")
                    self.put(setting, question, row | dict(
                        delta=row["margin"] - base["margin"], baseline_margin=base["margin"], own_side=side))

    def menu_followup(self, pair, item, question, z_ref):
        """Rotate option order while preserving the stem, images and answer semantics."""
        host = self.host
        moved = reordered(question)
        posed = dict(moved, question_id=question["question_id"], asked_id=moved["question_id"])
        if self.model == "qwen":
            z_qry = self.features.get("qwen", item["view_id"])["z"].to(host.device)
            ids = self.lm.ids_for(self.lm.template(posed["body"]), [RAW, RAW])
            packed = self.lm.assemble(ids, self.lm.positions(ids, grid(host.device)), [z_ref, z_qry],
                                      prompt=posed["body"])
        else:
            feats = host.pair(*self.ad_pixels(pair, item), taps=())
            self.ledger.add(vision_passes=2, comparison_encodes=1, comparison_aggregates=1)
            packed = host.pack(posed["body"], (feats["ref"]["z"], feats["cmp_ref"]),
                               (feats["qry"]["z"], feats["cmp_qry"]))
        readers = torch.cat([torch.tensor([packed.pred_row], device=host.device), packed.stem_rows, packed.option_rows])
        slots = dict(ref_raw=packed.ref_rows[:RAW], qry_raw=packed.query_rows[:RAW])
        if self.model == "ad":
            slots |= dict(ref_cmp=packed.ref_rows[RAW:], qry_cmp=packed.query_rows[RAW:])
        attention = summarise_attention(self.lm.attention(packed, readers), packed, slots)
        attention |= dict(query_rows=packed.query_rows.cpu())
        self.ledger.add(attention_forwards=1)
        original = self.attention.get(self.model, question["question_id"])
        baseline = self.base(BASE_ARM[self.model], question)
        changed = self.answer(packed, posed, dict(menu=posed["menu"], original_menu=question["menu"]))
        before, after = outcome(question, baseline["answer"]), outcome(posed, changed["answer"])
        semantics = (question["menu"].get(before["parsed"]), posed["menu"].get(after["parsed"]))
        own = select_scores(query_map(original))["cells"]
        current = select_scores(query_map(attention))["cells"]
        self.put("rotate", question, changed | dict(
            original_cells=own, rotated_cells=current, overlap72=len(set(own) & set(current)),
            readout=band_maps(attention), old_correct=before["correct"], new_correct=after["correct"],
            original_semantic=semantics[0], rotated_semantic=semantics[1], changed_semantic=semantics[0] != semantics[1]))

    def mask_followup(self, pair, item, binary, setting, z_ref):
        target, dose, band = setting.split(":")
        lo, hi = map(int, band[1:].split("-"))
        layers = frozenset(range(lo, hi + 1))
        rec = self.attention.get(self.model, binary["question_id"])
        order = attention_order(rec)
        cells = dict(top4=order[:4], top72=order[:72], all576=list(range(RAW)))[dose]
        host = self.host
        if self.model == "ad":
            feats = host.pair(*self.ad_pixels(pair, item), taps=())
            self.ledger.add(vision_passes=2, comparison_encodes=1, comparison_aggregates=1)
            packed = host.pack(binary["body"], (feats["ref"]["z"], feats["cmp_ref"]),
                               (feats["qry"]["z"], feats["cmp_qry"]))
            pred = torch.tensor([packed.pred_row], device=host.device)
            trows = dict(pred=pred, stem=packed.stem_rows, joint=torch.cat([pred, packed.stem_rows]).unique())[target]
            raw, cmp = packed.query_rows[:RAW][cells], packed.query_rows[RAW:]
            base = self.base("ad-paired", binary)
            compare = [("raw", binary, packed, trows, raw, base),
                       ("cmp", binary, packed, trows, cmp, base),
                       ("raw+cmp", binary, packed, trows, torch.cat([raw, cmp]), base)]
        else:
            compare = []
            z_qry = self.features.get("qwen", item["view_id"])["z"].to(host.device)
            for question in self.sample.questions_of(item["view_id"]):
                if question["kind"] == "binary":
                    continue
                ids = self.lm.ids_for(self.lm.template(question["body"]), [RAW, RAW])
                packed = self.lm.assemble(ids, self.lm.positions(ids, grid(host.device)), [z_ref, z_qry],
                                          prompt=question["body"])
                pred = torch.tensor([packed.pred_row], device=host.device)
                original = dict(pred=pred, stem=packed.stem_rows,
                                joint=torch.cat([pred, packed.stem_rows]).unique())[target]
                options = packed.option_rows
                if not len(options):
                    raise RuntimeError(f"choice question lacks option rows: {question['question_id']}")
                base = self.base("qwen", question)
                for name, trows in (("original", original), ("options", options),
                                    ("original+options", torch.cat([original, options]).unique())):
                    compare.append((name, question, packed, trows, packed.query_rows[cells], base))
        for name, question, packed, trows, cols, base in compare:
            followup = f"{setting}:{name}"
            if not self.pending(question, (followup,)):
                continue
            selection = dict(cells=cells, layers=[lo, hi], source_rows=cols.tolist(), target_rows=trows.tolist(),
                             trigger_question_id=binary["question_id"], trigger_setting=setting)
            row = self.answer(packed, question, selection, EdgeBlock(layers, trows, cols))
            if set(self.lm.last_block) != layers:
                raise RuntimeError("follow-up block did not reach the expected layers")
            self.put(followup, question, row | dict(
                delta=row["margin"] - base["margin"], baseline_margin=base["margin"],
                score_delta={name: score - base["scores"][name] for name, score in row["scores"].items()},
                changed=row["answer"]["first_token"] != base["answer"]["first_token"],
                in_forward={str(layer): list(v) for layer, v in self.lm.last_block.items()}))

    def run_followup(self, pairs, specification):
        for pair in pairs:
            if self.task == "d4x":
                if pair["pair_id"] in specification.get("d4_pair_ids", ()):
                    self.comparison_cross(pair)
                continue
            if self.task == "d5x":
                wanted = set(specification.get("d5_question_ids", ()))
                z_ref = None
                for _, item in self.sample.sides(pair):
                    for question in self.sample.questions_of(item["view_id"]):
                        if question["kind"] == "binary" or question["question_id"] not in wanted or not self.pending(question, ("rotate",)):
                            continue
                        if self.model == "qwen" and z_ref is None:
                            z_ref = self.qwen_pair(pair)
                        self.menu_followup(pair, item, question, z_ref)
                self.features.cache.clear()
                continue
            wanted = {(r["question_id"], r["setting"]) for r in specification.get("d6_cases", ())
                      if r["model"] == self.model and r["batch"] == self.batch}
            if any(setting not in D6_SETTINGS or ":none:" in setting or ":random4:" in setting
                   for _, setting in wanted):
                raise ValueError("D6 follow-up must reference an original non-random treated setting")
            z_ref = None
            for _, item in self.sample.sides(pair):
                q = next(q for q in self.sample.questions_of(item["view_id"]) if q["kind"] == "binary")
                for qid, setting in sorted(wanted):
                    if q["question_id"] != qid:
                        continue
                    if self.model == "qwen" and z_ref is None:
                        z_ref = self.qwen_pair(pair)
                    self.mask_followup(pair, item, q, setting, z_ref)
            self.features.cache.clear()

    def run(self, pairs):
        for pair in pairs:
            z_ref = None
            for _, item in self.sample.sides(pair):
                questions = self.sample.questions_of(item["view_id"])
                if self.task != "d5":
                    questions = [q for q in questions if q["kind"] == "binary"]
                settings = {"d4": D4_SETTINGS, "d5": D5_SETTINGS, "d6": D6_SETTINGS}[self.task]
                if not any(self.pending(q, settings) for q in questions):
                    continue
                if self.model == "qwen" and z_ref is None:
                    z_ref = self.qwen_pair(pair)
                begin = time.monotonic()
                if self.task == "d4":
                    self.direction4(pair, item, questions[0])
                elif self.task == "d5":
                    self.direction5(pair, item, questions, z_ref)
                else:
                    self.direction6(pair, item, questions[0], z_ref)
                self.features.cache.clear()
                progress(f"deep:{self.task}:b{self.batch}:{self.model} {item['view_id']} "
                         f"{time.monotonic() - begin:.2f}s", run=self.sample.run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("d4", "d5", "d6", "d4x", "d5x", "d6x"), nargs="+", required=True)
    parser.add_argument("--batch", choices=(1, 2), type=int, nargs="+", required=True)
    parser.add_argument("--model", choices=tuple(BASE_ARM))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--followup", type=Path, help="frozen pair IDs and mask cases for the conditional tests")
    args = parser.parse_args()
    allowed = {"d4": ("ad",), "d5": ("qwen",), "d6": ("qwen", "ad"),
               "d4x": ("ad",), "d5x": ("qwen", "ad"), "d6x": ("qwen", "ad")}
    model = args.model or (allowed[args.task[0]][0] if len(allowed[args.task[0]]) == 1 else None)
    if model is None or any(model not in allowed[task] for task in args.task):
        parser.error("d4 uses AD, d5 uses Qwen, d6 requires --model")
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be a zero-based index below --shards")
    if any(task.endswith("x") for task in args.task) and args.followup is None:
        parser.error("conditional tasks require --followup")
    specification = json.loads(args.followup.read_text()) if args.followup else {}
    sample = Sample()
    host = None
    for batch in args.batch:
        pairs = selected_pairs(sample, batch, args.shard, args.shards)
        if not pairs:
            continue
        for task in args.task:
            ledger = Ledger(f"deep-llm:{task}:b{batch}:{model}", run=sample.run,
                            extra=dict(shard=args.shard, shards=args.shards, manifest_sha256=sample.manifest_sha256))
            with torch.no_grad(), stage(ledger, pairs=len(pairs)):
                if host is None:
                    if model == "ad":
                        from .adcopilot import ADHost
                        host = ADHost()
                    else:
                        from .qwen import QwenHost
                        host = QwenHost()
                runner = Deep(sample, host, model, task, batch, args.shard, args.shards, ledger)
                if task.endswith("x"):
                    runner.run_followup(pairs, specification)
                else:
                    runner.run(pairs)


if __name__ == "__main__":
    main()
