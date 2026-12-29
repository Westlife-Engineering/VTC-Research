"""Small-batch interventions of directions 2, 4, 6 and 7: one model per job, every record resumable.

Records go to answers/nested-<model>.jsonl under the key (test, setting, question or pair id).
Direction 4 needs AD-Copilot; the four-group swap of direction 7 needs native Qwen.
"""
from __future__ import annotations

import argparse
import math
import time

import torch
from torch.nn import functional as F

from . import signals
from .cohort import Sample
from .config import NO, YES
from .features import Attention, Features, RAW, attention_order
from .images import load
from .lm import EdgeBlock
from .main_table import answer_record, grid, support_rows
from .propagation import summarise, swap_measure
from .records import Store
from .runlog import Ledger, progress, stage
from .vision import CELLS

DOSES = (0, 4, 16, 72, 288, 576)
RANDOM_DOSES = (4, 16, 72, 288)
BLOCK_LAYERS = tuple(range(15, 22))
ALL_LAYERS = tuple(range(1, 29))
SETS = ("top4", "next4", "top72", "all576", "random4")
TARGETS = ("pred", "stem", "joint")
SWAPS = ("base70", "A+V", "U+B", "A+B", "U+V")
HW = (24, 24)


def binary(sample: Sample) -> list[tuple]:
    """The small batch's binary questions as (pair, item, question): at most eight."""
    return [(pair, item, question) for pair in sample.small_pairs() for _, item in sample.sides(pair)
            for question in sample.questions_of(item["view_id"]) if question["kind"] == "binary"]


def _ranks(values: list[float]) -> list[float]:
    """Average rank of every value: tied values share the mean of their positions."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        for index in order[start:stop]:
            ranks[index] = (start + stop - 1) / 2
        start = stop
    return ranks


def compare_orders(a: list[float], b: list[float], ks=(4, 72)) -> dict:
    """Spearman correlation of two per-cell scores and the size of their top-k overlaps."""
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    var = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    top = lambda values, k: set(sorted(range(len(values)), key=lambda i: (-values[i], i))[:k])
    return dict(spearman=None if var == 0 else round(cov / var, 6),
                overlap={str(k): len(top(a, k) & top(b, k)) for k in ks})


class Nested:
    def __init__(self, host, model: str, sample: Sample):
        self.host, self.model, self.sample, self.lm = host, model, sample, host.lm
        self.store = Store(sample.run / "answers" / f"nested-{model}.jsonl")
        self.features = Features(sample.run)
        self.attention = Attention(sample.run)
        self.main = [row for row in Store(sample.run / "answers" / "main.jsonl").all() if row.get("variant") == "base"]
        self.stored = {tuple(row["key"]): row for row in self.store.all()}
        self.ledger = None

    def has(self, test, setting, key) -> bool:
        return self.store.has(test, setting, key)

    def put(self, test, setting, key, record: dict) -> None:
        self.store.put((test, setting, key), dict(record, arm=test, setting=setting, test=test, variant="small"))
        self.ledger.add(records=1)

    def base(self, arm: str, question_id: str) -> dict:
        rows = [row for row in self.main if row["arm"] == arm and row["question_id"] == question_id]
        if len(rows) != 1:
            raise ValueError(f"need one base record for {arm} on {question_id}, found {len(rows)}")
        return rows[0]

    def reading(self, packed, question, selection: dict, block: EdgeBlock | None = None) -> dict:
        record = answer_record(self.lm, packed, question, selection, "small", "R1", block=block)
        self.ledger.add(forwards=1)
        return record

    def full(self, pair, item, question, feats=None):
        """Packed input of the un-intervened full arm: `qwen`, or `ad-paired` from `ADHost.pair` features."""
        if self.model == "qwen":
            z_ref = support_rows(self.host, self.sample, pair["support"]["R1"])
            self.ledger.add(vision_passes=1)
            z_qry = self.features.get("qwen", item["view_id"])["z"].to(self.host.device)
            ids = self.lm.ids_for(self.lm.template(question["body"]), [CELLS, CELLS])
            return self.lm.assemble(ids, self.lm.positions(ids, grid(self.host.device)), [z_ref, z_qry], prompt=question["body"])
        if feats is None:
            ref, qry = (load(path, self.host.device)[0] for path in
                        (self.sample.support_image(pair["support"]["R1"]), self.sample.data / item["image"]))
            feats = self.host.pair(ref, qry)
            self.ledger.add(vision_passes=2)
        return self.host.pack(question["body"], (feats["ref"]["z"], feats["cmp_ref"]), (feats["qry"]["z"], feats["cmp_qry"]))

    # ---- direction 2: one cell exchanged between the two items before the last ViT block
    def direction2(self) -> None:
        for pair in self.sample.small_pairs():
            normal, visible = self.sample.items[pair["normal"]["view_id"]], self.sample.items[pair["visible"]["view_id"]]
            top = self.features.select(visible["view_id"], "q16-global")["order"][0]
            others = dict(global_top=top, random=signals.random_control(visible["view_id"], "d2", CELLS, {top}, 1)[0])
            todo = [name for name in others if not self.has("d2-swap", name, pair["pair_id"])]
            if not todo:
                continue
            pixels = [load(self.sample.data / item["image"], self.host.device)[0] for item in (normal, visible)]
            for name in todo:
                begin = time.time()
                cell = others[name]
                result = swap_measure(self.host.vi, pixels[0], pixels[1], cell)
                replay = swap_measure(self.host.vi, pixels[0], pixels[1], cell, identity=True)
                summary = summarise(result, cell)
                record = dict(summary, normal=summary.pop("a"), visible=summary.pop("b")) | dict(
                    normal_view=normal["view_id"], visible_view=visible["view_id"], product=pair["product"],
                    cell_choice="native Global top cell of the visible item" if name == "global_top" else "random control",
                    global_top=top, identity_exact=bool(replay["replay_exact"]),
                    output_over_input={side: (float(result[side][cell] / result["input_change"]) if result["input_change"] > 0 else None)
                                       for side in ("a", "b")},
                    a=result["a"].tolist(), b=result["b"].tolist(), seconds=round(time.time() - begin, 4))
                self.ledger.add(swap_measures=2, vit_block_forwards=2 * (2 * 31 + 4))
                self.put("d2-swap", name, pair["pair_id"], record)
                progress(f"nested:{self.model}:d2 {pair['pair_id'][:12]} {name} cell {cell} "
                         f"normal {record['normal']['swapped']:.4g} visible {record['visible']['swapped']:.4g}")

    # ---- direction 4: pre-aggregation features of the query replaced between the paired and the self comparison
    def direction4(self) -> None:
        host = self.host
        for pair in self.sample.small_pairs():
            ref = load(self.sample.support_image(pair["support"]["R1"]), host.device)
            for _, item in self.sample.sides(pair):
                questions = [question for _, i, question in binary(self.sample) if i["view_id"] == item["view_id"]]
                wanted = [f"{d}:{s}" for d in ("p2s", "s2p") for s in (*[f"top{k}" for k in DOSES], *[f"random{k}" for k in RANDOM_DOSES])]
                if all(self.has("d4-replace", s, q["question_id"]) for q in questions for s in wanted):
                    continue
                qry = load(self.sample.data / item["image"], host.device)
                feats, compare = host.vision(torch.cat([ref[0], qry[0]]), 2)
                paired = host.compare([feats[0]["pre"], feats[1]["pre"]])
                alone = host.self_compare(feats[1]["pre"])
                checks = dict(decomposition_exact=bool(torch.equal(paired["rows"], compare)),
                              reaggregation_exact=bool(torch.equal(host.aggregate(paired["encoded"]), compare)))
                rank = signals.compare_signal(paired["encoded"][1], alone["encoded"][1], host.inverse)
                order = signals.topk_stable(rank, CELLS)
                width = 1 - F.cosine_similarity(compare[1].float(), alone["rows"][1].float(), dim=-1)
                starts = dict(p2s=(paired["encoded"], alone["encoded"], compare[1], alone["rows"][1], "ad-paired", "ad-self"),
                              s2p=(alone["encoded"], paired["encoded"], alone["rows"][1], compare[1], "ad-self", "ad-paired"))
                reference = (feats[0]["z"], compare[0])
                for question in questions:
                    qid = question["question_id"]
                    for name, (start, donor, start_rows, end_rows, start_arm, end_arm) in starts.items():
                        cells_for = {f"top{k}": order[:k] for k in DOSES}
                        cells_for.update({f"random{k}": signals.random_control(item["view_id"], f"d4-{name}", CELLS, order[:k], k)
                                          for k in RANDOM_DOSES})
                        for setting, cells in cells_for.items():
                            if self.has("d4-replace", f"{name}:{setting}", qid):
                                continue
                            mixed = start.clone()
                            where = (4 * host.inverse[cells][:, None] + torch.arange(4, device=host.device)).flatten()
                            mixed[1].index_copy_(0, where, donor[1].index_select(0, where))
                            rows = host.aggregate(mixed)[1]
                            changed = (rows != start_rows).any(-1)
                            distance = 1 - F.cosine_similarity(rows.float(), start_rows.float(), dim=-1)
                            packed = host.pack(question["body"], reference, (feats[1]["z"], rows))
                            record = self.reading(packed, question, dict(direction=name, cells=list(cells), top_cells=order[:4]))
                            record |= dict(n_cells=len(cells), direction=name)
                            begin = self.base(start_arm, qid)
                            record |= dict(
                                rows=dict(changed=int(changed.sum()), cos_mean=float(distance.mean()), cos_max=float(distance.max())),
                                endpoint=dict(rows_exact=bool(torch.equal(rows, end_rows)),
                                              margin=float(self.base(end_arm, qid)["scores"]["Yes"] - self.base(end_arm, qid)["scores"]["No"])),
                                delta=round(record["margin"] - float(begin["scores"]["Yes"] - begin["scores"]["No"]), 6),
                                distinguishable=bool(changed.any()), checks=checks,
                                endpoint_width=dict(rows_cos_mean=float(width.mean()), rows_cos_max=float(width.max())))
                            self.put("d4-replace", f"{name}:{setting}", qid, record)
                    progress(f"nested:{self.model}:d4 {item['view_id'][:40]} done")

    # ---- direction 6: direct reads of the prediction row and the stem to chosen query cells cut at layers 15-21
    def direction6(self) -> None:
        arm = "qwen" if self.model == "qwen" else "ad-paired"
        for pair, item, question in binary(self.sample):
            qid = question["question_id"]
            settings = [f"{t}:{s}:L15-21" for t in TARGETS for s in SETS] + ["pred:top4:L1-28", "pred:none:L15-21"]
            if all(self.has("d6-block", s, qid) for s in settings):
                continue
            if not self.attention.has(self.model, qid):
                raise ValueError(f"direction 6 needs the base attention record of {qid}")
            packed = self.full(pair, item, question)
            record = self.attention.get(self.model, qid)
            rows = packed.query_rows[:RAW]
            if not torch.equal(record["query_rows"][:RAW], rows.cpu()):
                raise ValueError("attention record and packed input disagree about the raw query rows")
            order = attention_order(record)
            sets = dict(top4=order[:4], next4=order[4:8], top72=order[:72], all576=list(range(CELLS)),
                        random4=signals.random_control(item["view_id"], "d6", CELLS, order[:4], 4))
            pred_row = torch.tensor([packed.pred_row], device=self.host.device)
            targets = dict(pred=pred_row, stem=packed.stem_rows, joint=torch.cat([pred_row, packed.stem_rows]))
            first = self.base(arm, qid)
            start = float(first["scores"]["Yes"] - first["scores"]["No"])
            n_stem = len(packed.stem_rows)
            for target, trows in targets.items():
                for name, cells in sets.items():
                    for layers in ((BLOCK_LAYERS, ALL_LAYERS) if (target, name) == ("pred", "top4") else (BLOCK_LAYERS,)):
                        setting = f"{target}:{name}:L{layers[0]}-{layers[-1]}"
                        if self.has("d6-block", setting, qid):
                            continue
                        cols = rows[cells]
                        own = record["pred"] if target == "pred" else record["stem"] * n_stem
                        if target == "joint":
                            own = own + record["pred"]
                        mass = {str(layer): round(float(own[layer - 1, cols.cpu()].sum()), 8) for layer in layers}
                        block = EdgeBlock(frozenset(layers), trows.to(self.host.device), cols)
                        reading = self.reading(packed, question, dict(target=target, cells=list(cells), layers=[layers[0], layers[-1]]), block)
                        if set(self.lm.last_block) != set(layers):
                            raise RuntimeError("the block did not reach every named layer")
                        reading |= dict(delta=round(reading["margin"] - start, 6), blocked_mass=mass,
                                        blocked_total=round(sum(mass.values()), 8), n_edges=len(trows) * len(cells) * len(layers),
                                        in_forward={str(layer): [round(v[0], 8), round(v[1], 6)] for layer, v in self.lm.last_block.items()},
                                        changed=reading["answer"]["first_token"] != first["answer"]["first_token"])
                        self.put("d6-block", setting, qid, reading)
            if not self.has("d6-block", "pred:none:L15-21", qid):
                empty = torch.zeros(0, dtype=torch.long, device=self.host.device)
                reading = self.reading(packed, question, dict(target="pred", cells=[], layers=[BLOCK_LAYERS[0], BLOCK_LAYERS[-1]]),
                                       EdgeBlock(frozenset(BLOCK_LAYERS), pred_row, empty))
                reading |= dict(delta=round(reading["margin"] - start, 6), blocked_mass={}, blocked_total=0.0, n_edges=0,
                                changed=reading["answer"]["first_token"] != first["answer"]["first_token"])
                self.put("d6-block", "pred:none:L15-21", qid, reading)
            progress(f"nested:{self.model}:d6 {item['view_id'][:40]} done")

    # ---- direction 7: gradient times activation, and the four-group exchange
    def direction7(self, repeat_first: bool = True) -> None:
        arm = "qwen" if self.model == "qwen" else "ad-paired"
        first_seen = False
        for pair, item, question in binary(self.sample):
            qid = question["question_id"]
            if self.has("d7-gradxact", "own-top", qid):
                if self.model == "qwen":
                    self.four_group(item, question)
                continue
            if not self.attention.has(self.model, qid):
                raise ValueError(f"direction 7 needs the base attention record of {qid}")
            base = self.base(arm, qid)
            packed = self.full(pair, item, question)
            target = YES if base["scores"]["Yes"] >= base["scores"]["No"] else NO
            torch.cuda.synchronize()
            begin = time.time()
            scores, value = self.lm.grad_x_act(packed, target, mode="checkpoint", candidates=[YES, NO])
            torch.cuda.synchronize()
            seconds, peak = time.time() - begin, torch.cuda.max_memory_allocated() / 2**20
            self.ledger.add(backwards=1)
            rows = packed.query_rows[:RAW]
            watched = self.attention.get(self.model, qid)["pred"][7:21].float().mean(0)
            norms = packed.embeds[0, rows].float().norm(dim=-1)
            attention = watched.index_select(0, rows.cpu())
            grad, norm, attn = scores[:RAW].tolist(), norms.tolist(), attention.tolist()
            size = [abs(x) for x in grad]
            rest = packed.query_rows[RAW:]
            compare = dict(gradxact=scores[RAW:].tolist(), norm=packed.embeds[0, rest].float().norm(dim=-1).tolist(),
                           attention=watched.index_select(0, rest.cpu()).tolist()) if rest.numel() else None
            record = dict(target="Yes" if target == YES else "No", target_logprob=float(value),
                          target_matches_answer=abs(float(value) - base["scores"]["Yes" if target == YES else "No"]) < 1e-5,
                          gradxact=grad, norm=norm, attention=attn, comparison_rows=compare,
                          comparisons=dict(gradxact_vs_attention=compare_orders(size, attn),
                                           gradxact_vs_norm=compare_orders(size, norm), attention_vs_norm=compare_orders(attn, norm)),
                          seconds=round(seconds, 4), peak_alloc_mib=round(peak))
            if repeat_first and not first_seen:
                first_seen = True
                again, _ = self.lm.grad_x_act(packed, target, mode="checkpoint", candidates=[YES, NO])
                self.ledger.add(backwards=1)
                record["repeat"] = compare_orders(size, [abs(x) for x in again[:RAW].tolist()])
            self.put("d7-gradxact", "own-top", qid, record)
            del packed
            torch.cuda.empty_cache()
            if self.model == "qwen":
                self.four_group(item, question)
            progress(f"nested:{self.model}:d7 {item['view_id'][:40]} done")

    def four_group(self, item, question) -> None:
        """Native Qwen over the pooled reference: Global against the AD pre-aggregation comparison selection, exchanged cell by cell."""
        qid, view = question["question_id"], item["view_id"]
        if all(self.has("d7-swap", s, qid) for s in (*SWAPS, "summary")):
            return
        plan = self.four_group_plan(view)
        if "missing" in plan:
            for setting in (*SWAPS, "summary"):
                if not self.has("d7-swap", setting, qid):
                    self.put("d7-swap", setting, qid, dict(question_id=qid, view_id=view, pair_id=item["pair_id"], product=item["product"],
                                                           role=item["role"], truth_letter=question["truth_letter"], kind="binary",
                                                           missing=plan["missing"], plan=plan))
            return
        support = next(pair for pair in self.sample.small_pairs() if pair["pair_id"] == item["pair_id"])["support"]["R1"]
        z_ref = support_rows(self.host, self.sample, support)
        z_qry = self.features.get("qwen", view)["z"].to(self.host.device)
        pooled, anchors = signals.pool_reference(z_ref, HW)
        ids = self.lm.ids_for(self.lm.template(question["body"]), [CELLS, CELLS])
        pos = self.lm.positions(ids, grid(self.host.device))
        reference = {a: float(self.base(a, qid)["scores"]["Yes"] - self.base(a, qid)["scores"]["No"])
                     for a in ("q16-global", "ad-compare", "full-576")}
        added = dict(base70=[], **{"A+V": [plan["A"], plan["V"]], "U+B": [plan["U"], plan["B"]],
                                   "A+B": [plan["A"], plan["B"]], "U+V": [plan["U"], plan["V"]]})
        margins = {}
        for setting, cells in added.items():
            if self.has("d7-swap", setting, qid):
                margins[setting] = self.stored["d7-swap", setting, qid]["margin"]
                continue
            chosen = sorted(plan["base70"] + cells)
            index = torch.tensor(chosen, device=self.host.device)
            packed = self.lm.assemble(ids, pos, [pooled, z_qry.index_select(0, index)], [anchors, index], prompt=question["body"])
            record = self.reading(packed, question, dict(cells=chosen, added=cells, plan=plan))
            margins[setting] = record["margin"]
            self.put("d7-swap", setting, qid, record)
        summary = dict(margins=margins, reference=reference,
                       interaction=round(margins["A+B"] - margins["U+B"] - margins["A+V"] + margins["U+V"], 6),
                       effects={name: round(margins[name] - margins["base70"], 6) for name in ("A+V", "U+B", "A+B", "U+V")}
                       | dict(remove_A_and_lowest=round(margins["base70"] - reference["q16-global"], 6)))
        self.put("d7-swap", "summary", qid, dict(question_id=qid, view_id=view, role=item["role"], plan=plan, **summary))

    def four_group_plan(self, view: str) -> dict:
        native, adapted = self.features.select(view, "q16-global"), self.features.select(view, "ad-compare")
        inside_native, inside_adapted = set(native["cells"]), set(adapted["cells"])
        A = next((c for c in native["order"] if c not in inside_adapted), None)
        B = next((c for c in adapted["order"] if c not in inside_native), None)
        if A is None or B is None:
            return dict(missing="A" if A is None else "B", common=len(inside_native & inside_adapted))
        dev = [float(value) for value in self.features.scores(view, "q16-global")]
        percent = [0.0] * CELLS
        for position, cell in enumerate(sorted(range(CELLS), key=dev.__getitem__)):
            percent[cell] = round(position / (CELLS - 1), 4)
        first = native["order"][0]
        distance = lambda c: math.hypot(c // HW[1] - first // HW[1], c % HW[1] - first % HW[1]) / math.hypot(HW[0] - 1, HW[1] - 1)
        outside = inside_native | inside_adapted

        def match(target, used):
            return min((c for c in range(CELLS) if c not in outside | used),
                       key=lambda c: (abs(percent[c] - percent[target]) + abs(distance(c) - distance(target)), c))

        def error(cell, target):
            return dict(percent=percent[cell], distance=round(distance(cell), 6), target_percent=percent[target],
                        target_distance=round(distance(target), 6),
                        objective=round(abs(percent[cell] - percent[target]) + abs(distance(cell) - distance(target)), 6))

        U = match(A, set())
        V = match(B, {U})
        dropped = next(c for c in reversed(native["order"]) if c != A)
        base70 = sorted(c for c in native["order"] if c not in (A, dropped))
        if len(base70) != 70 or len({A, B, U, V}) != 4:
            raise RuntimeError("the four-group plan is degenerate")
        return dict(A=A, B=B, U=U, V=V, dropped=dropped, base70=base70,
                    common=len(inside_native & inside_adapted),
                    ranks=dict(A_in_global=native["order"].index(A) + 1, B_in_ad_compare=adapted["order"].index(B) + 1),
                    match=dict(U=error(U, A), V=error(V, B)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "ad"), required=True)
    parser.add_argument("--directions", type=int, nargs="+", choices=tuple((2, 4, 6, 7)), default=[2, 4, 6, 7])
    args = parser.parse_args()
    sample = Sample()
    if args.model == "qwen":
        from .qwen import QwenHost
        host = QwenHost()
    else:
        from .adcopilot import ADHost
        host = ADHost()
    nested = Nested(host, args.model, sample)
    with torch.no_grad():
        for direction in args.directions:
            if direction == 4 and args.model != "ad":
                continue
            nested.ledger = Ledger(f"nested:{args.model}:d{direction}", run=sample.run)
            with stage(nested.ledger):
                getattr(nested, f"direction{direction}")()
            progress(f"nested:{args.model}:d{direction} done")


if __name__ == "__main__":
    main()
