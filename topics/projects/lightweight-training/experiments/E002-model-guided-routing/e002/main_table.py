"""Main table: the 18 readings of every valid image-question, in three single-model GPU jobs.

`--variant r2` asks the small batch's binary questions again against the second normal support R2,
`--variant shift` asks its type and location questions with the menu shifted left by one.
"""
from __future__ import annotations

import argparse
import hashlib
import time

import torch

from . import signals
from .cohort import Sample
from .config import NO, YES, load_pilot
from .features import AD_ARMS, DEPTH, QWEN_ARMS, Attention, Features, attention_cells, summarise_attention
from .images import load, rgb
from .questions import reordered
from .records import Store
from .runlog import Ledger, progress, stage

HW = (24, 24)
RAW, CMP = 576, 100
PARTS = {"qwen": ("qwen", *QWEN_ARMS, "q-attn"), "ad": ("ad-paired", "ad-self"),
         "qwen-ad": (*AD_ARMS, "ad-attn")}
VARIANTS = ("base", "r2", "shift")


def nested_arms(part: str, variant: str) -> tuple:
    """Arms a small-batch variant asks. The frozen config names five for the R2 support and four for the shifted menu."""
    nested = load_pilot()["nested"]
    wanted = nested["alternate_support_binary"] if variant == "r2" else nested["reorder_choice"]
    chosen = tuple(arm for arm in PARTS[part] if arm in wanted)
    if not chosen:
        raise ValueError(f"{part} has none of the arms of the {variant} variant")
    return chosen


LETTER_TOKENS = {letter: i for i, letter in enumerate("ABCDEFGHI", start=32)}


def candidates(question) -> list[int]:
    return [YES, NO] if question["kind"] == "binary" else [LETTER_TOKENS[letter] for letter in question["options"]]


def asked_questions(sample: Sample, item: dict, variant: str) -> list[dict]:
    """Questions of one item as asked under `variant`. A shifted question keeps its base id and reports the shifted one."""
    questions = sample.questions_of(item["view_id"])
    if variant == "base":
        return questions
    kinds = ("binary",) if variant == "r2" else ("type", "location")
    questions = [question for question in questions if question["kind"] in kinds]
    if variant == "shift":
        questions = [dict(moved, question_id=question["question_id"], asked_id=moved["question_id"])
                     for question, moved in ((question, reordered(question)) for question in questions)]
    return questions


def answer_record(lm, packed, question: dict, selection: dict, variant: str, support: str, block=None) -> dict:
    begin = time.time()
    cands = candidates(question)
    answer = lm.answer(packed, question["max_new_tokens"], candidates=cands, block=block)
    torch.cuda.synchronize()
    names = ["Yes", "No"] if question["kind"] == "binary" else list(question["options"])
    scores = {name: float(value) for name, value in zip(names, answer.scores)}
    ranked = sorted(scores.values(), reverse=True)
    first = int(packed.pos.max()) + 1
    text = packed.embeds.size(1) - packed.ref_rows.numel() - packed.query_rows.numel()
    return {key: question[key] for key in ("question_id", "view_id", "pair_id", "product", "camera", "role", "kind",
                                           "small_batch", "defect_code", "area_bin", "truth_letter", "truth_semantic")} | dict(
        asked_id=question.get("asked_id", question["question_id"]),
        body_sha256=hashlib.sha256(question["body"].encode()).hexdigest(),
        variant=variant, test="main", support=support, selection=selection,
        input=dict(rows_ref=int(packed.ref_rows.numel()), rows_query=int(packed.query_rows.numel()),
                   length=int(packed.embeds.size(1)), text_tokens=int(text),
                   stem_tokens=int(packed.stem_rows.numel()), option_tokens=int(packed.option_rows.numel()),
                   query_index="all" if packed.index[1].numel() >= RAW else packed.index[1].tolist()),
        answer=dict(ids=answer.ids, text=lm.tok.decode(answer.ids, skip_special_tokens=True), stop=answer.stop,
                    steps=answer.steps, first_token=answer.first_token, library_token=answer.library_token,
                    bf16_tie=answer.bf16_tie, top=answer.top, first_in_candidates=answer.first_token in cands,
                    decode_first=answer.decode_positions[0][0] if answer.decode_positions else None,
                    decode_ok=all(step == [first + i] * 3 for i, step in enumerate(answer.decode_positions))),
        scores=scores, margin=scores["Yes"] - scores["No"] if question["kind"] == "binary" else ranked[0] - ranked[1],
        seconds=round(time.time() - begin, 4))


class Runner:
    """One model and one variant. Identical packed inputs inside a question are answered once and reused."""

    def __init__(self, host, sample: Sample, part: str, variant: str, ledger: Ledger):
        self.host, self.lm, self.sample, self.part, self.variant = host, host.lm, sample, part, variant
        self.support = "R2" if variant == "r2" else "R1"
        self.store = Store(sample.run / "answers" / "main.jsonl")
        self.features = Features(sample.run, self.support)
        self.attention = Attention(sample.run)
        self.ledger = ledger
        self.forwards = self.written = 0

    def key(self, arm: str, question: dict) -> tuple:
        return arm, self.variant, question["question_id"]

    def has(self, arm: str, question: dict) -> bool:
        return self.store.has(*self.key(arm, question))

    def put(self, arm: str, question: dict, record: dict) -> None:
        record |= dict(arm=arm)
        self.store.put(self.key(arm, question), record)
        self.written += 1
        self.ledger.add(answers=1)

    def answer(self, arm, question, ids, pos, rows, index, selection, reuse: dict | None = None, ranked=None):
        if self.has(arm, question):
            return None
        if ranked is not None and (min(ranked) < 0 or max(ranked) >= RAW):
            raise ValueError(f"{arm} ranks something other than raw cells")
        shape = (None if index[0] is None else tuple(index[0].tolist()), None if index[1] is None else tuple(index[1].tolist()))
        if reuse is not None and shape in reuse:
            original = reuse[shape]
            self.put(arm, question, dict(original, selection=selection, reused_from=original["arm"], seconds=0.0))
            return None
        packed = self.lm.assemble(ids, pos, rows, index, prompt=question["body"])
        record = answer_record(self.lm, packed, question, selection, self.variant, self.support)
        if reuse is not None:
            reuse[shape] = record
        self.forwards += 1
        self.put(arm, question, record)

    def read_attention(self, question, packed, slots: dict) -> dict:
        rows = torch.cat([torch.tensor([packed.pred_row], device=self.lm.device), packed.stem_rows, packed.option_rows])
        probs = self.lm.attention(packed, rows)
        self.forwards += 1
        record = summarise_attention(probs, packed, slots)
        record.update(question_id=question["question_id"], kind=question["kind"], role=question["role"],
                      query_rows=packed.query_rows.cpu(), ref_rows=packed.ref_rows.cpu(), pred_row=packed.pred_row)
        self.attention.put(self.part, question["question_id"], record, self.variant)
        return record

    def stock_check(self, packed, stock_inputs) -> dict:
        mine, stock = self.lm.first_logits(packed).float(), self.host.stock_first_logits(stock_inputs).float()
        self.forwards += 2
        return dict(stock_max_abs_diff=float((mine - stock).abs().max()), stock_bitwise=bool(torch.equal(mine, stock)))


def grid(device) -> torch.Tensor:
    return torch.tensor([[1, 48, 48]] * 2, device=device)


@torch.no_grad()
def support_rows(host, sample: Sample, view_id: str) -> torch.Tensor:
    """Merger rows of a normal support image: one vision pass, equal to what the extract stage saw."""
    return host.features(*load(sample.support_image(view_id), host.device))["z"]


def run_qwen(sample: Sample, part: str, variant: str, pairs: list[dict], ledger: Ledger) -> None:
    from .qwen import QwenHost
    host = QwenHost()
    runner = Runner(host, sample, part, variant, ledger)
    arms, r = (PARTS[part] if variant == "base" else nested_arms(part, variant)), runner
    for pair in pairs:
        support = pair["support"][r.support]
        pooled = None
        for _, item in sample.sides(pair):
            z_qry = r.features.get("qwen", item["view_id"])["z"].to(host.device)
            questions = [question for question in asked_questions(sample, item, variant)
                         if not all(r.has(arm, question) for arm in arms)]
            if not questions:
                continue
            if pooled is None:
                z_ref = support_rows(host, sample, support)
                pooled, anchors = signals.pool_reference(z_ref, HW)
                r.forwards += 1
            for question in questions:
                ids = host.lm.ids_for(host.lm.template(question["body"]), [RAW, RAW])
                pos = host.lm.positions(ids, grid(host.device))
                reuse: dict = {}
                pooled_ref = dict(ref_mode="pool16", support=r.support, ref_anchors=anchors.tolist())
                if "qwen" in arms and not r.has("qwen", question):
                    packed = host.lm.assemble(ids, pos, [z_ref, z_qry], prompt=question["body"])
                    record = answer_record(host.lm, packed, question, dict(ref_mode="full", query_mode="full", support=r.support),
                                           variant, r.support)
                    images = [rgb(sample.support_image(support)), rgb(sample.data / item["image"])]
                    stock = host.stock_inputs(*images, question["body"])
                    runner.forwards += 1
                    record |= dict(checks=runner.stock_check(packed, stock),
                                   generate=library_generate(host, stock, question) if question["small_batch"] else None)
                    runner.read_attention(question, packed, dict(ref_raw=packed.ref_rows, qry_raw=packed.query_rows))
                    runner.put("qwen", question, record)
                    reuse[None, None] = record
                if "full-576" in arms:
                    runner.answer("full-576", question, ids, pos, [pooled, z_qry], [anchors, None],
                                  dict(pooled_ref, query_mode="full"), reuse)
                for arm in (a for a in arms if a == "div" or a in DEPTH):
                    cells = r.features.select(item["view_id"], arm)
                    index = torch.tensor(cells["cells"], device=host.device)
                    selection = dict(pooled_ref, query_mode="cells", query_cells=cells["cells"],
                                     **{k: v for k, v in cells.items() if k != "cells"})
                    runner.answer(arm, question, ids, pos, [pooled, z_qry.index_select(0, index)], [anchors, index], selection, reuse)
                for arm in (a for a in arms if a.endswith("-attn")):
                    source = "qwen" if arm == "q-attn" else "ad"
                    if not runner.attention.has(source, question["question_id"], variant):
                        raise ValueError(f"{arm} needs the attention record of the {source} full arm for {question['question_id']}")
                    record = runner.attention.get(source, question["question_id"], variant)
                    cells = attention_cells(record)
                    index = torch.tensor(cells["cells"], device=host.device)
                    selection = dict(pooled_ref, query_mode="cells", signal=arm, source=source, layers=cells["layers"],
                                     cut=cells["cut"], gap=cells["gap"], tied=cells["tied"], order=cells["order"],
                                     query_cells=cells["cells"])
                    runner.answer(arm, question, ids, pos, [pooled, z_qry.index_select(0, index)], [anchors, index], selection,
                                  reuse, ranked=cells["order"])
                runner.ledger.add(questions=1)
            progress(f"main:{part}:{variant} {item['view_id'][:40]} done ({runner.forwards} forwards so far)")
    ledger.notes(forwards=runner.forwards, variant=variant)


@torch.no_grad()
def library_generate(host, stock_inputs, question) -> dict:
    """The library's own greedy generation over the two full images: the reference for every generated token."""
    out = host.model.generate(**stock_inputs, max_new_tokens=question["max_new_tokens"], do_sample=False,
                              repetition_penalty=1.0, num_beams=1, temperature=None, top_p=None, top_k=None)
    return dict(ids=out[0, stock_inputs["input_ids"].shape[1]:].tolist())


def run_ad(sample: Sample, variant: str, pairs: list[dict], ledger: Ledger) -> None:
    from .adcopilot import ADHost
    host = ADHost()
    runner = Runner(host, sample, "ad", variant, ledger)
    arms = PARTS["ad"] if variant == "base" else nested_arms("ad", variant)
    r = runner
    for pair in pairs:
        support = pair["support"][r.support]
        ref = load(sample.support_image(support), host.device)
        for _, item in sample.sides(pair):
            questions = asked_questions(sample, item, variant)
            if all(r.has(arm, question) for question in questions for arm in arms):
                continue
            qry = load(sample.data / item["image"], host.device)
            feats = host.pair(ref[0], qry[0])
            self_rows = host.self_compare(feats["qry"]["pre"])["rows"][1]
            reference = (feats["ref"]["z"], feats["cmp_ref"])
            for question in questions:
                paired = host.pack(question["body"], reference, (feats["qry"]["z"], feats["cmp_qry"]))
                slots = dict(ref_raw=paired.ref_rows[:RAW], ref_cmp=paired.ref_rows[RAW:],
                             qry_raw=paired.query_rows[:RAW], qry_cmp=paired.query_rows[RAW:])
                if not r.has("ad-paired", question):
                    record = answer_record(host.lm, paired, question, dict(ref_mode="full", query_mode="full", support=r.support,
                                                                           comparison="paired"), variant, r.support)
                    runner.forwards += 1
                    stock = host.stock_inputs(question["body"], ref[0], qry[0])
                    record |= dict(checks=runner.stock_check(paired, stock),
                                   generate=library_generate(host, stock, question) if question["small_batch"] else None)
                    runner.read_attention(question, paired, slots)
                    runner.put("ad-paired", question, record)
                if "ad-self" in arms and not r.has("ad-self", question):
                    alone = host.pack(question["body"], reference, (feats["qry"]["z"], self_rows))
                    record = answer_record(host.lm, alone, question, dict(ref_mode="full", query_mode="full", support=r.support,
                                                                          comparison="self"), variant, r.support)
                    changed = (alone.embeds[0, alone.query_rows] != paired.embeds[0, paired.query_rows]).any(-1)
                    runner.forwards += 1
                    record |= dict(checks=dict(changed_query_rows=int(changed.sum()), changed_rows_are_compare=bool(changed[RAW:].all() and not changed[:RAW].any())))
                    runner.put("ad-self", question, record)
                runner.ledger.add(questions=1)
            progress(f"main:ad:{variant} {item['view_id'][:40]} done ({runner.forwards} forwards so far)")
    ledger.notes(forwards=runner.forwards, variant=variant)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=tuple(PARTS), required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="base")
    parser.add_argument("--small", action="store_true", help="only the fixed small batch (the other variants always are)")
    args = parser.parse_args()
    sample = Sample()
    pairs = sample.pairs if args.variant == "base" and not args.small else sample.small_pairs()
    ledger = Ledger(f"main:{args.part}" + ("" if args.variant == "base" else f":{args.variant}"), run=sample.run)
    with torch.no_grad(), stage(ledger, questions=0, pairs=len(pairs), variant=args.variant, part=args.part):
        if args.part == "ad":
            run_ad(sample, args.variant, pairs, ledger)
        else:
            run_qwen(sample, args.part, args.variant, pairs, ledger)


if __name__ == "__main__":
    main()
