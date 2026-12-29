"""Targeted E002 checks for a recurring direction 1, 2, 3 or 7 result."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from . import signals, vision
from .deep_vit import DeepSample, DeepViT, HW, LAYERS
from .features import RAW, TAPS, Features
from .images import load
from .main_table import grid, support_rows
from .nested import binary
from .runlog import Ledger, progress, stage, write_json

MODES = ("d1-neighbors", "d2-outside", "d3-fixed-readout", "d7-substitute")


@torch.no_grad()
def replays(tower, support, items, cell, block):
    """Replay post-block changes outside the selected window, or inside it as a control."""
    grid_thw = torch.tensor(vision.GRID * 2, device=support.device)
    prepared = [vision.prefix(tower, torch.cat([support, query]), grid_thw) for query in items]
    hidden = [vision.blocks(tower, value, 0, block - 1, cu, win, pos) for value, pos, cu, win, _ in prepared]
    window = prepared[0][-1]
    if not torch.equal(window, prepared[1][-1]):
        raise ValueError("mismatching pair order in outside replay")
    inverse = vision.inverse(window).to(support.device)
    inside = set(vision.window_cells(cell)) | {cell}
    outer = sorted(set(range(RAW)) - inside)
    unit = torch.arange(4, device=support.device)
    rows = lambda cells: (4 * inverse[torch.tensor(cells, device=support.device) + RAW, None] + unit).flatten()
    center_rows = rows([cell])
    inside_rows, outside_rows = rows(sorted(inside)), rows(outer)
    replayed = []
    for side, (_, pos, cu, win, _) in enumerate(prepared):
        before = hidden[side]
        original = vision.blocks(tower, before, block - 1, block, cu, win, pos)
        mixed = before.clone()
        mixed[center_rows] = hidden[1 - side][center_rows]
        swapped = vision.blocks(tower, mixed, block - 1, block, cu, win, pos)
        swaps = {"identity": original, "full": swapped}
        for name, where in (("outside", outside_rows), ("inside", inside_rows)):
            end = original.clone()
            end[where] = swapped[where]
            swaps[name] = end
        if (not torch.equal(swaps["outside"][inside_rows], original[inside_rows])
                or not torch.equal(swaps["inside"][outside_rows], original[outside_rows])
                or any(not torch.equal(value[:4 * RAW], original[:4 * RAW]) for value in swaps.values())):
            raise ValueError("post-block replay changed an excluded visual row")
        replayed.append({name: vision.merge(tower, vision.blocks(tower, value, block, len(tower.blocks), cu, win, pos),
                                           window).split(RAW)
                         for name, value in swaps.items()})
    return replayed, 2 * ((block - 1) + 2 + 4 * (len(tower.blocks) - block))


@torch.no_grad()
def outside(runner, block):
    host, sample = runner.host, runner.sample
    base_arm = "qwen" if runner.model == "qwen" else "ad-paired"
    for pair in sample.small_pairs():
        r1 = pair["support"]["R1"]
        ref = load(sample.support_image(r1), host.device)[0]
        items = [item for _, item in sample.sides(pair)]
        item_px = [load(sample.data / item["image"], host.device)[0] for item in items]
        top = runner.features.select(items[1]["view_id"], "q16-global")["order"][0]
        random = signals.random_control(items[1]["view_id"], "deep-d2", RAW, {top}, 1, seed=42)[0]
        questions = [next(q for q in sample.questions_of(item["view_id"]) if q["kind"] == "binary") for item in items]
        arms = ("identity", "full", "outside", "inside")
        if runner.model == "ad":
            baseline = [host.pair(ref, pixels, taps=()) for pixels in item_px]
            runner.ledger.add(vision_passes=4)
        else:
            z_ref = support_rows(host, sample, r1)
            baseline = [dict(ref={"z": z_ref}, qry={"z": runner.features.get("qwen", item["view_id"])["z"].to(host.device)})
                        for item in items]
            runner.ledger.add(vision_passes=1)
        for cell_name, cell in (("global", top), ("random", random)):
            settings = {arm: f"L{block}:{cell_name}:{arm}" for arm in arms}
            if all(runner.has("d2-outside", name, q["question_id"]) for name in settings.values() for q in questions):
                continue
            output, passes = replays(host.vi, ref, item_px, cell, block)
            runner.ledger.add(vit_block_forwards=passes)
            for question, record, original in zip(questions, output, baseline):
                qid = question["question_id"]
                expected = original["ref"]["z"], original["qry"]["z"]
                if not all(torch.equal(got, want) for got, want in zip(record["identity"], expected)):
                    raise ValueError("manual full-vision baseline differs from stock tower rows")
                for arm, setting in settings.items():
                    if runner.has("d2-outside", setting, qid):
                        continue
                    z_ref, z_query = record[arm]
                    if runner.model == "ad":
                        packed = host.pack(question["body"], (z_ref, original["cmp_ref"]), (z_query, original["cmp_qry"]))
                    else:
                        ids = host.lm.ids_for(host.lm.template(question["body"]), [RAW, RAW])
                        packed = host.lm.assemble(ids, host.lm.positions(ids, grid(host.device)), [z_ref, z_query],
                                                  prompt=question["body"])
                    found = runner.reading(packed, question, dict(
                        block=block, cell=cell, scope=arm, control=cell_name, cmp_fixed=runner.model == "ad",
                        receiver=question["role"], query_raw_changed=int((z_query != expected[1]).any(-1).sum())))
                    if arm == "identity":
                        base = runner.base(base_arm, qid)
                        if found["answer"]["ids"] != base["answer"]["ids"] or found["scores"] != base["scores"]:
                            raise ValueError("post-block control failed to replay standard full answer")
                    runner.put("d2-outside", setting, qid, found)


@torch.no_grad()
def merger_readout(runner, model, signal_name):
    """Keep 72 positions fixed and replace one subpatch per cell before the native merger."""
    host, sample = runner.host, runner.sample
    selected = {row["view_id"]: row for row in runner_stored(sample, model, "deep-d3-signal")}
    baseline = {row["question_id"]: row for row in runner_stored(sample, "qwen", "deep-d3-read")
                if row["setting"] == f"{model}:{signal_name}"}
    for pair in sample.small_pairs():
        support_id = pair["support"]["R1"]
        ref = host.features(*load(sample.support_image(support_id), host.device), taps=(32,))
        pooled, anchors = signals.pool_reference(ref["z"], HW)
        runner.ledger.add(vision_passes=1)
        order = torch.argsort(host.inverse)
        for _, item in sample.sides(pair):
            view = item["view_id"]
            if selected[view]["support_view_id"] != support_id:
                raise ValueError("readout scores use a different support")
            cells = selected[view]["selections"][signal_name]["cells"]
            index = torch.tensor(cells, device=host.device)
            query = host.features(*load(sample.data / item["image"], host.device), taps=(32,))
            runner.ledger.add(vision_passes=1)
            q, r = query["h32"], ref["h32"]
            worst = (1 - F.cosine_similarity(q[index].float(), r[index].float(), dim=-1)).argmax(-1)
            alternatives = {"identity": None, "worst": worst,
                            "control": (worst + 1 + torch.tensor([signals.random_control(view, f"d3:{c}", 3, [], 1)[0]
                                                                   for c in cells], device=host.device)) % 4}
            for arm, subset in alternatives.items():
                patched = q.clone()
                if subset is not None:
                    patched[index, subset] = r[index, subset]
                merged = host.vi.merger(patched.index_select(0, order).flatten(0, 1))[host.inverse]
                if arm == "identity" and not torch.equal(merged, query["z"]):
                    raise ValueError("matched-position merger failed bitwise replay")
                outside = torch.ones(RAW, device=host.device, dtype=torch.bool)
                outside[index] = False
                if not torch.equal(merged[outside], query["z"][outside]):
                    raise ValueError("merger intervention spilled outside the frozen selection")
                setting = f"{model}:{signal_name}:{arm}"
                for question in sample.questions_of(view):
                    qid = question["question_id"]
                    if runner.has("d3-fixed-readout", setting, qid):
                        continue
                    ids = host.lm.ids_for(host.lm.template(question["body"]), [RAW, RAW])
                    packed = host.lm.assemble(ids, host.lm.positions(ids, grid(host.device)),
                                              [pooled, merged[index]], [anchors, index], prompt=question["body"])
                    answer = runner.reading(packed, question, dict(cells=cells, subpatches=None if subset is None else subset.tolist(),
                                                                    source_model=model, signal=signal_name))
                    if arm == "identity":
                        source = baseline[qid]
                        if answer["answer"]["ids"] != source["answer"]["ids"] or answer["scores"] != source["scores"]:
                            raise ValueError("fixed-readout control failed to replay the chosen D3 arm")
                    runner.put("d3-fixed-readout", setting, qid, answer)


def runner_stored(sample, model, kind):
    from .cohort import read_lines
    return [row for row in read_lines(sample.run / "answers" / f"deep-vit-{model}.jsonl")
            if row["test"] == kind and row["status"] == "passed"]


@torch.no_grad()
def substitute(runner):
    """Cross the presence of a low-deviation target with the presence of a nearby substitute."""
    host, sample = runner.host, runner.sample
    settings = ("target-near", "target-control", "replacement-near", "replacement-control")
    for pair, item, question in binary(sample):
        qid, view = question["question_id"], item["view_id"]
        if all(runner.has("d7-substitute", arm, qid) for arm in settings):
            continue
        plan = runner.four_group_plan(view)
        dev = runner.features.scores(view, "q16-global").float()
        median_dev = float(dev.median())
        if "missing" in plan or dev[plan["B"]] > median_dev:
            for arm in settings:
                if not runner.has("d7-substitute", arm, qid):
                    runner.put("d7-substitute", arm, qid, dict(
                        question_id=qid, view_id=view, missing="no-low-deviation-B", median_dev=median_dev, plan=plan))
            continue
        target = plan["B"]
        keep = plan["base70"]
        z_qry = runner.features.get("qwen", view)["z"].to(host.device)
        remaining = [c for c in range(RAW) if c not in set(keep) | {target} and dev[c] <= median_dev]
        similarity = F.cosine_similarity(z_qry.float(), z_qry[target].float(), dim=-1).cpu()

        def displacement(a, b):
            return abs(a // 24 - b // 24) + abs(a % 24 - b % 24)

        nearby = sorted(remaining, key=lambda cell: (displacement(cell, target), cell))[:36]
        near = min(nearby, key=lambda cell: (-float(similarity[cell]), abs(float(dev[cell] - dev[target])), cell))

        def less_similar(base, excluded):
            candidates = sorted((c for c in remaining if c not in excluded),
                                key=lambda c: (abs(float(dev[c] - dev[base])), displacement(c, base), c))[:24]
            return min(candidates, key=lambda c: (float(similarity[c]), c))

        replacement = less_similar(target, {near})
        control = less_similar(near, {near, replacement})
        if not float(similarity[near]) > max(float(similarity[replacement]), float(similarity[control])):
            for arm in settings:
                if not runner.has("d7-substitute", arm, qid):
                    runner.put("d7-substitute", arm, qid, dict(
                        question_id=qid, view_id=view, missing="no-better-substitute", target=target,
                        near=near, replacement=replacement, control=control))
            continue
        pooled, anchors = signals.pool_reference(support_rows(host, sample, pair["support"]["R1"]), HW)
        runner.ledger.add(vision_passes=1)
        ids = host.lm.ids_for(host.lm.template(question["body"]), [RAW, RAW])
        pos = host.lm.positions(ids, grid(host.device))
        cells = sorted(keep + [target, near])
        index = torch.tensor(cells, device=host.device)
        donors = ((target, near), (target, control), (replacement, near), (replacement, control))
        for arm, (first, second) in zip(settings, donors):
            if runner.has("d7-substitute", arm, qid):
                continue
            mixed = z_qry[index].clone()
            mixed[cells.index(target)] = z_qry[first]
            mixed[cells.index(near)] = z_qry[second]
            packed = host.lm.assemble(ids, pos, [pooled, mixed], [anchors, index], prompt=question["body"])
            answer = runner.reading(packed, question, dict(
                cells=cells, target=target, substitute=near, donors=[first, second], median_dev=median_dev,
                match=[dict(cosine=float(similarity[donor]), donor_dev=float(dev[donor]), slot_dev=float(dev[slot]),
                            displacement=displacement(donor, slot))
                       for slot, donor in ((target, first), (near, second))]))
            runner.put("d7-substitute", arm, qid, answer)


def neighbors(sample, model, block):
    """Match a suspicious visible cell to a same-camera normal cell by previous-block deviation."""
    features = Features(sample.run)
    rows = []
    for pair in sample.small_pairs():
        normal, visible = [features.get(model, item["view_id"]) for _, item in sample.sides(pair)]
        current, before = TAPS.index(block), TAPS.index(block - 1)
        scores = visible["dev"][current].float()
        old_dev = normal["dev"][before].float()
        for view_cell in signals.topk_stable(scores, 72):
            r, c = divmod(view_cell, 24)
            candidates = [y * 24 + x for y in range(max(0, r - 1), min(24, r + 2))
                          for x in range(max(0, c - 1), min(24, c + 2))]
            start_dev = float(visible["dev"][before, view_cell])
            target = min(candidates, key=lambda p: (abs(float(old_dev[p]) - start_dev), abs(p // 24 - r) + abs(p % 24 - c), p))
            common = {}
            for label, found, cell in (("normal", normal, target), ("visible", visible, view_cell)):
                old, new = (set(found["top5_pos"][layer, cell].tolist()) for layer in (before, current))
                common[label] = len(old & new)
            rows.append(dict(pair_id=pair["pair_id"], product=pair["product"], camera=pair["camera"],
                             normal_view=normal["view_id"], visible_view=visible["view_id"],
                             visible_cell=view_cell, normal_cell=target, initial_gap=abs(float(old_dev[target]) - start_dev),
                             initial_normal=float(old_dev[target]), initial_visible=start_dev,
                             normal_overlap=common["normal"], visible_overlap=common["visible"]))
        features.cache.clear()
    write_json(sample.run / "summary" / "deep-vit" / f"d1-neighbors-{model}-{block}.json",
               dict(rows=rows, manifest=sample.manifest_sha256))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--model", choices=("qwen", "ad"), required=True)
    parser.add_argument("--block", type=int, choices=LAYERS, default=32)
    parser.add_argument("--signal-source", choices=("qwen", "ad"), default="qwen")
    parser.add_argument("--signal", choices=("sub_max", "concat", "merger"), default="sub_max")
    parser.add_argument("--pairs-json", required=True, type=Path, help="pairs selected from the frozen two batches")
    args = parser.parse_args()
    if args.mode in ("d3-fixed-readout", "d7-substitute") and args.model != "qwen":
        parser.error("these readouts use native Qwen")
    sample = DeepSample(args.pairs_json)
    allowed = {pair_id for batch in ("deep_1", "deep_2") for pair_id in sample.manifest["cohorts"][batch]}
    if not sample.ids <= allowed:
        parser.error("follow-up pairs must belong to the frozen development batches")
    ledger = Ledger(f"deep-vit-followup:{args.mode}:{args.model}", run=sample.run)
    with stage(ledger, pairs=len(sample.small_pairs())):
        if args.mode == "d1-neighbors":
            neighbors(sample, args.model, args.block)
        else:
            if args.model == "qwen":
                from .qwen import QwenHost
                host = QwenHost()
            else:
                from .adcopilot import ADHost
                host = ADHost()
            runner = DeepViT(host, args.model, sample, ledger)
            from .records import Store
            runner.store = Store(sample.run / "answers" / f"deep-vit-followup-{args.mode}-{args.model}.jsonl")
            runner.stored.update({tuple(row["key"]): row for row in runner.store.all() if row["status"] == "passed"})
            if args.mode == "d2-outside":
                outside(runner, args.block)
            elif args.mode == "d3-fixed-readout":
                merger_readout(runner, args.signal_source, args.signal)
            else:
                substitute(runner)
        ledger.notes(manifest_sha256=sample.manifest_sha256, pair_ids=sorted(sample.ids), block=args.block,
                     signal=args.signal, signal_source=args.signal_source)
    progress(f"deep-vit-followup:{args.model}:{args.mode} finished on {len(sample.ids)} pairs", run=sample.run)


if __name__ == "__main__":
    main()
