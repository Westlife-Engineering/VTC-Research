"""Direction 8: reread fixed query coordinates with 576 reference rows."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .cohort import Sample
from .features import Features
from .main_table import Runner, grid, support_rows
from .qwen import QwenHost
from .records import Store
from .runlog import Ledger, stage

ARMS = ("q16-global", "div", "ad16", "ad-attn")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, help="frozen pilot run for questions whose main answers are reused")
    args = parser.parse_args()
    sample = Sample()
    source = args.source_run or sample.run
    selected = {(r["arm"], r["question_id"]): r for r in Store(source / "answers" / "main.jsonl").all()
                if r["variant"] == "base" and r["arm"] in ARMS and r["question_id"] in sample.by_question
                and r.get("status", "passed") == "passed"}
    if len(selected) != len(ARMS) * len(sample.questions):
        raise ValueError("The fixed reference comparison requires the complete coordinate controls")
    features = Features(source)
    store = Store(sample.run / "answers" / "reference.jsonl")
    host = QwenHost()
    ledger = Ledger("deep:d8-ref576", run=sample.run)
    runner = Runner(host, sample, "qwen", "base", ledger)
    runner.store = store
    with stage(ledger, pairs=len(sample.pairs), answers=0):
        for pair in sample.pairs:
            support = pair["support"]["R1"]
            z_ref = None
            for _, item in sample.sides(pair):
                z_qry = features.get("qwen", item["view_id"])["z"].to(host.device)
                for question in sample.questions_of(item["view_id"]):
                    if all(runner.has(arm, question) for arm in ARMS):
                        continue
                    if z_ref is None:
                        z_ref = support_rows(host, sample, support)
                        runner.forwards += 1
                    ids = host.lm.ids_for(host.lm.template(question["body"]), [576, 576])
                    pos = host.lm.positions(ids, grid(host.device))
                    reuse = {}
                    for arm in ARMS:
                        control = selected[arm, question["question_id"]]
                        cells = control["selection"]["query_cells"]
                        if (cells != sorted(set(cells)) or len(cells) != 72
                                or len(set(i - c for i, c in zip(control["input"]["query_index"], cells))) != 1):
                            raise ValueError(f"Invalid source coordinates: {control['key']}")
                        index = torch.tensor(cells, device=host.device)
                        selection = dict(control["selection"], ref_mode="full", ref_anchors=None,
                                         source_record_key=control["key"], source_run=str(source))
                        runner.answer(arm, question, ids, pos, [z_ref, z_qry.index_select(0, index)],
                                      [None, index], selection, reuse)
        ledger.notes(forwards=runner.forwards, source=str(source))


if __name__ == "__main__":
    main()
