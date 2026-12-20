"""Authenticate the controller chain and join the frozen design metadata."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

import blocks
from s0.fit4096 import SCHEMA, Split
from s0.geometry import MODEL_REVISION
from s0.manifest import DATASET_REVISION
from s0.materialized import load_split
from s0.recipe4096 import Recipe4096
from s0.records import canonical, code_fingerprint, read_json, read_locked, sha_bytes, sha_file


@dataclass(frozen=True)
class Cohort:
    split: Split
    objects: tuple[str, ...]
    tiny: np.ndarray


@dataclass(frozen=True)
class Block:
    directory: Path
    run: dict
    summary: dict
    baselines: dict
    replay_events: tuple[dict, ...]
    event_diagnostics: dict
    hashes: dict


def load_design(runs, data_sha, design_sha):
    data = runs / "data"
    lock = read_json(data / "lock.json", data_sha)
    if lock["schema"] != "realiad-s0-data-v1" or lock["dataset_revision"] != DATASET_REVISION:
        raise ValueError("unexpected design data freeze")
    cache = load_split(runs / "cache", "design", design_sha)
    split = Split.from_cache(cache, Recipe4096().design_views)
    if (
        lock["files"]["sources.json"] != split.provenance["source_sha256"]
        or lock["files"]["splits.json"] != split.provenance["split_sha256"]
        or set(split.categories) != set(lock["training_categories"])
        or set(split.categories) & set(lock["held_out"])
        or len(set(split.categories)) != Recipe4096().category_count
        or Counter(split.visibility) != {"normal": 256, "visible": 256}
    ):
        raise ValueError("design cache differs from the pinned data freeze")
    raw = read_locked(data / "catalog-design.jsonl", lock["files"]["catalog-design.jsonl"])
    return join_catalog(split, cache["objects"], cache["groups"], raw)


def join_catalog(split, objects, groups, raw):
    """Join only frozen design IDs and classify tiny masks by original PNG area."""
    if len(set(groups)) != len(split.ids):
        raise ValueError("formal design expects one view per duplicate-connected group")
    chosen = set(split.ids)
    rows = {}
    for line in raw.splitlines():
        item = json.loads(line)
        key = item["view_id"]
        if key in chosen:
            if key in rows:
                raise ValueError("duplicate view in the design catalog")
            rows[key] = item
    tiny = []
    catalog_groups = set()
    for view, category, state, obj in zip(split.ids, split.categories, split.visibility, objects, strict=True):
        row = rows.get(view)
        if row is None or (row["role"], row["category"], row["visibility"], row["object_id"]) != (
            "design", category, state, obj
        ):
            raise ValueError("design catalog disagrees with frozen view order, labels or grouping")
        group = row["group_id"]
        if not group or group in catalog_groups:
            raise ValueError("design catalog repeats a duplicate-connected group")
        catalog_groups.add(group)
        pixels = row["mask_pixels"]
        if state == "visible":
            if type(pixels) is not int or not 0 < pixels <= 1024**2:
                raise ValueError("visible design view lacks valid original-mask area")
            tiny.append(400 * pixels < 1024**2)
        else:
            if pixels not in (None, 0):
                raise ValueError("non-visible design view has positive original-mask area")
            tiny.append(False)
    return Cohort(split, tuple(objects), np.array(tiny, dtype=bool))


def _load_block(path, receipt, cohort, protocol, prior):
    if path != Path(receipt["directory"]):
        raise ValueError("controller receipt points outside the formal run directory")
    summary = read_json(path / "summary.json", receipt["summary_sha256"])
    run = read_json(path / "run.json", receipt["run_sha256"])
    if (
        summary["run_sha256"] != receipt["run_sha256"]
        or run["schema"] != SCHEMA
        or run["model_revision"] != MODEL_REVISION
        or run["dataset_revision"] != DATASET_REVISION
        or run["grid"] != [24, 24]
        or run["recipe"] != Recipe4096().resolved()
        or run["train"]["sha256"] != protocol["train"]
        or run["design"] != cohort.split.provenance
        or run["design"]["sha256"] != protocol["design"]
        or sha_file(path / "schedule.json") != run["schedule_sha256"]
        or read_json(path / "design-order.json") != list(cohort.split.ids)
    ):
        raise ValueError("formal run identity, configuration, schedule or design order mismatch")
    if any(run["train"][key] != run["design"][key] for key in ("source_sha256", "split_sha256", "host_sha256")):
        raise ValueError("train and design sources do not share the same freeze")
    if prior is None:
        if run["parent"] is not None:
            raise ValueError("primary run unexpectedly has a parent")
    else:
        previous = run["parent"]
        if previous is None or (
            previous["directory"], previous["run_sha256"], previous["summary_sha256"], previous["state_sha256"]
        ) != (str(prior.directory), prior.hashes["run"], prior.hashes["summary"], prior.summary["state_sha256"]):
            raise ValueError("continuation does not match the preceding certified run")
        for key in ("train", "design", "recipe", "runtime", "training_census", "positive_weight", "parameters",
                    "linear_macs_per_view", "code_sha256"):
            if run[key] != prior.run[key]:
                raise ValueError(f"continuation changed frozen run field {key}")
    census = run["training_census"]
    positive, negative = census["positive_cells"], census["negative_cells"]
    if (
        census["views"] != run["recipe"]["train_views"]
        or type(positive) is not int or type(negative) is not int or min(positive, negative) <= 0
        or positive + negative != census["views"] * 576
        or run["positive_weight"] != min(run["recipe"]["positive_cap"], negative / positive)
    ):
        raise ValueError("positive loss weight disagrees with the frozen training census")
    pointer = read_json(path / "latest.json")
    if (pointer["state_sha256"], pointer["step"]) != (summary["state_sha256"], summary["final_step"]):
        raise ValueError("final state pointer disagrees with certified summary")
    raw = (path / "events.jsonl").read_bytes()
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not events or (events[-1]["event"], events[-1].get("summary_sha256"), events[-1].get("step")) != (
        "completed", receipt["summary_sha256"], summary["final_step"]
    ):
        raise ValueError("formal run has no matching final completion receipt")
    completed_epochs = {}
    replays = {}
    for event in events:
        if event["event"] == "epoch":
            record = event["epoch_summary"]
            completed_epochs[record["epoch"]] = record
        elif event["event"] == "validation_replay":
            replays[event["epoch"]] = event
    validation = {row["epoch"]: row for row in summary["epochs"]}
    expected_epochs = {row["epoch"]: validation.get(row["epoch"], row) for row in summary["train_epochs"]}
    if any(expected_epochs.get(epoch) != row for epoch, row in completed_epochs.items()):
        raise ValueError("completed epoch events disagree with the certified summary")
    for epoch, digest in summary["replayed_epochs"].items():
        event = replays.get(int(epoch), {})
        if event.get("logits_sha256") != digest or event.get("model") != validation[int(epoch)]["model"]:
            raise ValueError("checkpoint replay receipt is missing or inconsistent")
    baseline = read_json(path / "baselines.json", summary["baselines_sha256"])
    if (baseline["run_sha256"], baseline["design_sha256"]) != (receipt["run_sha256"], protocol["design"]):
        raise ValueError("baseline has different run or design provenance")
    invocations = [event for event in events if event["event"] == "invocation"]
    io = [event["cache_load_seconds"] for event in invocations]
    diagnostics = {
        "invocation_count": len(invocations),
        "logged_update_failures": sum(event["event"] == "update_failed" for event in events),
        "missing_epoch_events": len(expected_epochs.keys() - completed_epochs.keys()),
        "invocation_train_cache_seconds": sum(row["train"] for row in io),
        "invocation_design_cache_seconds": sum(row["design"] for row in io),
    }
    return Block(path, run, summary, baseline, tuple(replays[int(epoch)] for epoch in summary["replayed_epochs"]),
                 diagnostics, {
        "run": receipt["run_sha256"], "summary": receipt["summary_sha256"],
        "baselines": summary["baselines_sha256"], "events": sha_bytes(raw),
        "design_order": sha_file(path / "design-order.json"),
    })


def load_chain(runs, final_sha, data_sha):
    formal = runs / "formal"
    final = read_json(formal / "final.json", final_sha)
    verifier = None
    if "schema" in final:
        import valgate

        if final["schema"] != valgate.SCHEMA or final.get("next_epoch") is not None:
            raise ValueError("unknown or non-terminal validation stopping record")
        verifier = valgate
    protocol_path = formal / "protocol.json"
    protocol = read_json(protocol_path)
    if (
        protocol["heads"] != list(blocks.HEADS)
        or protocol["minimum_drop"] != blocks.MIN_DROP
        or protocol["code_sha256"] != code_fingerprint()
        or protocol["controller_sha256"] != sha_file(Path(blocks.__file__))
    ):
        raise ValueError("analysis source differs from the formal training/controller fingerprint")
    if type(final["epoch"]) is not int or final["epoch"] < 20 or final["epoch"] % 10 or final["extend"] is not False:
        raise ValueError("formal run has no certified common stopping endpoint")
    cohort = load_design(runs, data_sha, protocol["design"])
    chain = []
    prior = {}
    decision_hashes = {}
    for end in range(20, final["epoch"] + 1, 10):
        path = formal / f"decision-{end:03d}.json"
        raw = path.read_bytes()
        receipt = json.loads(raw)
        current = {
            head: _load_block(formal / f"epoch-{end:03d}" / head, receipt["heads"][head], cohort, protocol,
                              prior.get(head))
            for head in blocks.HEADS
        }
        observed = {
            head: (item.directory, item.run, item.summary, item.hashes["summary"])
            for head, item in current.items()
        }
        expected = blocks.decision(end, observed, protocol["code_sha256"])
        if raw != canonical(expected) or (end < final["epoch"] and not receipt["extend"]):
            raise ValueError("recorded continuation decision differs from certified loss trend")
        decision_hashes[str(end)] = sha_bytes(raw)
        chain.append((receipt, current))
        prior = current
    provenance = {
        "final_sha256": final_sha, "data_lock_sha256": data_sha, "protocol_sha256": sha_file(protocol_path),
        "controller_sha256": protocol["controller_sha256"], "training_code_sha256": protocol["code_sha256"],
        "design_catalog_sha256": read_json(runs / "data" / "lock.json", data_sha)["files"]["catalog-design.jsonl"],
        "decision_sha256": decision_hashes,
        "training_cache_sha256": protocol["train"], "design_cache_sha256": protocol["design"],
        "design_identity": cohort.split.provenance,
        "model_revision": MODEL_REVISION, "dataset_revision": DATASET_REVISION,
    }
    last_decision = chain[-1][0]
    if verifier is None:
        if last_decision != final:
            raise ValueError("legacy final differs from its certified terminal decision")
    else:
        if final["legacy_sha256"] != decision_hashes[str(final["epoch"])]:
            raise ValueError("validation stop does not match the archived training decision")
        verifier.verify_final(formal, final, last_decision)
        provenance["validation_final"] = {
            "schema": final["schema"], "epoch": final["epoch"],
            "legacy_sha256": final["legacy_sha256"], "legacy_extend": last_decision["extend"],
            "validator_sha256": sha_file(Path(verifier.__file__)),
            "first_retrospective_stop": final["first_retrospective_stop"],
            "policy": final["policy"], "replay": final["replay"],
            "heads": {
                head: {key: final["heads"][head]["validation_best"][key]
                       for key in ("epoch", "loss", "model_sha256", "logits_sha256", "summary_sha256")}
                for head in blocks.HEADS
            },
        }
    return cohort, chain, provenance


def read_logits(block, record, shape):
    validation = record["validation"]
    digest = validation["logits_sha256"]
    name = f"logits-epoch-{record['epoch']:02d}-{digest}.f32le"
    if validation["logits_file"] != name:
        raise ValueError("logits filename disagrees with its epoch and SHA-256")
    raw = read_locked(block.directory / name, digest)
    if len(raw) != 4 * shape[0] * shape[1]:
        raise ValueError("unexpected raw logits length")
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=True))
