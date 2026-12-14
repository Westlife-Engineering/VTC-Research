"""One E005 shard on a single visible CUDA device. Use a new output for each attempt."""

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import protocol
from protocol import DATASETS, PROMPT, arms, identity, jobs, require


def checked_engine():
    """Import only after the CLI, protocol and output target have been checked."""
    history = Path(os.environ["E005_HISTORY"]).resolve(strict=True)
    sealed = (history / "inputs/backend-protocol.json").read_bytes()
    # E004 SDPA seal recorded in ../../ASSETS.md.
    require(protocol.sha(sealed) == "1380993af70bb7a4287ca1bdf94d737dbe9d014cea2c0bc54f9b70a65830e698",
            "historical backend protocol hash mismatch")
    patch = json.loads(sealed)["protocol"]["patch"]
    import torch
    from selector import select
    from shared import engine as base, specs

    snap = Path(os.environ["SNAP"]).resolve(strict=True)
    audit = specs.load(snap / "preflight.json")
    require(audit["code"] == protocol.version() and
            audit["environment"] == specs.digest(snap / "pip-freeze.txt"), "stale preflight")
    for mod in (base, specs, base.rt):
        require(Path(mod.__file__).resolve().parent == snap / "shared", "wrong shared import")
        require(specs.digest(mod.__file__) == audit["files"][str(Path(mod.__file__).resolve())],
                "changed snapshot module")
    for name in ("worker.py", "selector.py", "protocol.py", "evaluate.py"):
        require(specs.digest(Path(__file__).with_name(name)) == specs.digest(snap / "e005" / name),
                f"E005 snapshot differs for {name}")
    require(specs.digest(base.__file__) == patch["after"], "unrecognized SDPA engine")
    require(specs.REV["7B"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5", "model revision")
    require(torch.cuda.device_count() == 1 and os.environ.get("CUDA_VISIBLE_DEVICES"), "one GPU")

    class E005Engine(base.Engine):
        def entry(self, p, s, arm, trace, live_blocks):
            if arm.mode == "V":
                return super().entry(p, s, arm, trace, live_blocks)
            bank = self.bank if arm.mode in ("AN", "ST", "DY") else None
            ids, info = select(p.visual_tokens, arm.k, arm.mode, self.lam, bank,
                               trace_scale=arm.mode == "DY" and s["split"] == "cal")
            return ids.sort().values, None, dict(info, selection_order=ids)

    engine = E005Engine("7B", seed=42)
    require(engine.model.config._attn_implementation == "sdpa" and engine.layers == 28
            and engine.model.dtype == torch.bfloat16 and not engine.model.training
            and engine.device.type == "cuda" and not torch.backends.cuda.matmul.allow_tf32,
            "expected frozen 7B SDPA BF16")
    return engine, base, specs


def prepared(engine, base, specs, s):
    import torch

    require(s["prompt"] == PROMPT, "prompt drift")
    p, mapping, _ = engine.prepare(s, base.pixels(s), specs.spec("D"))
    require(p.input_ids.size(0) == 1 and p.visual_tokens.shape == (576, 3584)
            and p.visual_tokens.dtype == torch.bfloat16 and mapping["grid"] == [[1, 48, 48]],
            "B1 672 merger shape, precision or geometry drift")
    return p, mapping


def build_bank(engine, base, specs, refs):
    import torch

    rows, records = [], []
    for ref in refs:
        require(ref["split"] == "dev" and ref["official"] == "train" and not ref["gold"],
                "invalid reference")
        p, mapping = prepared(engine, base, specs, ref)
        rows.append(p.visual_tokens)
        records.append(dict(id=ref["id"], group_id=ref["group_id"], image=ref["sha256"],
                            visual_hash=mapping["visual_hash"]))
    bank = torch.cat(rows, dim=0)
    return bank, dict(bank_hash=base.tensor_hash(bank), shape=list(bank.shape),
                      dtype=str(bank.dtype), references=records)


def verify_zero(row, baseline):
    for key in ("selection_order", "selected", "position_hash", "generated_ids", "yes", "no", "s"):
        require(row[key] == baseline[key], f"lambda=0 diverged from V on {key} for {row['id']}")


def predict(engine, base, specs, s, labels, phase, fingerprint, bank_hash):
    import torch

    p, mapping = prepared(engine, base, specs, s)
    baseline = None
    for label, (method, lam) in labels.items():
        arm = specs.Arm(label=label, mode=method, k=576 if method == "D" else 192)
        engine.lam = lam
        f, info = engine.prefill(s, p, arm, trace=True)
        result = engine.decode(f, s, trace=True)
        del f
        row = base.cpu(dict(
            id=s["id"], source=s["source"], category=s["category"], group_id=s["group_id"],
            gold=int(s["gold"]), image=s["sha256"], phase=phase, split=s["split"],
            protocol=fingerprint, bank_hash=bank_hash, mapping=mapping, arm=label,
            method=method, lam=lam, k=arm.k, n=arm.n, model_revision=specs.REV["7B"],
            scale="7B", **info, **result,
        ))
        ids = row["selected"]
        require(ids == sorted(set(ids)) and len(ids) == arm.k and 0 <= ids[0] <= ids[-1] < 576,
                "invalid visual indices")
        if method != "D":
            require(sorted(row["selection_order"]) == ids, "selection/entry mismatch")
        if method == "V":
            baseline = row
        if method in ("ST", "DY", "SP") and lam == 0:
            require(baseline is not None, "missing paired V")
            verify_zero(row, baseline)
        require(base.tensor_hash(p.visual_tokens) == mapping["visual_hash"] and torch.equal(
            p.input_embeds[0, p.input_ids[0] == engine.model.config.image_token_id], p.visual_tokens
        ), "input changed across arms")
        yield row


def output_paths(out, root):
    out = out.absolute()
    folder = out.parent.resolve()
    require(folder.is_relative_to(root) and not any(
        folder.is_relative_to((root / d).resolve()) for d in ("inputs", "public", "code")
    ), "output must stay in E005 private storage outside input directories")
    require(out.name.endswith(".jsonl.gz"), "expected .jsonl.gz")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / out.name
    marker = Path(str(dest) + ".done.json")
    require(not dest.exists() and not marker.exists(), "use a fresh attempt path")
    return dest, marker


def run(args):
    import torch

    require(__debug__, "shared engine checks require non-optimized Python")
    cuts = getattr(args, "cuts", None)
    require((cuts is not None) == (args.phase == "test"), "--cuts is required only for test")
    calibration = protocol.check_cuts(args.dataset, args.freeze, cuts) if cuts is not None else None
    root = Path(os.environ["R"]).resolve(strict=True)
    require(root.name == "e005" and root.parent.name == ".tmp", "wrong private root")
    dest, marker = output_paths(args.out, root)
    fingerprint = identity(args.dataset, args.phase, args.freeze)
    banks, query = jobs(args.dataset, args.phase, args.part, args.parts)
    labels = arms(args.phase, args.freeze)
    expected = [(r["id"], label) for r in query for label in labels]
    require(len(set(expected)) == len(expected), "duplicate job")
    started = time.time()
    bank_records = {}
    partial = Path(str(dest) + ".partial")
    with gzip.open(partial, "xt", encoding="utf-8", compresslevel=1) as fp:
        engine, base, specs = checked_engine()
        current = None
        for idx, s in enumerate(query):
            cat = s["category"]
            if cat != current:
                require(cat not in bank_records, "queries must be grouped by category")
                engine.bank = None
                engine.bank, bank_records[cat] = build_bank(engine, base, specs, banks[cat])
                current = cat
            for row in predict(engine, base, specs, s, labels, args.phase,
                               fingerprint, bank_records[cat]["bank_hash"]):
                fp.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            fp.flush()
            print("progress", idx + 1, len(query), s["id"], time.time(), flush=True)
    with gzip.open(partial, "rt", encoding="utf-8") as fp:
        actual = [(r["id"], r["arm"]) for r in map(json.loads, fp)]
    require(actual == expected and identity(args.dataset, args.phase, args.freeze) == fingerprint,
            "incomplete output or protocol changed")
    if cuts is not None:
        require(protocol.hashfile(cuts) == calibration, "calibration changed during test")
    receipt = dict(protocol=fingerprint, sha256=specs.digest(partial), bytes=partial.stat().st_size,
                   calibration_sha256=calibration,
                   dataset=args.dataset, phase=args.phase, part=args.part, parts=args.parts,
                   count=len(actual), banks=bank_records, model_revision=specs.REV["7B"],
                   batch=1, dtype="bfloat16", seed=42, backend="sdpa", engine=specs.digest(base.__file__),
                   gpu=os.environ["CUDA_VISIBLE_DEVICES"], start=started, end=time.time(),
                   peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved(), command=sys.orig_argv)
    # POSIX hard links publish complete files with no overwrite. Only marked shards count.
    tmp_marker = Path(str(marker) + ".partial")
    with tmp_marker.open("x", encoding="utf-8") as fp:
        json.dump(receipt, fp, allow_nan=False, sort_keys=True)
    for src, dst in ((partial, dest), (tmp_marker, marker)):
        if os.name == "nt":
            src.rename(dst)  # Windows rename refuses an existing destination.
        else:
            os.link(src, dst)
            src.unlink()
    print("complete", marker, len(actual), receipt["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("smoke", "dev", "cal", "test"))
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cuts", type=Path, help="frozen calibration file, required only for test")
    run(parser.parse_args())
