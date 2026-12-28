"""DScale8. Continue A7 nine-way winners with the two locked DScale3 suffixes."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from . import fit_training as fit, rate_training as rt, scale_fork as sf, schedule_train as st
from .locks import ROOT, digest
from .score_io import check

FORK, END, N, SAVES = sf.FORK, sf.END, sf.N, sf.SAVES
SUFFIX = {p: sf.SUFFIX[p] for p in ("scale_new_2304", "scale_replay_2304")}
ARCHES = ("m128", "m512", "m1536", "t320")
MODES = dict(m128="fast", m512="fast", m1536="base", t320="fast")
RATES = {a: fit.LR if m == "base" else rt.RATES[m] for a, m in MODES.items()}
CHOICE = ROOT/"scores/a7-select-20261228T082159Z-gpu41-fa85b454-57b6-42c2-a9aa-5fbe30b4ef56/rate_choices.json"
CHOICE_SHA = "335e59d38f984dbd41a7da8f4d43e0c22c001cd716dbe5d4c98410f2f098a8ca"
SPEC = "configs/rate-scale-fork.json"
BASE_SPEC = "configs/scale-fork.json"
BASE_SHA = "ab56f88e5d81fd1f083207cee421dab9dc77de7766f106e5441c9f577898b8fe"
ENGINE_SHA = "b91bdfbc030a32c85799d4e641e567c4c2de35484ad9dfc01f9f47e5de84a7fb"
# Complete evidence indices. The independent A7 decision receipt binds the selected .pt bytes.
ORIGINAL = {
    "m128": ("20261228T073553Z-gpu41-e00ee70b5a5742afb0221d2e4e7d59ea",
             "cf267935697c2870c605e12db81e4bf8bcfb523f3e5d8baca5e55c6ce8db746c"),
    "m512": ("20261228T073553Z-gpu41-5491ba58c73b4831a09eddbba1bd771c",
             "d4a396bb2cebf2d575fd9559c420304d1fc189ddf22439ec28a42c7c4c710b37"),
    "m1536": ("20261228T061046Z-gpu41-836262c5a5874686b9f5ae209013b490",
              "d5593a3ebc336d8ab4a2b6413785547b4499fd24579402bb085c95c9b95a0152"),
    "t320": ("20261228T073552Z-gpu41-9eadf81792184ec8b30fd0d2c85c067a",
             "55e7f6b0d05743987e47c944ff0e8d3a416b0cc49fb75d0013d205365af5c03b"),
}


def selected():
    check(CHOICE.resolve() == CHOICE and digest(CHOICE) == CHOICE_SHA, "A7 decision receipt")
    data = st.read(CHOICE)
    winners = [(x["arch"], x["mode"], x["step"]) for x in data["decisions"] if x["policy"] == "nine"]
    check(winners == [(a, MODES[a], FORK) for a in ARCHES] and data["training_grid"] == rt.SPEC_SHA,
          "A7 nine-way choices")
    weights = {(a, m, t): h for a, m, t, h in data["selected_weights"]}
    return {a: weights[a, m, t] for a, m, t in winners}


def specification():
    """Reuse the frozen DScale3 recipe and cache parents. Replace only the training ancestry."""
    path = Path(__file__).resolve().parents[1]/BASE_SPEC
    check(digest(path) == BASE_SHA, "DScale3 config")
    spec = st.read(path)
    common = spec["common"]
    check(common.pop("lr") == fit.LR, "DScale3 base rate")
    weights = selected()
    jobs = []
    for panel in SUFFIX:
        prototype, = (j for j in spec["jobs"] if j["arch"] == "m512" and j["panels"] == [panel])
        for arch in ARCHES:
            name = ORIGINAL[arch][0]
            jobs.append(dict(arch=arch, lr=RATES[arch], panels=[panel],
                             label=f"DScale8-{panel.split('_')[1]}-{arch}",
                             parents=[name, *prototype["parents"][1:]],
                             rate_scale_fork=str(ROOT/"runs"/name/"step-00384.pt"),
                             rate_scale_fork_sha256=weights[arch]))
    return dict(batch="DScale8", common=common, jobs=jobs)


def locked_parent(arch):
    check(arch in ARCHES, "DScale8 architecture")
    name, index = ORIGINAL[arch]
    d = ROOT/"runs"/name
    check(d.resolve() == d and digest(d/"evidence.json") == index, "parent evidence")
    old = st.read(d/"config.json")
    label = ("A6-original-" if MODES[arch] == "base" else "A7-fast-") + arch
    rt.audit(RATES[arch]).config(old, label, arch, "original")
    _, files, _ = fit.receipt(d, old, True)
    path = d/"step-00384.pt"
    check(path.resolve() == path and digest(path) == files[path.name]["sha256"] == selected()[arch],
          "selected checkpoint")
    fit.expect(st.read(d/"result.json"), initial_step=0, step=FORK, total_steps=FORK, complete=True,
               items=FORK*N, stream=rt.STREAM, teacher_calls=0, arch=arch, trainable=fit.PARAMS[arch])
    check(files["stream.json"]["sha256"] == rt.STREAM, "A7 stream")
    return d, old, files


def precheck(c):
    """Reject any unregistered training recipe before the worker opens its manifest."""
    check(__debug__ and c.get("action") == "train" and c.get("arch") in ARCHES
          and len(c["panels"]) == 1 and c["panels"][0] in SUFFIX, "DScale8 training cell")
    panel, = c["panels"]
    path = ROOT/"manifests"/(panel+".jsonl")
    spec = specification()
    job, = (j for j in spec["jobs"] if j["arch"] == c["arch"] and j["panels"] == c["panels"])
    parent, old, files = locked_parent(c["arch"])
    expected = {**old, **spec["common"], **job, "manifests": {str(path): SUFFIX[panel]}}
    for k in ("commit", "source_dir", "source_hash", "soft_limit"):
        expected[k] = c[k]
    check(0 < c["soft_limit"] <= 1580 and c["timeout_seconds"] == 1740, "limits")
    if "resume" in c:
        p = Path(c["resume"])
        check(p.resolve() == p and p.parent.parent == ROOT/"runs" and p.parent.name not in job["parents"]
              and p.name.startswith("step-") and p.suffix == ".pt", "resume path")
        expected.update(resume=str(p), resume_sha256=digest(p), parents=[*job["parents"], p.parent.name])
    check(st.identical(dict(c), expected), "DScale8 protocol drift")
    check(path.resolve() == path and digest(path) == SUFFIX[panel], "suffix digest")
    return parent, old, files


class _Config(dict):
    """Legacy indexing only. Iteration, continuation.protocol and serialized keys stay DScale8."""
    def __missing__(self, key):
        if key in ("scale_fork", "scale_fork_sha256"):
            return self["rate_"+key]
        raise KeyError(key)


def _read(path):
    data = st.read(path)
    return _Config(data) if path.name == "config.json" else data


def _checkpoint(parent, files, step):
    # DScale3's schedule_train.checkpoint hardcodes 1e-4. The next call in its ancestor()
    # is A7's rate-specific fit.snapshot, which checks all AdamW moments and scheduler rates.
    path = parent/f"step-{step:05d}.pt"
    check(step == FORK and path.resolve() == path and digest(path) == files[path.name]["sha256"],
          "checkpoint lock")
    state = torch.load(path, map_location="cpu", weights_only=False)
    check(set(state) == {"arch", "weights", "opt", "scheduler", "step", "stream",
                         "random", "numpy", "torch", "gpu"}, "checkpoint state keys")
    return state


def _engine(arch):
    """As in A7, instantiate the pinned verifier privately. Never mutate imported modules."""
    check(arch in ARCHES and digest(sf.__file__) == ENGINE_SHA, "DScale3 implementation")
    spec = importlib.util.spec_from_file_location("lt._dscale8", sf.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.fit = rt.audit(RATES[arch])
    engine.precheck = precheck
    engine.st = SimpleNamespace(ORIGINAL=ORIGINAL, checkpoint=_checkpoint, read=_read,
                                identical=st.identical, apply_update=st.apply_update, save=st.save)
    return engine


def prepare(c, rows):
    return _engine(c["arch"]).prepare(c, rows)


def train(host, rows, c, out, start):
    return _engine(c["arch"]).train(host, rows, _Config(c), out, start)


def coverage(summary, evidence, history, book, own):
    """Distinguish actual CE events from distinct questions and routed visual inputs."""
    replay = summary["panel"] == "scale_replay_2304"
    check(summary["panel"] in SUFFIX and len(history) == END, "DScale8 chain")
    fit.expect(summary, steps=END-FORK, full_steps=END, measured_changes=END-FORK,
               nonzero_lr=END-FORK, full_nonzero_lr=END, lr=RATES[summary["arch"]])
    fit.expect(evidence["identity"], shared_objects=(END-FORK)*N if replay else 0)
    for t in SAVES:
        fit.expect(evidence["checkpoints"][t], candidate=True)
        for view, events, distinct in ((own, (t-FORK)*N, (t-FORK)*N),
                                       (book, t*N, (FORK if replay else t)*N)):
            fit.expect(view.prefixes[t], events=events, questions=events*3, objects=distinct,
                       images=distinct, semantic=distinct*3, qids=distinct*3, route_views=distinct,
                       routed_inputs=distinct, visual_inputs=distinct, query_tokens=events*3*64,
                       ref_tokens=events*3*16)


def audit(job):
    """After registration. Keep DScale3/SL1's five return values and source traceability."""
    d = Path(job)
    check(d.resolve() == d and d.parent == ROOT/"runs", "training directory")
    result = _engine(st.read(d/"config.json")["arch"]).audit(d)
    coverage(*result)
    for segment in result[1]["segments"]:
        src = Path(st.read(ROOT/"runs"/segment["run"]/"config.json")["source_dir"])
        index = st.read(src/"sha256.json")
        for name in ("lt/rate_scale_fork.py", "lt/rate_training.py", "lt/fit_training.py",
                     "lt/scale_fork.py", "lt/supervision_ledger.py", SPEC, BASE_SPEC):
            check(index[name] == digest(src/name) == digest(Path(__file__).resolve().parents[1]/name),
                  "training snapshot "+name)
    return result


def preflight(path):
    """CPU only. Check the exact resolved recipes, training histories, states and suffixes."""
    spec = st.read(path)
    check(st.identical(spec, specification()), "DScale8 config")
    traces = set()
    orders = {}
    for job in spec["jobs"]:
        arch = job["arch"]
        d, old, _ = locked_parent(arch)
        panel, = job["panels"]
        manifest = ROOT/"manifests"/(panel+".jsonl")
        c = {**old, **spec["common"], **job, "manifests": {str(manifest): SUFFIX[panel]}}
        rows = sf.manifest(manifest, SUFFIX[panel], (END-FORK)*N)
        state, order, meta = prepare(c, rows)
        check(len(order) == END*N and orders.setdefault(panel, order) == order, "training stream")
        model = sf.learn.Adapter(arch)
        opt, sched = sf.optimizer(model, c["lr"])
        for key, obj in (("weights", model), ("opt", opt), ("scheduler", sched)):
            obj.load_state_dict(state[key])
            check(st.identical(obj.state_dict(), state[key]), "CPU restore "+key)
        check(state["gpu"].dtype == torch.uint8 and state["gpu"].numel() == 16, "saved CUDA RNG")
        if panel == "scale_replay_2304":
            book, history = sf.sl.Exposure(), []
            sf.sl.process(d, old, order, 0, FORK, [c["lr"]]*FORK, history, book, None)
            traces.add(book.summary()["input_trace"])
            fit.expect(book.summary(), events=3072, objects=3072, questions=9216, semantic=9216)
            check(len(history) == FORK and len(sf.replay_inputs(d)) == FORK*N, "prefix coverage")
        print(c["label"], c["lr"], meta["identity"]["shared_objects"], meta["origin"]["weights"], flush=True)
    check(len(traces) == 1, "different parent inputs")
    print("prefix input trace", traces.pop(), "config", digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write-configs", action="store_true")
    actions.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    path = Path(__file__).resolve().parents[1]/SPEC
    if args.write_configs:
        with path.open("x") as f:
            json.dump(specification(), f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
        print(path, digest(path))
    else:
        preflight(path)


if __name__ == "__main__":
    main()
