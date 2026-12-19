"""Immutable freeze for the authorized run. One revision per operational correction."""
from pathlib import Path
import shutil
from common_eff import *
from matrix import BUDGET, CORES, NODES, HOLD, CARDS, EXCLUDE, POLICIES, WAVES, grid, SEGMENTS, REJECT, THERMAL


def versions():
    return [ref(path) for path in sorted(F.iterdir()) if path.suffix in (".py",".cpp",".sh")]


def checks():
    return {n:ref(U/n) for n in ("assets.json","historical.json","replay.json","native.json")}


def protocol():
    return dict(experiment_id="E006", phase="efficiency", run_id=U.name, plan=PLAN, base=BASE,
        reference=E4_REV, revision=REV, engine=ENGINE, s2=S2_REV, prompt=p.PROMPT,
        resize=[672,672], original=[576,3584], compressed=192, answer=[9454,2753],
        backend="sdpa", host="gpu41", device="RTX 3090", seed=42, tf32=False, batch=1,
        dtype="bfloat16", search="float32", risk="float64", retrieval=[2048,4608],
        layer_taps=[8,16,24], kv_layers=28, selection="before LM, original positions, ascending row IDs",
        limit=32, score="full projection, first ID, fp32 log-softmax, Python float subtraction",
        eos="natural only", scoring="per product ceil(.95*n), strict >",
        cache="per-PID pinned raw reference, request-local single-stream chunked H2D, FP32 on device",
        policy=POLICIES, actions=load(U/"native.json")["specs"], grid=grid(), timing=TIME_SHA,
        bootstrap=dict(seed=42,resamples=2000,strata="dataset x label",unit="image, both rounds and arms"),
        criterion="P61-160510 pooled median decision, lower percentile > 1 and both phases > 1",
        limits=BUDGET, host_cpu=CORES, numa=NODES, waves=WAVES, segments=SEGMENTS,
        reject=REJECT, thermal=THERMAL, poll_seconds=3, threads=dict(omp=2,mkl=2,openblas=1),
        phase_order=["smoke","accept","main","segments","flops"], restore_minutes=240)


def check(lock):
    path = Path(lock["path"])
    assert path.parent.parent == U/"locks" and hashfile(path) == lock["sha256"]
    config = load(path)
    assert config["science"] == digest(protocol()) and config["sources"] == checks()
    assert hashfile(TIMER) == TIME_SHA and hashfile(F/"PLAN.md") == config["plan"]["sha256"]
    for item in config["local"]+config["dependencies"]:
        assert hashfile(item["path"]) == item["sha256"], item["path"]
    assert platform.node()=="gpu41" and command("git","rev-parse","HEAD") == config["head"]
    assert hashfile(p.LOCK)==p.LOCK_SHA and command("git","branch","--show-current")==config["branch"]
    assert not sys.flags.optimize
    return config


def freeze():
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and platform.node() == "gpu41"
    stamp = run_id()
    folder = U/"locks"/stamp
    folder.mkdir(parents=True)
    path = folder/"lock.json"
    assert command("git","rev-parse","origin/main") == PLAN
    assert {int(x) for x in EXCLUDE.read_text().split()} >= set(CARDS)
    deps = [F/"PLAN.md", SNAP/"shared/engine.py", SNAP/"shared/specs.py", SNAP/"shared/routing.py",
            Path(os.environ["SRC"])/"s2prune/qwen.py", E4/"measure.py", E4/"timing_health.py",
            E4/"segment_scope.py", E4/"cohort.py", X/"cross_routes.cpp", X/"cross_routes.py", X/"grid.csv",
            HERE/"routes.py", HERE/"features6.py", HERE/"runtime.sh", HERE/"matrix.csv", HERE/"common6.py",
            p.HERE/"protocol.py", Path(load(U/"native.json")["binary"]["path"]), p.LOCK]
    local = versions()
    for f in local:
        src = Path(f["path"])
        shutil.copyfile(src, folder/src.name)
        assert hashfile(folder/src.name) == f["sha256"]
    for name, args in [("worktree.diff",["git","diff","--binary"]),
                       ("status.txt",["git","status","--short","--branch"]),
                       ("topology.txt",["nvidia-smi","topo","-m"]),
                       ("cpu.txt",["lscpu"]),("devices.txt",["nvidia-smi","-L"]),
                       ("hold.txt",["bash",str(HOLD),"status"]),
                       ("pip.txt",[sys.executable,"-m","pip","freeze"])]:
        (folder/name).write_bytes(subprocess.check_output(args))
    assert hashfile(folder/"worktree.diff")==hashfile(U/"initial/initial.diff")
    assert hashfile(folder/"pip.txt")==hashfile(SNAP/"pip-freeze.txt")
    tests = []
    for test in ("test_online.py","test_measurement.py"):
        output = folder / (test + ".log")
        args = [sys.executable, "-B", "-u", str(F/test)]
        with output.open("xb") as out:
            run = subprocess.run(args,stdout=out,stderr=subprocess.STDOUT)
        if run.returncode:
            print(output.read_text())
            raise ValueError(test)
        tests.append(dict(argv=args,exit_code=0,output=ref(output)))
    prev = sorted((U/"locks").glob("*/lock.json"))
    config = protocol()
    if prev:
        assert load(prev[-1])["science"] == digest(config)
    assert sum(i["predictions"] for i in grid()) == 8400
    receipt(path, dict(sources=checks(), local=local, dependencies=[ref(f) for f in deps],
         head=command("git","rev-parse","HEAD"), branch=command("git","branch","--show-current"),
         previous=ref(prev[-1]) if prev else None, plan=source_check(F/"PLAN.md",PLAN), config=config,
         science=digest(config), hold=ref(HOLD), exclude=ref(EXCLUDE), tests=tests,
         launch=[sys.executable,"-B","-u",str(F/"worker_eff.py"),"<attempt_directory>"],
         environment={k:os.environ[k] for k in ("PYTHONPATH","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE",
             "MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","TMPDIR","CUDA_DEVICE_ORDER")}))
    check(ref(path))
    print("sealed",path,hashfile(path),digest(config),flush=True)


if __name__ == "__main__":
    freeze()
