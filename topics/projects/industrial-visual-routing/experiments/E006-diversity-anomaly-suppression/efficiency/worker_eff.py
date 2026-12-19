"""Single-GPU child. One UUID, one PID, no profiler in any measured process."""
import gzip
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from common_eff import *
from common6 import check_image
from matrix import CORES, NODES
from gatecheck import checked, exact, proof, read_oracle, corrupt_tests


def placement(request):
    import torch, pynvml as nv
    i = request["index"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == request["devices"][str(i)]
    assert request["affinity"] == CORES[i] == sorted(os.sched_getaffinity(0))
    assert all(Path(f"/sys/devices/system/cpu/cpu{j}/node{NODES[i]}").is_dir() for j in CORES[i])
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 3090"
    assert not torch.distributed.is_initialized() and torch.__version__ == "2.4.1+cu121"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.empty(1, device="cuda")
    import measure
    watch = measure.Watch(os.environ["CUDA_VISIBLE_DEVICES"])
    assert int(nv.nvmlDeviceGetIndex(watch.h)) == i
    print("exclusive", i, watch.read(), time(), flush=True)
    return watch


def engine(asset):
    import torch, transformers
    from transformers import modeling_utils as hf
    import online
    from shared import specs, engine as base
    import s2prune.qwen as q
    assert hashfile(base.__file__) == ENGINE and Path(base.__file__).parent == SNAP/"shared"
    assert transformers.__version__ == "4.49.0" and not torch.autograd._profiler_enabled()
    model_dir = specs.MODELS["7B"]
    index = load(model_dir/"model.safetensors.index.json")["weight_map"]
    old = hf.load_state_dict
    reads = []
    def capture(checkpoint_file, *args, **kwargs):
        f = Path(checkpoint_file)
        assert f.parent.resolve() == model_dir.resolve() and f.name in asset["shards"]
        state = old(checkpoint_file, *args, **kwargs)
        assert set(state) == {k for k,v in index.items() if v == f.name}
        record = asset["files"][str(model_dir/f.name)]
        assert f.stat().st_size == record["bytes"]
        reads.append(dict(**record, tensors=len(state)))
        return state
    with patch.object(hf, "load_state_dict", capture):
        obj = online.Engine("7B", seed=42)
    assert hf.load_state_dict is old and {Path(r["path"]).name for r in reads} == set(asset["shards"])
    assert specs.REV["7B"] == REV and len(reads) == 5
    assert obj.device == torch.device("cuda:0") and obj.model.config.image_token_id == 151655
    assert all(p.device == obj.device for p in obj.model.parameters())
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    assert all(b.device == obj.device for b in obj.model.buffers())
    assert not obj.model.training and obj.layers == 28
    assert torch.cuda.device_count() == 1
    records = dict(shards=reads, tensors=sum(i["tensors"] for i in reads), device=str(obj.device),
          map=getattr(obj.model, "hf_device_map", None), modules=[ref(f.__file__) for f in (q, base, hf)],
          parameter_bytes=sum(p.nbytes for p in obj.model.parameters()), n_layers=obj.layers,
          parameter_dtype=dict(Counter(str(p.dtype) for p in obj.model.parameters())),
          vision=type(obj.model.visual.blocks[0].attn).__name__, lm=type(obj.lm.layers[0].self_attn).__name__,
          eos=sorted(obj.end), answers=obj.answer, backend=obj.model.config._attn_implementation,
          training=obj.model.training, intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
          matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
          driver=command("nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],"--query-gpu=driver_version",
                         "--format=csv,noheader"), torch=torch.__version__, transformers=transformers.__version__)
    return obj, records


def verify_one(router, s, image, a, fixed, watch, reference, clean=False, segmented=False):
    import torch
    import measure as e4
    from online import forward, public_input
    from timed import parts
    model = router.engine
    counter = [0]*29
    handles = []
    if not clean:
        def tower(module, args):
            counter[0] += 1
        handles.append(model.model.visual.register_forward_pre_hook(tower))
        for j, layer in enumerate(model.lm.layers, 1):
            def pre(module, args, kwargs, j=j):
                hidden = args[0] if args else kwargs["hidden_states"]
                if hidden.shape[1] > 1:
                    counter[j] += 1
            handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
    sample = public_input(s)
    before = watch.read()
    clk = e4.Clock(segmented)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    try:
        clk.mark("start")
        row = forward(router, sample, image, a, fixed, clk, trace=not clean)
    finally:
        for handle in handles:
            handle.remove()
    after = watch.read()
    duration = perf_counter()-t0
    assert not handles or counter == [1]*29
    assert not any(b._forward_hooks for b in router.vi.blocks)
    assert not any(b._forward_pre_hooks for b in model.lm.layers)
    product = s["source"]+"/"+s["category"]
    cut = router.host.cuts[product,a]
    alarm = exact(row,reference,a,fixed,cut,model.end,not clean)
    key = proof(row, s, a, fixed, cut)
    if segmented:
        row.update(wall_parts=parts(clk),event_parts=parts(clk,True))
    if not clean and a != "D":
        assert reference["library"] == load_asset()["banks"][product]["sha256"]
    row.update(id=s["id"], method=a, fixed=fixed, alarm=alarm, proof=key, before=before, after=after,
               forward_counts=counter if not clean else None, elapsed=duration,
               peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
               path="segments" if segmented else ("main" if clean else "trace"))
    return row


def verify(router, request, folder, samples, watch):
    from shared.engine import cpu
    plan = load(checked("schedule.json"))
    ref_rows = read_oracle()
    assert request["stage"] in ("smoke", "accept")
    smoke = request["stage"] == "smoke"
    targets = plan["dev"] if smoke else (plan["cohort"]+plan["extra"])[request["shard"]::request["parts"]]
    discrepancies, records = [], []
    start = time()
    with gzip.open(folder/"checks.jsonl.gz", "xb", compresslevel=1) as out:
        for j, sid in enumerate(targets):
            s, reference = samples[sid], ref_rows[sid]
            assert s["split"] == ("dev" if smoke else "test")
            with check_image(s) as image:
                for a in plan["checks"][sid]:
                    fixed_lengths = ((1,16,64) if (not smoke and sid == plan["fixed"])
                                    or (smoke and j == 0 and a in ("D", PRIMARY)) else ())
                    previous = []
                    for n in (0,*fixed_lengths):
                        try:
                            row = verify_one(router,s,image,a,n,watch,reference)
                            if smoke and j == 0 and a == PRIMARY and n == 0:
                                discrepancies = corrupt_tests(row, reference, a)
                            if smoke and j == 0 and a in ("D", PRIMARY) and n == 0:
                                for segmented in (False, True):
                                    current = verify_one(router,s,image,a,n,watch,reference,True,segmented)
                                    assert current["proof"] == row["proof"]
                                    out.write(encode(cpu(current))+b"\n")
                            answer = row["generated_ids"]
                            length = min(len(previous), len(answer))
                            assert answer[:length] == previous[:length]
                            if len(answer) > len(previous):
                                previous = answer
                            out.write(encode(cpu(row))+b"\n")
                            records.append((sid,a,n))
                        except Exception:
                            print("failure",sid,a,n,flush=True)
                            raise
            out.flush()
            if j % 5 == 0 or j+1 == len(targets):
                print("checked", j+1, len(targets), len(records), sid, round(time()-start,2), flush=True)
    assert len(set(records)) == len(records)
    return dict(start=start, end=time(), n=len(records), raw=ref(folder/"checks.jsonl.gz"),
                negative=discrepancies, images=len(targets), profiler=False)


from functools import lru_cache


@lru_cache(None)
def load_asset():
    return load(U/"assets.json")


def main():
    start = time()
    folder = Path(sys.argv[1])
    assert folder.parent == U/"attempts" and hashfile(folder/"request.json") == os.environ["JOB_LOCK"]
    req = load(folder/"request.json")
    assert req["run_id"] == folder.name and req["parent"] == U.name and platform.node() == "gpu41"
    assert req["stage"] in ("smoke","accept","main","segments","flops")
    from lock_eff import check
    check(req["lock"])
    watch = placement(req)
    import torch
    from online import Router, Host
    data = load_asset()
    now = time()
    model, details = engine(data["snapshot"])
    model_sec = time()-now
    print("loaded",time(),model_sec,flush=True)
    spec = req["job"]
    methods = spec["labels"] if spec else ARM
    constants = load(checked("products.json"))
    bank = Host(methods,data["banks"],constants)
    router = Router(model,bank)
    assert router.inv_hash == "6e4f2bbdcccc1260d5a67992c1f25b35968b4cceba35845b2be83773ee8420bd"
    assert torch.get_num_threads() == 2
    samples = {s["id"]:s for d in DS for s in load(R/"inputs"/(d+".json"))
               if s["split"] == ("dev" if req["stage"]=="smoke" else "test")}
    assert all(s["prompt"] == p.PROMPT for s in samples.values())
    system = dict(pid=os.getpid(), request=os.environ["JOB_LOCK"], utc=start, model=details, loaded_s=model_sec,
                  host=bank.meta, gpu_permutation_bytes=router.inv_bytes, gpu_permutation_hash=router.inv_hash,
                  affinity=sorted(os.sched_getaffinity(0)), uuid=watch.uuid, watch=watch.read(),
                  gpu_before=torch.cuda.memory_allocated(), memory_status=Path("/proc/self/status").read_text())
    put(folder/"ready.json", system, pretty=True)
    print("ready",bank.meta["pinned_bytes"],bank.meta["seconds"],time(),flush=True)
    if req["stage"] in ("smoke","accept"):
        result = verify(router,req,folder,samples,watch)
    elif req["stage"] == "flops":
        from cost import count
        result = count(router,req,folder,samples,watch)
    else:
        from timed import paired
        result = paired(router,req,folder,samples,watch)
    result.update(pid=os.getpid(), uuid=watch.uuid, request=os.environ["JOB_LOCK"], ready=hashfile(folder/"ready.json"))
    put(folder/"done.json", result, pretty=True)
    print("done",time(),result["n"],flush=True)


if __name__ == "__main__":
    main()
