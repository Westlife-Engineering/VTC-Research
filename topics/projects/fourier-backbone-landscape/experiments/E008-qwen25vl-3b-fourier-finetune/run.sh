#!/usr/bin/env bash
# One fresh process group per attempt. Run under the selected training environment.
# Parse the complete launcher before starting a long-lived torchrun.
{
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:?smoke or train}
ratio=${2:?2/3, 0.75 or 0.5}
offload=${3:?cpu or none}
out=${4:?new output directory}
args=()
case "$mode" in
  smoke) args+=(--probe --max-steps "${STEPS:-5}");;
  train) ;;
  *) exit 2;;
esac
case "$offload" in cpu|none) ;; *) exit 2;; esac
: "${CUDA_VISIBLE_DEVICES:?set idle GPU indices}" "${MANIFEST:?set manifest}" "${IMAGE_ROOT:?set image root}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
world=${#devices[@]}
global=${GLOBAL_BATCH:-128}
micro=${MICRO_BATCH:-1}
((micro >= 1 && global % (world * micro) == 0)) || { echo "global batch must be divisible by world size" >&2; exit 2; }
if [[ "$mode" == train ]]; then
  [[ "$global" == 128 ]] || exit 2
  python "$here/check_assets.py" training_base "${MODEL_DIR:-$HOME/vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8}"
  python - "$MANIFEST" "$IMAGE_ROOT" "$here/data.lock.json" "$ratio" "${CALIBRATION_RECEIPT:-}" <<'CHECK'
import hashlib, json, sys
from pathlib import Path

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

manifest, images, lock = (Path(arg).resolve() for arg in sys.argv[1:4])
report = json.loads((manifest.parent / "acceptance.json").read_text())
if (report["status"] != "passed" or report["source"] != "primary"
    or Path(report["manifest_path"]).resolve() != manifest
    or Path(report["image_root"]).resolve() != images
    or sha256(manifest) != report["manifest_sha256"]
    or sha256(lock) != report["data_lock_sha256"]
    or report["row_counts"]["single_image"] < 600000):
    raise SystemExit("Full training requires the accepted, pinned primary training manifest")
if sys.argv[4] != "2/3":
    if not sys.argv[5]:
        raise SystemExit("Stage 2 requires CALIBRATION_RECEIPT from the accepted 2/3 evaluation")
    receipt = json.loads(Path(sys.argv[5]).read_text())
    tasks = receipt["tasks"]
    if (receipt["experiment"] != "E008" or receipt["reference_ratio"] != "2/3"
        or receipt["manifest_sha256"] != report["manifest_sha256"] or receipt["passed"] is not True
        or set(tasks) != {"ocrbench", "docvqa_val", "textvqa_val", "mme"}
        or not all(task["passed"] is True for task in tasks.values())):
        raise SystemExit("Calibration did not release all four tasks for this data manifest")
CHECK
fi
precision=${PRECISION:-fp16}
case "$precision" in fp16|bf16) ;; *) exit 2;; esac
stage=${DS_STAGE:-3}
case "$stage" in 2|3) ;; *) echo "DS_STAGE must be 2 or 3" >&2; exit 2;; esac
case "${GROUP_BY_LENGTH:-0}" in
  0) ;;
  1) : "${LENGTH_CACHE:?set the precomputed length cache}"; args+=(--length-cache "$LENGTH_CACHE");;
  *) echo "GROUP_BY_LENGTH must be 0 or 1" >&2; exit 2;;
esac
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(realpath "$out")
python - "$offload" "$out/ds.json" "$precision" "$stage" "${ZERO_SUBGROUP:-}" <<'PY'
import json, os, sys
offload, path, dtype, stage, subgroup = sys.argv[1:]
fast = (dtype == "bf16" and offload == "none")
def env_int(name, default):
    v = os.environ.get(name, "")
    return int(v) if v else default
def env_bool(name, default):
    v = os.environ.get(name, "").lower()
    return v in ("1", "true", "yes") if v else default
if stage == "2":
    zero = dict(stage=2, allgather_partitions=True, allgather_bucket_size=200000000,
                reduce_scatter=True, reduce_bucket_size=200000000,
                overlap_comm=True, contiguous_gradients=True)
else:
    zero = dict(
        stage=3,
        overlap_comm=env_bool("DS_OVERLAP_COMM", fast),
        contiguous_gradients=True,
        reduce_bucket_size=env_int("DS_REDUCE_BUCKET", 50000000 if fast else 5000000),
        stage3_prefetch_bucket_size=env_int("DS_PREFETCH_BUCKET", 50000000 if fast else 5000000),
        stage3_param_persistence_threshold=env_int("DS_PERSIST_THRESHOLD", 100000 if fast else 10000),
        stage3_max_live_parameters=env_int("DS_MAX_LIVE_PARAMS", 200000000 if fast else 40000000),
        stage3_max_reuse_distance=env_int("DS_MAX_REUSE_DIST", 200000000 if fast else 40000000),
        stage3_gather_16bit_weights_on_model_save=True,
    )
    if subgroup:
        zero["sub_group_size"] = int(subgroup)
        if int(subgroup) <= 0: raise ValueError("ZERO_SUBGROUP must be positive")
if offload == "cpu":
    zero["offload_optimizer"] = {"device": "cpu", "pin_memory": env_bool("DS_PIN_MEMORY", False)}
cfg=dict(zero_optimization=zero,train_micro_batch_size_per_gpu="auto",train_batch_size="auto",
         gradient_accumulation_steps="auto",gradient_clipping="auto",
         fp16=dict(enabled=dtype=="fp16",loss_scale=0,initial_scale_power=12,hysteresis=1,
                   loss_scale_window=1000,min_loss_scale=1),bf16=dict(enabled=dtype=="bf16"),
         zero_allow_untested_optimizer=True)
with open(path,"w") as out: json.dump(cfg,out,indent=2)
PY
if [[ -n "${RESUME:-}" ]]; then args+=(--resume-from-checkpoint "$RESUME"); fi
mkdir "$out/source"
cp "$here"/{fourier_training.py,train.py,export_weights.py,verify_training.py,gpu_metrics.py,run.sh} "$out/source/"
cmd=(python -m torch.distributed.run --standalone --nproc_per_node="$world" "$out/source/train.py"
     --model-dir "${MODEL_DIR:-$HOME/vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8}"
     --train-manifest "$MANIFEST" --image-root "$IMAGE_ROOT" --output-dir "$out" --deepspeed "$out/ds.json"
     --ratio "$ratio" --precision "$precision" --epochs 2 --micro-batch-size "$micro"
     --gradient-accumulation-steps "$((global/(world*micro)))" --min-pixels 200704 --max-pixels 1806336
     --max-seq-length 128000 --workers "${WORKERS:-0}" "${args[@]}")
printf 'CUDA_VISIBLE_DEVICES=%q ' "$CUDA_VISIBLE_DEVICES" > "$out/command.sh"
printf '%q ' "${cmd[@]}" >> "$out/command.sh"
sha256sum "$out/source/"* "$MANIFEST" "$out/ds.json" > "$out/inputs.sha256"
if [[ ${GROUP_BY_LENGTH:-0} == 1 ]]; then
    sha256sum "$LENGTH_CACHE" >> "$out/inputs.sha256"
fi
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv > "$out/devices.csv"
# Collect the allocated devices only. Preserve torchrun's exit status and release the sampler.
date +%z > "$out/gpu-utc-offset"
gpu_fields=timestamp,index,uuid,pci.bus_id,pstate,temperature.gpu,fan.speed,power.draw,power.limit,clocks.current.sm,clocks.current.memory,utilization.gpu,utilization.memory,memory.used,memory.total,pcie.link.gen.current,pcie.link.width.current,clocks_throttle_reasons.active
interval=1
if [[ "$mode" == train ]]; then interval=15; fi
python "$out/source/gpu_metrics.py" "$out" --sample-cards "$CUDA_VISIBLE_DEVICES" --interval "$interval" &
board_sampler=$!
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu="$gpu_fields" --format=csv,nounits --loop-ms="$((interval*1000))" > "$out/gpu-telemetry.csv" &
sampler=$!
stop_sampler() {
  kill "$sampler" "$board_sampler" 2>/dev/null || true
  wait "$sampler" "$board_sampler" 2>/dev/null || true
}
trap stop_sampler EXIT
"${cmd[@]}"
exit 0
}
