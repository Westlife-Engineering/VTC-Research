#!/usr/bin/env bash
# From the activated training venv. All invocations require Tier 3 authorization.
set -euo pipefail
stage=${1:?stage1, stage2 or merge}
export BUDGET=${2:?256 or 64}
case "$BUDGET" in 256|64) ;; *) exit 2 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
export LLAVA_SRC="${LLAVA_SRC:-$HOME/vtc-assets/baseline-sources/gpu41-official/LLaVA}"
export PYTHONPATH="$LLAVA_SRC:$here/../E002-llava-fourier-budget-sweep${PYTHONPATH:+:$PYTHONPATH}"
export CLIP_DIR="$HOME/vtc-assets/models-by-rev/openai/clip-vit-large-patch14-336@ce19dc912ca5"
base="$HOME/vtc-assets/cache/hf-hub/models--lmsys--vicuna-13b-v1.5/snapshots/c8327bf999adbd2efe2e75f6509fa01436100dc2"
data=${DATA_ROOT:-$HOME/vtc-assets/training/playground/data}
root=${OUTPUT_ROOT:-$HOME/vtc-runs/E007}
export HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?select a four-card NUMA group or all eight}
case "$CUDA_VISIBLE_DEVICES" in
    0,1,2,3|4,5,6,7) cards=4 ;;
    0,1,2,3,4,5,6,7) cards=8 ;;
    *) echo "Unknown gpu41 group" >&2; exit 2 ;;
esac
micro_bs=${MICRO_BS:-1}
[[ "$micro_bs" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid MICRO_BS: $micro_bs" >&2; exit 2; }
step_batch=$((cards * micro_bs))
(( 256 % step_batch == 0 )) || { echo "256 must be divisible by cards*MICRO_BS ($step_batch)" >&2; exit 2; }
grad_accum=$((256 / step_batch))
checkpoint=(--save_strategy epoch --save_total_limit 2)
if [[ -n ${SMOKE_STEPS:-} ]]; then
    [[ "$SMOKE_STEPS" =~ ^[0-9]+$ && "$SMOKE_STEPS" -ge 20 && "$SMOKE_STEPS" -le 50 ]]
    root="$root/smoke-$SMOKE_STEPS"
    checkpoint=(--max_steps "$SMOKE_STEPS" --save_strategy steps --save_steps 10 --save_total_limit 2)
fi
out="$root/Fourier-LLaVA-13B-$BUDGET"
if [[ -n ${SMOKE_STEPS:-} ]]; then
    stage1_dir="$out/stage1-bs${micro_bs}"
else
    stage1_dir="$out/stage1"
fi
adapter="$out/llava-13b-${cards}gpu-bs${micro_bs}-lora"
case "$stage" in
    merge)
        test -s "$adapter/non_lora_trainables.bin"
        CUDA_VISIBLE_DEVICES="" python "$here/merge.py" --model-path "$adapter" --model-base "$base" \
            --save-model-path "$out/${SMOKE_STEPS:+${cards}gpu-bs${micro_bs}/}Fourier-LLaVA-v1.5-13B-$BUDGET"
        exit ;;
    stage1)
        [[ "$cards" == 4 && -z ${STOP_AFTER:-} ]]
        args=(--version plain --data_path "$data/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json"
              --image_folder "$data/LLaVA-Pretrain/images" --tune_mm_mlp_adapter True
              --learning_rate 1e-3 --num_train_epochs 1 --output_dir "$stage1_dir")
        checkpoint=(--save_strategy no)
        if [[ -n ${SMOKE_STEPS:-} ]]; then checkpoint+=(--max_steps "$SMOKE_STEPS"); fi ;;
    stage2)
        if [[ -n ${SMOKE_STEPS:-} ]]; then
            projector=${PROJECTOR_PATH:?smoke stage2 requires explicit PROJECTOR_PATH to the selected stage1 mm_projector.bin}
        else
            projector=${PROJECTOR_PATH:-$stage1_dir/mm_projector.bin}
        fi
        test -s "$projector"
        if [[ -n ${STOP_AFTER:-} ]]; then
            [[ -n ${SMOKE_STEPS:-} && "$STOP_AFTER" =~ ^[0-9]+$ && "$STOP_AFTER" -gt 0 && "$STOP_AFTER" -lt "$SMOKE_STEPS" ]]
        fi
        args=(--version v1 --data_path "$data/llava_v1_5_mix665k.json" --image_folder "$data"
              --image_aspect_ratio pad --group_by_modality_length True
              --pretrain_mm_mlp_adapter "$projector" --lora_enable True --lora_r 128 --lora_alpha 256
              --mm_projector_lr 2e-5 --learning_rate 2e-4 --num_train_epochs 2 --output_dir "$adapter") ;;
    *) exit 2 ;;
esac
exec python -m torch.distributed.run --standalone --nproc_per_node "$cards" "$here/train.py" \
    --deepspeed "$LLAVA_SRC/scripts/zero3.json" --model_name_or_path "$base" \
    --vision_tower openai/clip-vit-large-patch14-336 --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 --mm_use_im_start_end False --mm_use_im_patch_token False \
    --bf16 True --tf32 True --bits 16 --optim adamw_torch --gradient_checkpointing True \
    --seed 42 --per_device_train_batch_size "$micro_bs" --gradient_accumulation_steps "$grad_accum" \
    --model_max_length 2048 --weight_decay 0 --warmup_ratio 0.03 --lr_scheduler_type cosine \
    --logging_steps 1 --logging_nan_inf_filter False --evaluation_strategy no \
    --dataloader_num_workers 4 --lazy_preprocess True --report_to none \
    "${args[@]}" "${checkpoint[@]}"
