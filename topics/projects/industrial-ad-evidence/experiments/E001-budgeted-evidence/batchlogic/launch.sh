#!/usr/bin/env bash
set -eu
tag=$1
mode=$2
shift 2
case "$mode" in
 freeze) opts=(--cpu --kind analysis) ;;
 score) opts=(--cpu --kind score-only) ;;
 read) opts=(--gpu-count 2 --kind evaluation --wait 180) ;;
 *) exit 2 ;;
esac
exec ./run --tag "$tag" --manifest-path "$HOME/vtc-assets/datasets/industrial/MMAD/.verification/manifest.jsonl" \
  --split mmad --model Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5 "${opts[@]}" "$@"
