#!/bin/bash
# Stage 2: vision-language alignment + localization. Encoder from stage 1 stays trainable at a low LR (2e-5); VAT + LoRA + decoder train.
# Open-vocab masks with VLM names + per-view captions (nuScenes pseudo-labels).
set -e; source "$(dirname "$0")/_env.sh"
"$PYTHON" -m lidarsegllm.train.run --stage 2 --out "$RUNS/stage2" --init "${INIT:-$RUNS/stage1/final.pt}" --llm-path "$LLM" \
  --kitti-pseudo "$KITTI_PSEUDO" --nusc-pseudo "$NUSC_PSEUDO" --nusc-root "$NUSC_ROOT" \
  --batch-size 1 --accum 8 $NATIVE_TRITON_FLAG "$@"
