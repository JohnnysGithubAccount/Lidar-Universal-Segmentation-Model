#!/bin/bash
# Stage 1: backbone pretraining, LLM-free. Class-agnostic objectness only (no class names, no CLIP head).
# Extra args are passed through, e.g.  scripts/train_stage1.sh --max-steps 100
set -e; source "$(dirname "$0")/_env.sh"
"$PYTHON" -m lidarsegllm.train.run --stage 1 --out "$RUNS/stage1" \
  --kitti-pseudo "$KITTI_PSEUDO" --nusc-pseudo "$NUSC_PSEUDO" --nusc-root "$NUSC_ROOT" \
  --batch-size 2 --accum 4 $NATIVE_TRITON_FLAG "$@"
