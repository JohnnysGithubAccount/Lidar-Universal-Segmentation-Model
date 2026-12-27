#!/bin/bash
# Stage 3: joint multi-task. Everything trainable at low LR; pseudo-label open-vocab data stays in the mix with the
# manual SemanticKITTI labels (so closed-set labels do not pull the backbone back). Referring / instruction later.
set -e; source "$(dirname "$0")/_env.sh"
"$PYTHON" -m lidarsegllm.train.run --stage 3 --out "$RUNS/stage3" --init "${INIT:-$RUNS/stage2/final.pt}" --llm-path "$LLM" \
  --kitti-pseudo "$KITTI_PSEUDO" --nusc-pseudo "$NUSC_PSEUDO" --nusc-root "$NUSC_ROOT" \
  --kitti-gt-root "$KITTI_GT_ROOT" --kitti-gt-seqs "${KITTI_GT_SEQS:-00}" \
  --batch-size 1 --accum 8 $NATIVE_TRITON_FLAG "$@"
