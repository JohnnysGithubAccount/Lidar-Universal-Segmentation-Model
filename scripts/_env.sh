# Shared settings for the stage scripts. Override any of these in your shell before calling them.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PL="${PL:-/home/anda/Storage/ssd/johnny/experiment/pseudo_labels}"             # pseudo_labels project
PYTHON="${PYTHON:-python}"                                                      # env with torch, spconv, transformers>=4.57,<5, peft, clip
LLM="${LLM:-$PL/inits/qwen3vl/Qwen3-VL-4B-Instruct}"
KITTI_PSEUDO="${KITTI_PSEUDO:-$PL/wkdrs/kitti_full/00}"
NUSC_PSEUDO="${NUSC_PSEUDO:-$PL/wkdrs/batch10_final_v7}"
NUSC_ROOT="${NUSC_ROOT:-$PL/datas/nuscenes_mini}"
KITTI_GT_ROOT="${KITTI_GT_ROOT:-$PL/datas/semantic_kitti/dataset/sequences}"
RUNS="${RUNS:-$ROOT/runs}"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# torch>=2.14 native Triton ops need a C compiler; this machine has none.
NATIVE_TRITON_FLAG="${NATIVE_TRITON_FLAG:---disable-native-triton}"
