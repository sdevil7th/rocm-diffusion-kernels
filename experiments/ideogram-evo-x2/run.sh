#!/usr/bin/env bash
# Each invocation gets a new workspace. Model files are read offline.
set -euo pipefail
umask 077
mode=${1:-selective}
case "$mode" in
  final|all|selective|overlap) ;;
  *) echo "Usage: bash run.sh [final|all|selective|overlap]" >&2; exit 2 ;;
esac
: "${VENV:?Set VENV to the absolute path of a Python 3.12 ROCm environment}"
: "${SNAP:?Set SNAP to the absolute path of the pinned local model snapshot}"
: "${EVO_OUTPUT:?Set EVO_OUTPUT to an existing scratch directory}"
[[ "$SNAP" = /* && "$VENV" = /* && "$EVO_OUTPUT" = /* ]]
[[ "${SNAP##*/}" = 3293483fef40536b15b2edbb9696ecb870432493 ]]
[[ -x "$VENV/bin/python" && -f "$SNAP/model_index.json" && -d "$EVO_OUTPUT" ]]
base=$(cd "$(dirname "$0")" && pwd -P)
work=$(mktemp -d "$EVO_OUTPUT/ideogram.XXXXXXXX")
echo "Output directory: $work"
cd "$work"
for file in "$base"/src/*.py "$base"/src/*.hip "$base"/src/scripts; do
  ln -s "$file" .
done
mkdir results tmp cache hf pkg miopen miopencache learnq
cp "$base/traces/records/stack.json" results/stack.json
export PATH="$VENV/bin:/opt/rocm/bin:$PATH"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME="$work/hf"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" UV_CACHE_DIR="$work/pkg"
export TORCHINDUCTOR_CACHE_DIR="$work/inductor" TRITON_CACHE_DIR="$work/triton"
export MIOPEN_USER_DB_PATH="$work/miopen" MIOPEN_CUSTOM_CACHE_DIR="$work/miopencache"
export MIOPEN_FIND_MODE=2 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$work" PYTHONDONTWRITEBYTECODE=1
export ROCM_PATH=/opt/rocm LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PYTHONOPTIMIZE TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL
py=("$VENV/bin/python" -Bu)
"${py[@]}" "$base/preflight.py"
common=(--offload-arch=gfx1151 -O3 -fPIC -shared)
if [[ -n "${HIP_HEADERS:-}" ]]; then common+=("-I$HIP_HEADERS"); fi
compile_units() {
  local unit
  for unit in "$@"; do
    hipcc "${common[@]}" -ffp-contract=off "$unit.hip" -o "lib$unit.so"
  done
}
compile_units xmean xstride2
hipcc "${common[@]}" xq4.hip -o libxq4.so
hipcc "${common[@]}" xpf3.hip -o libxpf3.so
if [[ "$mode" == all ]]; then
  compile_units xfuse xout xstride
  hipcc "${common[@]}" xsg.hip -o xsg.so
  hipcc "${common[@]}" xvqr.hip -o libxvqr.so
fi

# Generate stock PNGs here. No reference images or cached latents are inputs.
if [[ "$mode" != final && "$mode" != overlap ]]; then
  hipcc "${common[@]}" selectq.hip -o libselectq.so
  P="$work" "${py[@]}" iqk.py
fi
if [[ "$mode" == overlap ]]; then
  # Screen the hardware-specific solution IDs before running the full model.
  src="$base/src/overlap"
  export X="$work/results" P="$work" tag=widened
  export PYTHONPATH="$src:$work:$base/../.."
  hipcc "${common[@]}" selectq.hip -o libselectq.so
  for unit in q1 v0 rotate wide; do
    hipcc "${common[@]}" "$src/$unit.hip" -o "$X/$unit.so"
  done
  hipcc "${common[@]}" "$src/xrow.hip" -L/opt/rocm/lib -l:librocblas.so.5 -o xrow.so
  hipcc "${common[@]}" "$src/slab.hip" -L/opt/rocm/lib -l:librocblas.so.5 -o "$X/slab.so"
  "${py[@]}" "$src/widened.py"
fi
"${py[@]}" core.py
"${py[@]}" control.py main
if [[ "$mode" != selective && "$mode" != overlap ]]; then
  "${py[@]}" campaign.py base --time main
fi

# Required by the original harness when creating its unused alternate path.
# The installed exact implementations replace it for every denoising step.
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
if [[ "$mode" == overlap ]]; then
  tag=endtoend "${py[@]}" "$src/final50.py" overlap gn pace
  "${py[@]}" "$base/compare_rgb.py" results/base results/overlap
fi
measure() {
  local script=$1 variant=$2 trace=$3
  "${py[@]}" "$script" "$variant" panel
  "${py[@]}" "$script" "$variant" poster
  "${py[@]}" "$base/compare_rgb.py" results/base "results/$variant"
  "${py[@]}" "$trace"
}
if [[ "$mode" == all ]]; then
  "${py[@]}" campaign.py clean12 --require-exact
  "${py[@]}" campaign.py clean12 --require-exact --time main
  "${py[@]}" "$base/compare_rgb.py" results/base results/clean12
  measure xfinal.py xwin xtrace.py
  measure xqual.py xpro xtraceplus.py
fi
if [[ "$mode" != selective && "$mode" != overlap ]]; then
  measure xconfirm.py xnext xtracelast.py
fi
if [[ "$mode" != final && "$mode" != overlap ]]; then
  "${py[@]}" selective.py panel
  "${py[@]}" "$base/compare_rgb.py" results/base results/selective
  "${py[@]}" selective.py poster
fi
echo "Completed in $work/results"
