#!/usr/bin/env bash
# Each invocation gets a new workspace. Model files are read offline.
set -euo pipefail
umask 077
mode=${1:-final}
case "$mode" in
  final|all) ;;
  *) echo "Usage: bash run.sh [final|all]" >&2; exit 2 ;;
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
"${py[@]}" core.py
"${py[@]}" control.py main
"${py[@]}" campaign.py base --time main

# Required by the original harness when creating its unused alternate path.
# The installed exact implementations replace it for every denoising step.
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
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
measure xconfirm.py xnext xtracelast.py
echo "Completed in $work/results"
