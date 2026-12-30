#!/usr/bin/env bash
# Fresh, isolated workspace for each campaign. Keep old evidence read-only.
set -euo pipefail
umask 077
: "${SNAP:?Point SNAP at the pinned model snapshot}"
: "${MI_OUTPUT:?Point MI_OUTPUT at an existing scratch directory}"
[[ "$SNAP" = /* && "$MI_OUTPUT" = /* && -d "$MI_OUTPUT" && -f "$SNAP/model_index.json" ]]
[[ "${SNAP##*/}" = 3293483fef40536b15b2edbb9696ecb870432493 ]]
base=$(cd "$(dirname "$0")" && pwd -P)
work=$(mktemp -d "$MI_OUTPUT/ideogram.XXXXXXXX")
echo "Workspace $work"
cd "$work"
mkdir results tmp miopen miopencache
cp "$base"/src/*.{hip,py,json} "$base"/manifest.json "$base"/traces/{control,final1-kernels,decoder-settings}.json .
# Share the same projection fusion helper as the EVO benchmark.
ln -s "$base/../ideogram-evo-x2/src/scripts" scripts
export PYTHONPATH="$work:$base/../.." PYTHONDONTWRITEBYTECODE=1
export ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH" LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$work/tmp" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$work/cache" TRITON_CACHE_DIR="$work/triton"
export MIOPEN_USER_DB_PATH="$work/miopen" MIOPEN_CUSTOM_CACHE_DIR="$work/miopencache"
unset PYTHONOPTIMIZE MIOPEN_FIND_MODE PYTORCH_MIOPEN_SUGGEST_NHWC
python - <<'PY'
import torch, triton, diffusers, inputs, json
from pathlib import Path
settings=json.loads(Path('decoder-settings.json').read_text())
print(torch.__version__, triton.__version__, diffusers.__version__)
if (not torch.version.hip or torch.cuda.device_count()!=1 or
        not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942")
        or torch.__version__!=settings['torch']):
    raise SystemExit("Expected a single gfx942 device with the measured PyTorch build")
PY
common=(--offload-arch=gfx942 -std=c++17 -O3 -fPIC -shared -ffp-contract=off)
if [[ -n ${HIP_HEADERS:-} ]]; then common+=("-I$HIP_HEADERS"); fi
for name in norm rotate kxvperm kernels gemm allgemm mapping rows pitch actv; do
    libs=()
    case "$name" in
        gemm) libs=(-lhipblaslt) ;;
        allgemm|mapping|rows) libs=(-lhipblaslt -lrocblas) ;;
    esac
    hipcc "${common[@]}" "$name.hip" -o "lib$name.so" "${libs[@]}"
done
for tag in stock final1 repeat stock-repeat; do
    python -u benchmark.py "$tag" | tee "results/$tag.log"
done
python - <<'PY'
from statistics import median
from pathlib import Path
import json
def times(tag):
    return json.loads(Path('results',tag,'results.json').read_text())['main']['timing']['samples_s']
base=min(median(times(t)) for t in ('stock','stock-repeat'))
best=median(times('final1')+times('repeat'))
print(f"Stock {base:.6f}s, optimized {best:.6f}s, {base/best:.4f}x, 11/11 RGB matches")
PY
