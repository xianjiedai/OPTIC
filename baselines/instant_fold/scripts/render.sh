#!/usr/bin/env bash
# Render Instant-Fold's inputs of one suite from OPTIC data by exact replay on the CPU (Mesa EGL, llvmpipe):
# RENDERS/suiteN/episode_XXXXXX.npz (ifold_optic.render). WORKERS processes render in parallel; a rerun continues
# where it stopped. EPISODES (default train,supports): the training episodes and the supports of the benchmark cases.
# Usage: render.sh SUITE DATA RENDERS [EPISODES]   env: PHYSICS_PYTHON, WORKERS (default 8), EGL_VENDOR
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
[[ $# -ge 3 && $1 =~ ^[123]$ ]] || { echo "usage: render.sh SUITE DATA RENDERS [EPISODES]"; exit 2; }
s=$1 data=$2 out=$3/suite$1 episodes=${4:-train,supports} workers=${WORKERS:-8}
: "${PHYSICS_PYTHON:?set PHYSICS_PYTHON to the python of the physics environment (OPTIC README)}"
vendor=${EGL_VENDOR:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}
[[ -f $vendor ]] || { echo "no Mesa EGL vendor file $vendor (Ubuntu: apt install libegl1 libegl-mesa0 libgl1-mesa-dri)"; exit 1; }
mkdir -p "$out"
pids=()
for k in $(seq 0 $((workers - 1))); do
  env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless __EGL_VENDOR_LIBRARY_FILENAMES=$vendor \
    MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES= LP_NUM_THREADS=2 OMP_NUM_THREADS=2 \
    PYTHONPATH=$root/src:$root/baselines/instant_fold${PYTHONPATH:+:$PYTHONPATH} \
    "$PHYSICS_PYTHON" -m ifold_optic.render --suite "$s" --data "$data/suite$s" --output "$out" \
    --episodes "$episodes" --shard "$k/$workers" > "$out/render-$k-of-$workers.log" 2>&1 &
  pids+=($!)
done
status=0
for k in "${!pids[@]}"; do
  wait "${pids[$k]}" || { echo "worker $k failed: $out/render-$k-of-$workers.log"; status=1; }
done
echo "suite $s: $(ls "$out" | grep -c '^episode_.*\.npz$') episode files in $out"
exit $status
