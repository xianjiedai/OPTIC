#!/usr/bin/env bash
# Train one BPP model: train.sh SUITE MODEL OUT [hydra overrides...]
#   MODEL match, object or location: the rule's training pairs; unified: the object and location pairs together,
#   with BPP's encoder plus a mode embedding (bpp_optic.mode_encoder; object 0, location 1); two_demo (Suites 1 and
#   2): two supports per prompt, concatenated in time (training_pairs_two_demo.json), no mode input.
# Environment:
#   DATA_ROOT  scripts/prepare.sh output (default runs/bpp/data of the repository): suite<N>_train, suite<N>_two_demo
#   NPROC=N    (default 1) trains on N GPUs of CUDA_VISIBLE_DEVICES with accelerate, same global batch and schedule
#              (bpp_optic.train); MASTER_PORT (default 29500) must differ between models launched at once
#   SEED=S     sets training.seed (initialization, augmentation, diffusion noise, batch order) and task.dataset.seed
#              (which targets and timesteps share a batch); unset, both are 0
#   ZERO_STATE=all / ZERO_IMAGE=all  input ablations: zero ee_pos, ee_ori, gripper_states / black both cameras in the
#              support prompt and in every observation; the checkpoint records them and the policy server applies them
# OUT gets checkpoints/latest.ckpt (the EMA weights after the last pass), train.log and .hydra/ (the config).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
(( $# >= 3 )) || { sed -n '2,16p' "$0"; exit 2; }
suite=$1 model=$2 out=$(absolute "$3"); shift 3
data_root=$(absolute "${DATA_ROOT:-$OPTIC_ROOT/runs/bpp/data}")
case $suite:$model in
  [123]:match|[123]:object|[123]:location|[123]:unified) data_root=$data_root/suite${suite}_train ;;
  [12]:two_demo) data_root=$data_root/suite${suite}_two_demo ;;
  *) echo "unknown suite $suite or model $model (two_demo: Suites 1 and 2)"; exit 2 ;;
esac
[[ -f $data_root/pairs.json ]] || { echo "$data_root/pairs.json is missing; run scripts/prepare.sh first"; exit 1; }
[[ -e $out/checkpoints ]] && { echo "$out already has checkpoints; choose a new directory"; exit 1; }
# BPP's periodic action-MSE log (training.sample_every) prompts per episode through its own dataloader, with one
# support and no mode id; it only logs (checkpoints follow train_loss), so unified and two_demo skip it.
[[ $model == unified ]] && set -- model.obs_encoder._target_=bpp_optic.mode_encoder.ModePairPromptObsEncoder \
  +model.obs_encoder.num_modes=2 training.sample_every=-1 "$@"
[[ $model == two_demo ]] && set -- task.dataset.supports_per_prompt=2 training.sample_every=-1 "$@"
[[ -n ${SEED:-} ]] && set -- training.seed=$SEED task.dataset.seed=$SEED "$@"
[[ -n ${ZERO_IMAGE:-} ]] && set -- task.dataset.zero_image=$ZERO_IMAGE "$@"
[[ -n ${ZERO_STATE:-} ]] && set -- task.dataset.zero_state=$ZERO_STATE "$@"
launch=("$BPP_PY" -m bpp_optic.train)
if (( ${NPROC:-1} > 1 )); then
  launch=("$BPP_PY" -m accelerate.commands.launch --multi_gpu --num_processes "$NPROC" --num_machines 1
          --mixed_precision bf16 --dynamo_backend no --main_process_port "${MASTER_PORT:-29500}" -m bpp_optic.train)
fi
mkdir -p "$out"
cd "$out"
exec "${launch[@]}" task=optic_suite$suite task.condition=$model task.data_root=$data_root hydra.run.dir="$out" "$@"
