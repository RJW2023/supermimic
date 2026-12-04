#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../../.." && pwd)

output=${1:?Usage: run_fig3a.sh OUTPUT_DIR [imitate-sonic-g1|imitate-sonic-smpl|sonic-g1|sonic-smpl ...]}
shift
if (( $# == 0 )); then
  set -- imitate-sonic-g1 imitate-sonic-smpl sonic-g1 sonic-smpl
fi

dataset=${MOTION_FILE:-"$repo_root/datasets/bones-seed-cci-smoke"}
imitate_ckpt=${IMITATE_SONIC_CHECKPOINT:-"$repo_root/checkpoints/imitate_sonic/step_70000"}
sonic_dir=${SONIC_ONNX_DIR:-"$HOME/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release"}
num_envs=${NUM_ENVS:-4096}
device=${DEVICE:-cuda:0}
limit_args=()
if [[ -n "${CLIP_LIMIT:-}" ]]; then
  limit_args=(--limit "$CLIP_LIMIT")
fi

export TORCH_COMPILE_DISABLE=1
export SUPERMIMIC_BF16_LINEAR=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}

mkdir -p "$output"

for policy in "$@"; do
  case "$policy" in
    imitate-sonic-g1|imitate-sonic-smpl)
      policy_args=(--checkpoint "$imitate_ckpt")
      ;;
    sonic-g1|sonic-smpl)
      policy_args=(--sonic-dir "$sonic_dir" --sonic-control "$script_dir/sonic_control.json")
      ;;
    *)
      printf 'Unknown policy: %s (expected imitate-sonic-g1|imitate-sonic-smpl|sonic-g1|sonic-smpl)\n' "$policy" >&2
      exit 2
      ;;
  esac

  log="$output/$policy.log"
  printf 'Running %s -> %s\n' "$policy" "$log"
  (
    cd "$repo_root"
    uv run --no-sync python -u "$script_dir/evaluate.py" "$policy" \
      --dataset "$dataset" --output "$output" --num-envs "$num_envs" --device "$device" \
      "${limit_args[@]}" "${policy_args[@]}"
  ) >>"$log" 2>&1 || { tail -n 40 "$log"; exit 1; }
  tail -n 1 "$log"
done

sum_args=()
if [[ -n "${CLIP_LIMIT:-}" ]]; then
  sum_args=(--allow-subset)
fi
(
  cd "$repo_root"
  uv run --no-sync python -u "$script_dir/summarize.py" "$output" "${sum_args[@]}"
)
