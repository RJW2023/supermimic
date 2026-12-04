# Fig. 3(a) Evaluation Protocol (`imitate_sonic` & Public GEAR-SONIC)

This directory contains the reproducible **Fig. 3(a)** vectorized full-clip tracking evaluation protocol (from CCI `/mnt/afs/supermimic_ws/fig3a_eval`), cleaned up for `rl-project` to evaluate:

- **`imitate-sonic-g1`**: Joint `imitate_sonic` checkpoint evaluated through its G1 (`motion`) encoder (`640 → 32`)
- **`imitate-sonic-smpl`**: Joint `imitate_sonic` checkpoint evaluated through its human (`smpl`) encoder (`780 → 32`)
- **`sonic-g1`**: Public GEAR-SONIC ONNX release (`model_encoder.onnx` + `model_decoder.onnx`) evaluated through its `g1` encoder
- **`sonic-smpl`**: Public GEAR-SONIC ONNX release evaluated through its `smpl` encoder

## Evaluation Protocol

- Vectorized full-clip playback starting strictly from each clip's first reference frame (no RSI perturbation)
- 50 Hz control rate (`step_dt = 0.02`), `foot_friction = 1.0`, no domain randomization, no observation noise, no action noise, `seed = 0`
- Normalized return per clip: $\text{return\_sum} / (5.0 \times 0.02 \times \text{reference\_frames})$, averaged across all clips

## Quick Usage

### 1. Evaluate `imitate_sonic` 70k Checkpoint (from Release `rl-project-assets-v2`)

```bash
# G1 (motion) encoder
uv run --no-sync python -u scripts/eval/fig3a/evaluate.py imitate-sonic-g1 \
  --dataset datasets/bones-seed-cci-smoke \
  --checkpoint checkpoints/imitate_sonic/step_70000 \
  --output /tmp/fig3a-smoke --num-envs 91

# Human SMPL encoder
uv run --no-sync python -u scripts/eval/fig3a/evaluate.py imitate-sonic-smpl \
  --dataset datasets/bones-seed-cci-smoke \
  --checkpoint checkpoints/imitate_sonic/step_70000 \
  --output /tmp/fig3a-smoke --num-envs 91
```

### 2. Evaluate Public GEAR-SONIC ONNX Checkpoint

Requires `model_encoder.onnx` and `model_decoder.onnx` from the public GEAR-SONIC release (and `onnx` installed in `.venv`):

```bash
SONIC_DIR="$HOME/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release"

uv run --no-sync python -u scripts/eval/fig3a/evaluate.py sonic-g1 \
  --dataset datasets/bones-seed-cci-smoke \
  --sonic-dir "$SONIC_DIR" \
  --output /tmp/fig3a-smoke --num-envs 91

uv run --no-sync python -u scripts/eval/fig3a/evaluate.py sonic-smpl \
  --dataset datasets/bones-seed-cci-smoke \
  --sonic-dir "$SONIC_DIR" \
  --output /tmp/fig3a-smoke --num-envs 91
```

Optionally verify batched PyTorch parity against the unmodified single-row ONNX graphs:

```bash
uv run --no-sync python scripts/eval/fig3a/sonic_policy.py "$SONIC_DIR"
```

### 3. Summarize & Render Plot

```bash
uv run --no-sync python scripts/eval/fig3a/summarize.py /tmp/fig3a-smoke
```

Or run all four policies end-to-end with the wrapper script:

```bash
MOTION_FILE=datasets/bones-seed-cci-smoke \
IMITATE_SONIC_CHECKPOINT=checkpoints/imitate_sonic/step_70000 \
SONIC_ONNX_DIR="$HOME/reprod/SONIC/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release" \
bash scripts/eval/fig3a/run_fig3a.sh /tmp/fig3a-smoke
```

## Pre-computed Full BONES-SEED (129,484 Paired Clips) Results

Verified CCI full-dataset summaries are stored under `results/fig3a/`:

- `results/fig3a/imitate_sonic_bones_seed_summary.csv` / `.json`: `imitate_sonic` at 20k, 40k, 70k (both G1 and SMPL encoders)
- `results/fig3a/sonic_public_bones_seed_summary.csv`: Public GEAR-SONIC (`sonic-g1` and `sonic-smpl`) under the identical 129,484-clip protocol
- `results/fig3a/fig3a_imitate_sonic_vs_sonic.png`: Fig. 3(a) comparison figure
