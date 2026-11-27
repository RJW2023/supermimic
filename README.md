# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Train one policy on two GPUs in the same node. Set `--num-envs`,
`--runner.wm.batch-size` and `--runner.policy.batch-size` to the global totals.
Each worker uses half of each total. Rank 0 writes the checkpoint and metrics.

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run --standalone --nproc-per-node=2 \
  src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file /path/to/paired-motions --runner.run-name smpl-2gpu
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## BONES-SEED and SMPL training

Use Python 3.13 and `mjlab_research` at `dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd`.
The Linux lock resolves PyTorch for CUDA 13.0. On CCI, the repository, uv, and
Python environment are under `/mnt/afs/supermimic_ws`.

```bash
ws=/mnt/afs/supermimic_ws
export PATH="$ws/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="$ws/env/python"
export UV_CACHE_DIR="$ws/env/uv-cache"
cd "$ws/supermimic"
uv sync --locked
uv run --no-sync pytest -q
```

The preparation command accepts the official G1 tarball or extracted CSV
directory and the concatenated SONIC SMPL tar or a directory of its PKLs. It pairs exact clip IDs, including
the mirror suffix, checks the duration at the source frame rates and packs both
references on a common 50 Hz grid. Its `manifest.csv` records the name and
feasibility verdicts, missing SMPL clips, duration mismatches and packed frame
counts. The SONIC public training sample also works by passing
`sample_data/robot_filtered` and `sample_data/smpl_filtered`.
Pass a byte-identical local copy of the SMPL tar with `--smpl-archive-cache` to
speed up random reads. The manifest retains the source path from `--smpl`.
[BONES-SEED G1 source](https://huggingface.co/datasets/bones-studio/seed) ·
[NVIDIA SMPL release](https://huggingface.co/nvidia/GEAR-SONIC/tree/main/bones_seed_smpl) ·
[NVIDIA sample](https://huggingface.co/nvidia/GEAR-SONIC/tree/main/sample_data)

The name pass uses SONIC's public keywords plus the paper's terrain examples.
The feasibility pass uses the Appendix E link-height thresholds and exact
MuJoCo foot-to-plane distances. The standing and stillness gates use the
community reproduction's published values. The paper reports aggregate counts
and example keywords, so record the manifest used for each run.
[SuperMimic Appendix E](https://arxiv.org/pdf/2610.28480#page=17) ·
[SONIC name filter](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f/gear_sonic/data_process/filter_and_copy_bones_data.py) ·
[Reproduction filter](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/f8f60d7/scripts/data/filter_bones_seed.py)

```bash
ws=/mnt/afs/supermimic_ws
data=/mnt/aoss/supermimic/datasets
python="$ws/supermimic/.venv/bin/python"
"$python" -m supermimic.scripts.prepare_bones_seed \
  --g1 "$data/bones-seed/g1.tar.gz" \
  --smpl "$data/gear-sonic/bones_seed_smpl.tar" \
  --output "$data/bones-seed-paired"
```

By default all slots use the SMPL encoder. It encodes ten consecutive frames
of pelvis-local joints and robot-heading-relative root orientation. The action
decoder uses ten proprioceptive frames and trains with the SMPL encoder by
tracking the paired G1 reference. The world model and critic also train.

Set both `--runner.slot-mix.motion 0.5` and `--runner.slot-mix.smpl 0.5` for
joint encoder training with latent alignment. Each device holds its reference
library, with the packed SMPL table stored in float16.
[SONIC v1.1 encoder inputs](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f/gear_sonic/config/exp/manager/universal_token/all_modes/sonic_v1_1.yaml)

```bash
cd /mnt/aoss/supermimic/checkpoints
WANDB_MODE=offline "$python" -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --motion-file "$data/bones-seed-paired" \
  --runner.run-name bones-smpl-only
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
