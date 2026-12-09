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

## Local simulation playback

Point `--checkpoint-dir` at a run directory containing `actor.pt` and
`world_model.pt`. From the SuperMimic checkout, run either encoder with a
packed motion dataset. SMPL replay uses the paired `smpl_frames.npy`.

```bash
task=SuperMimic-GenCoord-G1
dataset=datasets/bones-seed-cci-smoke
ckpt=checkpoints/acp-joint/logs/$task/2026-12-08_01-31-42/step_80000

uv run --no-sync -m supermimic.scripts.play "$task" \
  --checkpoint-dir "$ckpt" --motion-file "$dataset" --initial-task motion
uv run --no-sync -m supermimic.scripts.play "$task" \
  --checkpoint-dir "$ckpt" --motion-file "$dataset" --initial-task smpl
```

Use **Motion Clip** in the Viser viewer to play a clip from its first frame.
The simulator restarts the selected clip when it reaches the end or resets.
For a bounded run without a viewer, add `--viewer headless --num-steps 500`.

## PICO teleoperation

Install the deployment dependencies with `uv sync --locked --extra pico`.
Use the existing SONIC checkout with its `.venv_teleop` and the
`GR00T-WholeBodyControl-Balance.onnx` model under
`decoupled_wbc/sim2mujoco/resources/robots/g1/policy`. Pair XRoboToolkit on
the PICO headset.

### SONIC MuJoCo simulation

Open three terminals in the SuperMimic checkout.

#### Terminal 1 — SONIC MuJoCo

```bash
supermimic="$PWD"
sonic="$HOME/reprod/SONIC/GR00T-WholeBodyControl"
cd "$sonic"
PYTHONPATH="$supermimic/src" .venv_teleop/bin/python -u \
  -m supermimic.utils.sonic_pose_sim
```

Press `9` in the MuJoCo window to toggle the elastic band. For headless
simulation, add `--no-enable-onscreen` to the simulator command.

#### Terminal 2 — SuperMimic controller

Start the controller once the MuJoCo window opens.

```bash
sonic="$HOME/reprod/SONIC/GR00T-WholeBodyControl"
ckpt=checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000

uv run --no-sync -m supermimic.scripts.deploy_pico \
  --sonic-root "$sonic" --smpl-checkpoint "$ckpt"
```

#### Terminal 3 — PICO publisher

```bash
sonic="$HOME/reprod/SONIC/GR00T-WholeBodyControl"
PYTHONPATH="$PWD/src" "$sonic/.venv_teleop/bin/python" -u \
  -m supermimic.scripts.pico_publisher --sonic-root "$sonic"
```

The preview draws the tracked SMPL joints and bones. The first tracked stance
aligns the soles with the floor grid.
Use `--no-preview` for a publisher without a display or `--no-start-service`
when the XRoboToolkit PC service is already running.

Wait for **Init Done** in Terminal 2. The simulated G1 follows SONIC's
three-second joint initialization, closing the Dex3 hands to mid-range during
the transition and opening them when it reaches the default pose. It holds
that pose until the start chord. Release the buttons between chords.

| Chord | Effect |
| --- | --- |
| **A + B + X + Y** from OFF | Start Planner (idle) with SONIC's standing balance controller and both arms relaxed at the sides. |
| **A + X** | Switch between Planner (idle) and Pose. Pose uses the SMPL encoder with ten consecutive 50 Hz pose frames. |
| **A + B + X + Y** while active | Send SONIC's damping command and exit the controller in Terminal 2. |

The simulator and publisher continue running after the stop chord. To start
another session, rerun Terminal 2's command and wait for **Init Done**.

In Planner Idle, SONIC's Balance policy uses the G1's IMU and joint measurements
to hold the legs and waist at zero travel speed. The shoulders, elbows and wrists
settle into a symmetric arms-down posture. On entering Pose, match the robot's
current posture. The controller aligns heading at that point and follows
subsequent turns. Settle into a balanced stance before switching back to Idle.
In MuJoCo, start Planner and release the elastic band with `9`. A Pose request
can be made before release. Planner holds control while the robot lands, and Pose
begins automatically once both feet settle. Pose uses the SMPL training model's
waist, torso and wrist inertias and compensates for the scene's ankle inertia
in the joint controller. The simulated Pose actor uses the CCI playback
observations at 50 Hz, with continuous history, no per-step observation noise
and zero action noise by default. It samples a fixed joint encoder bias for the
run and compensates for it in the joint targets, as in `play_acp_smpl`. MuJoCo
applies the playback effort limits at each 5 ms physics step. The Planner-to-Pose
handoff ramps the joint targets and gains over 0.25 s on the SONIC scene.
The controller applies damping if the publisher, live pose frames, or G1
state are lost, or if the pelvis tilts beyond the standing tracking limit.
`Ctrl+C` in Terminal 2 exits the controller.

### CCI PICO simulation

With the PICO publisher running, launch the Viser simulation from the
SuperMimic checkout.

```bash
uv run --no-sync -m supermimic.scripts.play SuperMimic-GenCoord-G1 \
  --checkpoint-dir checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000 \
  --motion-file datasets/bones-seed-cci-smoke --pico-endpoint tcp://127.0.0.1:5556
```

Viser serves the simulation at [localhost:8080](http://127.0.0.1:8080).
Use **A + B + X + Y** to start the publisher's control flow, then **A + X**
to stream Pose. The simulation advances while fresh Pose frames arrive.
It uses the CCI replay settings, including 32-step world-model rollouts,
continuous MuJoCo observation history, and zero action noise by default.

### SMPL dataset replay in SONIC MuJoCo

Start **Terminal 1** as above. Then run the SuperMimic controller in
**Terminal 2** with a packed dataset and a clip name.

```bash
sonic="$HOME/reprod/SONIC/GR00T-WholeBodyControl"
ckpt=checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000

uv run --no-sync -m supermimic.scripts.deploy_pico \
  --sonic-root "$sonic" --smpl-checkpoint "$ckpt" \
  --motion-file datasets/bones-seed-cci-smoke --clip dancing_routine_1_003__A082_M
```

Press **Enter** at the first prompt in Terminal 2 to release the band and
start SONIC Planner Idle. After five seconds of stable simulated standing,
a second prompt appears. Planner Idle keeps controlling the robot while you
wait. Press **Enter** again to start 50 Hz SMPL replay from the current stance.
The controller aligns the clip's first heading with the robot's measured
heading and blends from the current Planner Idle targets into Pose.

The controller exits after one pass and the window keeps the last frame
visible. To play another clip, rerun Terminal 2 with a name from the dataset's
`motion_names.json`.

### Record and replay

Add `--record-dir recordings/pico-session` to the SONIC `deploy_pico` or the
Viser `play` command to save a packed dataset on exit. Each Pose session becomes
a clip. The SMPL file stores the heading-aligned human reference. The G1 files
store the measured MuJoCo pose and velocities sampled at the control ticks.

Replay either reference with its corresponding checkpoint. Open the desktop
window with `--viewer native` and select a named clip with `--clip`.

```bash
ckpt=checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000
uv run --no-sync -m supermimic.scripts.play_acp_smpl --viewer native \
  --checkpoint-dir "$ckpt" --motion-file recordings/pico-session
uv run --no-sync -m supermimic.scripts.play_acp_smpl --viewer native --encoder g1 \
  --checkpoint-dir "$ckpt" --motion-file recordings/pico-session
```

### Physical Unitree G1

The physical 29-DOF G1 uses two terminals on separate hosts. The workstation
receives tracking from the headset over Wi-Fi. Over Ethernet, the G1 subscribes
to workstation port 5556 for PICO commands and poses, and the workstation
subscribes to G1 port 5557 for measured joint angles and pelvis orientation.
This follows [SONIC's split-host deployment](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html#split-host-teleop).

To reproduce the onboard installation, place SuperMimic at `~/supermimic`
with the SMPL checkpoint, and place the matching mjlab checkout alongside it
at `~/mjlab_research`. With SONIC at `~/GR00T-WholeBodyControl`, Cyclone DDS
at `~/cyclonedds/install` and `uv` on the path, run `~/supermimic/deploy/install-g1`.

**Terminal 2 on the G1** (from an SSH session as `unitree`)

```bash
~/supermimic/deploy/g1 control
```

**Terminal 3 on the local workstation**

```bash
~/supermimic/deploy/g1 pico
```

The default Ethernet addresses are `PICO_HOST=192.168.123.222` (workstation)
and `G1_HOST=192.168.123.164` (robot). Set these variables on both hosts if
addresses change. Point the headset at the workstation's Wi-Fi address.
The publisher reports when G1 state arrives and when feedback times out.
The feedback link is for monitoring. Only the controller writes Unitree DDS
commands. Set `G1_INTERFACE` on the robot to override Ethernet autodetection.

Support the G1 on a hoist during startup and stopping. Once `LowState ready`
appears, press **Enter** in the G1 terminal to release Unitree's built-in mode
and run SONIC's 3-second `InitControl` ramp to the default standing pose. Wait
for `Init Done`, lower the G1 so both feet rest on the ground, and press
**A+B+X+Y** to engage Planner Idle. Align your pose with the robot, then press
**A+X** to toggle SMPL Pose. Press **A+B+X+Y** again to apply damping and exit
the controller. Use `control --dex3` for equipped hands.

#### Dataset replay on the physical G1

Run directly on the G1 over SSH (no PICO host required):

```bash
# SMPL encoder
~/supermimic/deploy/g1 replay dancing_routine_1_003__A082_M

# G1 motion encoder
~/supermimic/deploy/g1 replay-g1 dancing_routine_1_003__A082_M
```

Both `replay` (SMPL encoder) and `replay-g1` (G1 motion encoder) as well as
`control` default to the joint Dex3 checkpoint
`checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000`.
Use `--checkpoint <dir>` to choose another checkpoint.

Pass `--motion-file <dir>` to use another packed dataset or `--dex3` for
equipped hands. Wait for `LowState ready`, ensure the G1 is safely supported on
the hoist, and press **Enter** to release Unitree's built-in motion mode and run
SONIC's 3-second `InitControl` ramp to the default standing pose. After
`Init Done`, lower the G1 so both feet rest firmly on the ground, then press
**Enter** to hand off smoothly into Planner Idle. After five seconds of
standing, press **Enter** again to align the clip's initial heading with the
G1's current heading and run 50 Hz replay with the selected encoder. When the
clip finishes, the controller transitions back to Planner Idle until you support
the robot and press **Enter** (or `Ctrl+C`) to damp and exit. LowState timeout
or excessive tilt immediately applies damping and exits.

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
