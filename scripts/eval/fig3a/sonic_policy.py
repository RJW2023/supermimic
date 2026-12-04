"""Batched inference for the original public GEAR-SONIC ONNX checkpoint."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul


def configure_control(cfg, path: Path) -> None:
    """Apply the published checkpoint's training gains and action scale by name."""
    values = json.loads(path.read_text())['joints']
    cfg.actions['joint_pos'].scale = {name: item['scale'] for name, item in values.items()}
    robot = cfg.scene.entities['robot']
    robot.init_state.joint_pos = {name: item['default'] for name, item in values.items()}
    groups = defaultdict(list)
    for name, item in values.items():
        gains = tuple(item[key] for key in ('kp', 'kd', 'effort_limit', 'armature'))
        groups[gains].append(name)
    robot.articulation.actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=tuple(names), stiffness=kp, damping=kd,
            effort_limit=effort, armature=armature,
        )
        for (kp, kd, effort, armature), names in groups.items()
    )


def linear(weight: np.ndarray, bias: np.ndarray) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=True)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(weight.copy()))
        layer.bias.copy_(torch.from_numpy(bias.copy()))
    return layer


def mlp(weights: list[tuple[np.ndarray, np.ndarray]]) -> nn.Sequential:
    layers = []
    for index, (weight, bias) in enumerate(weights):
        layers.append(linear(weight, bias))
        if index < len(weights) - 1:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class SonicNetwork(nn.Module):
    """One ONNX encoder branch, its FSQ transform, and the shared decoder.

    Released graphs serve one robot. This keeps their weights, ordering and
    precision, while running independent rows together in simulation.
    """

    def __init__(self, folder: Path, mode: str):
        super().__init__()
        encoder = onnx.load(folder / 'model_encoder.onnx').graph
        decoder = onnx.load(folder / 'model_decoder.onnx').graph
        assert encoder.input[0].type.tensor_type.shape.dim[1].dim_value == 1762
        assert decoder.input[0].type.tensor_type.shape.dim[1].dim_value == 994
        enc_params = {item.name: numpy_helper.to_array(item) for item in encoder.initializer}
        dec_params = {item.name: numpy_helper.to_array(item) for item in decoder.initializer}
        branch = [
            node for node in encoder.node
            if node.op_type == 'Gemm' and node.name.startswith(f'/{mode}/')
        ]
        if len(branch) != 5:
            raise ValueError(f'Expected five SONIC encoder layers for {mode}')
        self.encoder = mlp([(enc_params[node.input[1]], enc_params[node.input[2]]) for node in branch])
        self.decoder = mlp([
            (dec_params[f'onnx::MatMul_{index + 136}'].T, dec_params[f'module.decoders.g1_dyn.module.{2 * index}.bias'])
            for index in range(7)
        ])
        quantizer = '/quantizer' if mode == 'g1' else '/quantizer_2'
        constants = {
            node.output[0]: numpy_helper.to_array(node.attribute[0].t)
            for node in encoder.node if node.op_type == 'Constant' and node.name.startswith(quantizer + '/')
        }
        for index, key in enumerate(('shift', 'half_level', 'offset', 'level_divisor'), 1):
            name = f'{quantizer}/Constant_{index}_output_0'
            self.register_buffer(key, torch.from_numpy(constants[name].copy()))

    def encode(self, goals: torch.Tensor) -> torch.Tensor:
        raw = self.encoder(goals).unflatten(-1, (2, 32))
        bounded = torch.tanh(raw + self.shift) * self.half_level - self.offset
        # Retain the original ONNX round and normalization operations.
        rounded = bounded + (torch.round(bounded) - bounded)
        return (rounded / self.level_divisor).flatten(1)

    def forward(self, goals: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat((self.encode(goals), proprio), dim=-1))


def relative_rotation(robot: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    relative = quat_mul(quat_inv(robot[:, None]).expand_as(reference), reference)
    return matrix_from_quat(relative)[..., :2].flatten(-2)


def pack_g1_goal(positions, velocities, orientations):
    # SONIC builds its 58D temporal term by reshaping the concatenated
    # position window followed by the velocity window.
    joint_command = torch.cat((positions.flatten(1), velocities.flatten(1)), dim=-1)
    return torch.cat((joint_command.unflatten(-1, (10, 58)), orientations), dim=-1).flatten(1)


class SonicPolicy:
    def __init__(self, args, env, command, device):
        self.mode = args.policy.removeprefix('sonic-')
        self.network = SonicNetwork(args.sonic_dir, self.mode).to(device).eval()
        torch.set_float32_matmul_precision('highest')
        self.command = command
        control = json.loads(args.sonic_control.read_text())
        joints = list(env.scene['robot'].joint_names)
        names = control['isaac_order']
        if len(joints) != 29 or set(joints) != set(names):
            raise ValueError('Simulation joint names do not match the SONIC checkpoint')
        action_term = env.action_manager.get_term('joint_pos')
        if list(action_term.target_names) != joints:
            raise ValueError('Expected the local action term to follow robot joint order')
        self.to_isaac = torch.tensor([joints.index(name) for name in names], device=device)
        self.from_isaac = torch.argsort(self.to_isaac)
        self.wrists = self.to_isaac[23:29]
        stride = 5 if self.mode == 'g1' else 1
        self.horizon = torch.arange(10, device=device) * stride
        if self.mode == 'smpl':
            from supermimic.tasks.smpl import load_smpl_frames

            self.smpl = load_smpl_frames(str(args.dataset), command.motion, device)

    def __call__(self, obs, history):
        command = self.command
        time = torch.minimum(command.time_steps[:, None] + self.horizon, command.last_frames[:, None])
        motion = command.motion
        anchor = command.robot_anchor_quat_w
        if self.mode == 'g1':
            goal = pack_g1_goal(
                motion.joint_pos[time].index_select(-1, self.to_isaac),
                motion.joint_vel[time].index_select(-1, self.to_isaac),
                relative_rotation(anchor, motion.root_quat_w[time]),
            )
        else:
            window = self.smpl[time].float()
            goal = torch.cat((
                window[..., :72], relative_rotation(anchor, window[..., 72:]),
                motion.joint_pos[time[..., None], self.wrists],
            ), dim=-1).flatten(1)

        # The released decoder expects a term-major history, in policy order.
        joint_obs = history[..., 6:].unflatten(-1, (3, 29)).index_select(-1, self.to_isaac)
        proprio = torch.cat((
            history[..., 3:6].flatten(1),
            joint_obs.transpose(1, 2).flatten(1),
            history[..., :3].flatten(1),
        ), dim=-1)
        return self.network(goal, proprio).index_select(-1, self.from_isaac)


@torch.inference_mode()
def verify_against_onnx(folder: Path, device: str) -> None:
    """Compare both batched branches to the unmodified single-row ONNX graphs."""
    from onnx.reference import ReferenceEvaluator

    torch.set_float32_matmul_precision('highest')
    encoder = ReferenceEvaluator(onnx.load(folder / 'model_encoder.onnx'))
    decoder = ReferenceEvaluator(onnx.load(folder / 'model_decoder.onnx'))
    rng = np.random.default_rng(0)
    for mode, mode_id in (('g1', 0), ('smpl', 2)):
        # Exercising random observations also detects order, transpose and FSQ
        # errors that would be invisible with identical per-frame inputs.
        flat_input = rng.normal(0, 0.25, size=(8, 1762)).astype(np.float32)
        flat_input[:, 0] = mode_id
        flat_input[:, 1:4] = 0
        flat = torch.from_numpy(flat_input).to(device)
        if mode == 'g1':
            goals = pack_g1_goal(flat[:, 4:294], flat[:, 294:584], flat[:, 601:661].unflatten(-1, (10, 6)))
        else:
            goals = torch.cat((
                flat[:, 922:1642].unflatten(-1, (10, 72)),
                flat[:, 1642:1702].unflatten(-1, (10, 6)),
                flat[:, 1702:1762].unflatten(-1, (10, 6)),
            ), dim=-1).flatten(1)
        network = SonicNetwork(folder, mode).to(device).eval()
        expected_tokens = np.concatenate([encoder.run(None, {'obs_dict': row[None]})[0] for row in flat_input])
        proprio = rng.normal(0, 0.25, size=(len(flat_input), 930)).astype(np.float32)
        expected_actions = np.concatenate([
            decoder.run(None, {'obs_dict': row[None]})[0]
            for row in np.concatenate((expected_tokens, proprio), axis=1)
        ])
        np.testing.assert_array_equal(network.encode(goals).cpu().numpy(), expected_tokens)
        actions = network(goals, torch.from_numpy(proprio).to(device)).cpu().numpy()
        np.testing.assert_allclose(actions, expected_actions, rtol=1e-4, atol=5e-5)
        print(f'{mode}: 8 exact FSQ token matches, maximum action difference {np.max(np.abs(actions - expected_actions)):.8f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=verify_against_onnx.__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    verify_against_onnx(args.folder, args.device)
