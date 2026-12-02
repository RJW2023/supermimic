"""TensorRT GPU inference wrapper for real Unitree G1 deployment.

Mirrors SONIC ``gear_sonic_deploy`` (``control_policy.hpp`` / ``encoder.hpp``):
- Exports SuperMimic's single-task actor to static FP32 ONNX (cached by SHA-256).
- Converts ONNX models to GPU- and TensorRT-version-keyed ``.trt`` engines on disk.
- Executes via ``libsupermimic_trt.so`` using pinned memory and CUDA Graph replay.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
  from supermimic.models import MultiEncoderAE

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LIB_PATHS = (
  _REPO_ROOT / ".runtime/libsupermimic_trt.so",
  Path(__file__).resolve().parent / "libsupermimic_trt.so",
)
_EXPORT_VERSION = "v1"
_cached_lib: ctypes.CDLL | None = None
_cached_gpu_info: str | None = None


def default_cache_dir() -> Path:
  override = os.environ.get("SUPERMIMIC_TRT_CACHE")
  if override:
    return Path(override).expanduser()
  return Path.home() / ".cache/supermimic_trt"


def _find_library_path() -> Path | None:
  override = os.environ.get("SUPERMIMIC_TRT_LIB")
  if override:
    path = Path(override).expanduser()
    return path if path.is_file() else None
  for candidate in _DEFAULT_LIB_PATHS:
    if candidate.is_file():
      return candidate
  return None


def _load_library() -> tuple[ctypes.CDLL, str]:
  global _cached_lib, _cached_gpu_info
  if _cached_lib is not None and _cached_gpu_info is not None:
    return _cached_lib, _cached_gpu_info

  lib_path = _find_library_path()
  if lib_path is None:
    raise RuntimeError(
      "TensorRT runtime library libsupermimic_trt.so not found. "
      "Run deploy/build-trt on the Jetson Orin G1 host."
    )
  lib = ctypes.CDLL(str(lib_path))

  lib.sm_trt_last_error.argtypes = []
  lib.sm_trt_last_error.restype = ctypes.c_char_p

  lib.sm_trt_gpu_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
  lib.sm_trt_gpu_info.restype = ctypes.c_int

  lib.sm_trt_build_engine.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
  lib.sm_trt_build_engine.restype = ctypes.c_int

  lib.sm_trt_create.argtypes = [ctypes.c_char_p]
  lib.sm_trt_create.restype = ctypes.c_void_p

  lib.sm_trt_destroy.argtypes = [ctypes.c_void_p]
  lib.sm_trt_destroy.restype = None

  lib.sm_trt_num_inputs.argtypes = [ctypes.c_void_p]
  lib.sm_trt_num_inputs.restype = ctypes.c_int

  lib.sm_trt_input_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
  lib.sm_trt_input_name.restype = ctypes.c_char_p

  lib.sm_trt_input_numel.argtypes = [ctypes.c_void_p, ctypes.c_int]
  lib.sm_trt_input_numel.restype = ctypes.c_size_t

  lib.sm_trt_output_name.argtypes = [ctypes.c_void_p]
  lib.sm_trt_output_name.restype = ctypes.c_char_p

  lib.sm_trt_output_numel.argtypes = [ctypes.c_void_p]
  lib.sm_trt_output_numel.restype = ctypes.c_size_t

  lib.sm_trt_graph_captured.argtypes = [ctypes.c_void_p]
  lib.sm_trt_graph_captured.restype = ctypes.c_int

  lib.sm_trt_infer.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
  ]
  lib.sm_trt_infer.restype = ctypes.c_int

  info_buf = ctypes.create_string_buffer(256)
  if lib.sm_trt_gpu_info(info_buf, len(info_buf)) != 0:
    err = lib.sm_trt_last_error().decode(errors="replace")
    raise RuntimeError(f"TensorRT CUDA GPU unavailable: {err}")

  _cached_lib = lib
  _cached_gpu_info = info_buf.value.decode()
  return _cached_lib, _cached_gpu_info


def is_trt_available() -> bool:
  """Return True if libsupermimic_trt.so is built and a CUDA GPU is usable."""
  try:
    _load_library()
  except (OSError, RuntimeError):
    return False
  return True


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


class _SingleTaskActorExport(nn.Module):
  """Static-input wrapper matching MultiEncoderAE.forward for a single task."""

  def __init__(self, actor: MultiEncoderAE, task_name: str) -> None:
    super().__init__()
    self.goal_normalizer = actor.goal_normalizers[task_name]
    self.encoder = actor.encoders[task_name]
    self.obs_normalizer = actor.obs_normalizer
    self.decoder = actor.decoder

  def forward(self, goal: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    goal_n = self.goal_normalizer(goal)
    z = torch.tanh(self.encoder(goal_n))
    history_n = self.obs_normalizer(history)
    return self.decoder(torch.cat((z, history_n.flatten(start_dim=1)), dim=-1))


def export_pose_actor_onnx(
  actor: MultiEncoderAE,
  task_name: str,
  checkpoint_dir: Path,
  *,
  cache_dir: Path | None = None,
) -> Path:
  """Export a single-task MultiEncoderAE to a cached static-shape FP32 ONNX file."""
  if task_name not in actor.encoders:
    raise ValueError(f"Task {task_name!r} not in actor encoders {sorted(actor.encoders)}")
  goal_dim = next(ts.goal_dim for ts in actor.task_specs if ts.name == task_name)
  actor_pt = checkpoint_dir / "actor.pt"
  if not actor_pt.is_file():
    raise FileNotFoundError(f"Missing actor checkpoint: {actor_pt}")

  cache = (cache_dir or default_cache_dir()).expanduser()
  cache.mkdir(parents=True, exist_ok=True)
  key = hashlib.sha256(
    f"{_EXPORT_VERSION}|{_sha256_file(actor_pt)}|{task_name}|{goal_dim}|"
    f"{actor.history_length}|{actor.obs_dim}".encode()
  ).hexdigest()[:16]
  onnx_path = cache / f"supermimic_{task_name}_{key}.onnx"
  if onnx_path.is_file():
    return onnx_path

  wrapper = _SingleTaskActorExport(actor, task_name).to("cpu").eval()
  dummy_goal = torch.zeros((1, goal_dim), dtype=torch.float32)
  dummy_history = torch.zeros(
    (1, actor.history_length, actor.obs_dim), dtype=torch.float32
  )
  tmp_path = onnx_path.with_suffix(".onnx.tmp")
  export_kwargs: dict[str, object] = {
    "input_names": ["goal", "history"],
    "output_names": ["action"],
    "opset_version": 17,
    "do_constant_folding": True,
  }
  try:
    with torch.inference_mode():
      try:
        torch.onnx.export(
          wrapper,
          (dummy_goal, dummy_history),
          str(tmp_path),
          dynamo=False,
          **export_kwargs,
        )
      except TypeError:
        torch.onnx.export(
          wrapper,
          (dummy_goal, dummy_history),
          str(tmp_path),
          **export_kwargs,
        )
    os.replace(tmp_path, onnx_path)
  finally:
    if tmp_path.exists():
      tmp_path.unlink(missing_ok=True)
  return onnx_path


class TrtEngine:
  """Cached TensorRT engine with pinned memory and CUDA Graph execution."""

  def __init__(
    self,
    onnx_path: Path,
    *,
    use_fp16: bool = False,
    cache_dir: Path | None = None,
  ) -> None:
    self._lib, self.gpu_info = _load_library()
    self._handle: int | None = None
    self.onnx_path = onnx_path.expanduser().resolve()
    self.use_fp16 = use_fp16
    if not self.onnx_path.is_file():
      raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

    cache = (cache_dir or default_cache_dir()).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    prec = "fp16" if use_fp16 else "fp32"
    key = hashlib.sha256(
      f"{_sha256_file(self.onnx_path)}|{self.gpu_info}|{prec}".encode()
    ).hexdigest()[:16]
    self.engine_path = cache / f"{self.onnx_path.stem}_{prec}_{key}.trt"

    if not self.engine_path.is_file():
      print(
        f"[TRT] Building {prec.upper()} TensorRT engine for {self.onnx_path.name} "
        f"({self.gpu_info}) -> {self.engine_path} ...",
        flush=True,
      )
      rc = self._lib.sm_trt_build_engine(
        str(self.onnx_path).encode(),
        str(self.engine_path).encode(),
        1 if use_fp16 else 0,
      )
      if rc != 0:
        err = self._lib.sm_trt_last_error().decode(errors="replace")
        raise RuntimeError(
          f"Failed to build TensorRT engine for {self.onnx_path}: {err}"
        )

    handle = self._lib.sm_trt_create(str(self.engine_path).encode())
    if not handle:
      err = self._lib.sm_trt_last_error().decode(errors="replace")
      raise RuntimeError(f"Failed to load TensorRT engine {self.engine_path}: {err}")
    self._handle = int(handle)

    n_in = int(self._lib.sm_trt_num_inputs(self._handle))
    self.input_names = tuple(
      self._lib.sm_trt_input_name(self._handle, i).decode() for i in range(n_in)
    )
    self.input_numels = tuple(
      int(self._lib.sm_trt_input_numel(self._handle, i)) for i in range(n_in)
    )
    self.output_name = self._lib.sm_trt_output_name(self._handle).decode()
    self.output_numel = int(self._lib.sm_trt_output_numel(self._handle))
    self.graph_captured = bool(self._lib.sm_trt_graph_captured(self._handle))
    self._ptr_array = (ctypes.POINTER(ctypes.c_float) * n_in)()
    self._out_buf = np.empty(self.output_numel, dtype=np.float32)

  def run(self, *inputs: np.ndarray) -> np.ndarray:
    if self._handle is None:
      raise RuntimeError("TensorRT engine has been closed")
    if len(inputs) != len(self.input_numels):
      raise ValueError(
        f"Expected {len(self.input_numels)} inputs ({self.input_names}), got {len(inputs)}"
      )
    contiguous: list[np.ndarray] = []
    for idx, (arr, expected) in enumerate(zip(inputs, self.input_numels, strict=True)):
      buf = np.ascontiguousarray(arr, dtype=np.float32)
      if buf.size != expected:
        raise ValueError(
          f"Input {self.input_names[idx]!r} expects {expected} float32 values, got {buf.size}"
        )
      contiguous.append(buf)
      self._ptr_array[idx] = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    rc = self._lib.sm_trt_infer(
      self._handle,
      self._ptr_array,
      len(contiguous),
      self._out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
      err = self._lib.sm_trt_last_error().decode(errors="replace")
      raise RuntimeError(f"TensorRT inference failed on {self.onnx_path.name}: {err}")
    return self._out_buf.copy()

  def close(self) -> None:
    if self._handle is not None:
      self._lib.sm_trt_destroy(self._handle)
      self._handle = None

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass
