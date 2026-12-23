# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

"""The SONIC controller's shared portable TensorRT engines (s0.sonic.portable_trt), run in process.

scripts/run_replay_wbc.sh and run_eval_wbc.sh run the C++ controller with ``--portable-trt``: its encoder and
decoder are the engines ``<dir>/<onnx stem>.portable.trt`` (hardware compatibility AMPERE_PLUS, TF32 off, FP32),
bit-identical on every Ampere-or-newer GPU. scripts/run_teleop_wbc.sh does the same, with the planner's engine too.
``PortableTrtSession`` loads the same files for s0.sonic.controller.SonicController, so both controllers run the same
networks with the same kernels.

The engines only load in the TensorRT they were built with (the controller's, from scripts/build_sonic_controller.sh:
the tensorrt-cu12 wheel in ~/tools/trt-wheel). Its site-packages is put on sys.path when ``tensorrt`` is not
importable otherwise; TRT_WHEEL_SITE_PACKAGES overrides where.

A file starts with a 64-character hash of the ONNX model, the TensorRT version and the precision
(TRTInference/InferenceEngine.cpp), then the serialized engine. As in the controller, an engine whose hash does not
match its ONNX is refused; the ONNX model's part of it is in ONNX_SHA256, so the model is not needed.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from simple.utils import resolve_data_path

from .portable_trt import RELEASE

TRT_WHEEL_SITE_PACKAGES = Path(os.environ.get(
    "TRT_WHEEL_SITE_PACKAGES",
    Path.home() / f"tools/trt-wheel/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"))
HASH_SIZE = 64  # hex SHA-256 header of a .trt file
FP32 = 0        # InferenceEngine.h Precision::FP32, the precision the controller builds the engines with
# SHA-256 of the ONNX model each engine is built from (nvidia/GEAR-SONIC's).
ONNX_SHA256 = {
    "model_decoder": "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed",
    "model_encoder": "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3",
    "planner_sonic": "39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea",
}


def _tensorrt():
    try:
        import tensorrt
    except ImportError:
        if not TRT_WHEEL_SITE_PACKAGES.is_dir():
            raise ImportError(
                f"no TensorRT Python package, and the SONIC controller's ({TRT_WHEEL_SITE_PACKAGES}) is missing: "
                "build the controller (scripts/build_sonic_controller.sh) or set TRT_WHEEL_SITE_PACKAGES") from None
        sys.path.append(str(TRT_WHEEL_SITE_PACKAGES))
        import tensorrt
    return tensorrt


def _lib_version(trt) -> int:
    """getInferLibVersion(): major * 10000 + minor * 100 + patch."""
    major, minor, patch = (int(v) for v in trt.__version__.split(".")[:3])
    return major * 10000 + minor * 100 + patch


def engine_hash(onnx_sha256: str, trt) -> str:
    """The header the controller writes into, and expects in, the portable engine of the ONNX model with this hash."""
    def sha(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()
    digest = sha(f"{onnx_sha256}portable:ampere_plus:no_tf32:trt{_lib_version(trt)}")
    return sha(f"{digest}{FP32}")


class PortableTrtSession:
    """The shared portable engine of a network in ``ONNX_SHA256``, downloaded if missing. Its inputs and outputs have
    fixed shapes. It has the part of onnxruntime.InferenceSession's interface the SONIC controller uses:
    ``get_inputs()`` and ``run``."""

    def __init__(self, name: str):
        import torch

        trt = _tensorrt()
        engine_path = Path(resolve_data_path(f"{RELEASE}/{name}.portable.trt", auto_download=True))
        blob = engine_path.read_bytes()
        if blob[:HASH_SIZE].decode(errors="replace") != engine_hash(ONNX_SHA256[name], trt):
            raise ValueError(f"{engine_path} was built for another ONNX model, precision or TensorRT version than "
                             f"{name}.onnx on TensorRT {trt.__version__}")
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(blob[HASH_SIZE:])
        if self._engine is None:
            raise RuntimeError(f"TensorRT {trt.__version__} could not load {engine_path}")
        self._context = self._engine.create_execution_context()
        dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64}
        self._inputs, self._outputs = {}, {}  # tensor name -> its buffer on the GPU
        for i in range(self._engine.num_io_tensors):
            tensor = self._engine.get_tensor_name(i)
            dtype = self._engine.get_tensor_dtype(tensor)
            if dtype not in dtypes:
                raise ValueError(f"{engine_path}: {tensor} has the unsupported type {dtype}")
            buffer = torch.zeros(tuple(self._engine.get_tensor_shape(tensor)), dtype=dtypes[dtype], device="cuda")
            is_input = self._engine.get_tensor_mode(tensor) == trt.TensorIOMode.INPUT
            (self._inputs if is_input else self._outputs)[tensor] = buffer
            self._context.set_tensor_address(tensor, buffer.data_ptr())
        self._torch = torch
        self._stream = torch.cuda.Stream()
        self.path = engine_path

    def get_inputs(self):
        return [SimpleNamespace(name=name, shape=list(buffer.shape)) for name, buffer in self._inputs.items()]

    def run(self, output_names, feed: dict) -> list[np.ndarray]:
        """The outputs ``output_names`` (None: all, in the engine's order) for ``feed`` (input name -> array)."""
        if feed.keys() != self._inputs.keys():
            raise ValueError(f"{self.path.name}: got the inputs {sorted(feed)}, expected {sorted(self._inputs)}")
        with self._torch.cuda.stream(self._stream):
            for name, buffer in self._inputs.items():
                value = self._torch.from_numpy(np.ascontiguousarray(feed[name]))
                if value.shape != buffer.shape or value.dtype != buffer.dtype:
                    raise ValueError(f"{self.path.name}: {name} is {value.dtype} {tuple(value.shape)}, "
                                     f"expected {buffer.dtype} {tuple(buffer.shape)}")
                buffer.copy_(value)
            if not self._context.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError(f"{self.path.name}: TensorRT execution failed")
            # .cpu() synchronizes the stream
            return [self._outputs[name].cpu().numpy() for name in output_names or self._outputs]
