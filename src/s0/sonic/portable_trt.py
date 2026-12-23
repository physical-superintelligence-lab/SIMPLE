# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

"""The shared portable TensorRT engines of the SONIC controller, in gear_sonic.zip of the HF dataset USC-PSI-Lab/SIMPLE.

The controller's own engines are built per machine and autotuned, so every build rounds differently, and a recorded
token sequence only replays (in a contact-rich, chaotic rollout) through the engine that recorded it. A portable engine
(hardware compatibility AMPERE_PLUS, TF32 off) gives bit-identical outputs on every Ampere-or-newer GPU, so recordings
reproduce across machines as long as all of them run the same engine files: these. scripts/run_{replay,eval,teleop}_wbc.sh
load them with --portable-trt, and s0.sonic.controller in process. docs/source/sonic-wbc/reproducibility.md.

    python -m s0.sonic.portable_trt [NAME ...]      # download the engines that are missing (default: all three)

The planner's engine (planner_sonic.portable.trt) is only for teleop, whose C++ controller also runs the locomotion
planner. A gear_sonic.zip from before 2026-12-23 did not have it; it is then downloaded again. After changing the ONNX
models or the TensorRT version, SONIC_BUILD_PORTABLE_TRT=1 builds new engines into logs/portable_trt.
"""

from __future__ import annotations

import sys

from simple.utils import resolve_data_path

RELEASE = "gear_sonic/policy/release"
ENGINES = ("model_decoder", "model_encoder", "planner_sonic")  # <name>.portable.trt in gear_sonic.zip


def fetch(names=ENGINES) -> None:
    """Download the engines in ``names`` that are missing. The run scripts check the ones they load, so a failure only
    warns here."""
    for name in names:
        try:
            resolve_data_path(f"{RELEASE}/{name}.portable.trt", auto_download=True)
        except Exception as exc:
            print(f"warning: could not get {name}.portable.trt ({type(exc).__name__}: {exc})", file=sys.stderr)


if __name__ == "__main__":
    fetch(sys.argv[1:] or ENGINES)
