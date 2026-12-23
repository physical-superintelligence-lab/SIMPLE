# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

# Sourced by run_{teleop,replay,eval}_wbc.sh, from the repository root.
#
# select_portable_trt CONTROLLER_BIN ENGINE...
#   Set PORTABLE_TRT_ARGS to the controller's options for the shared portable TensorRT engines (s0.sonic.portable_trt)
#   in data/gear_sonic/policy/release, downloading missing ones, and fail if an ENGINE (its ONNX file's stem) is not
#   there. Every engine build rounds differently, and recorded tokens only replay through the engine that recorded
#   them; one portable engine file is bit-identical on every Ampere-or-newer GPU.
#   SONIC_BUILD_PORTABLE_TRT=1 builds new engines into logs/portable_trt instead (after an ONNX or TensorRT change).
#   See docs/source/sonic-wbc/reproducibility.md.
select_portable_trt() {
  local bin="$1" dir="$PWD/data/gear_sonic/policy/release" name; shift
  if ! grep -aqF -- "--portable-trt" "$bin"; then
    echo "error: $bin is too old for portable TensorRT engines." >&2
    echo "    Update third_party/GR00T-WholeBodyControl and run scripts/build_sonic_controller.sh (or rebuild the image)." >&2
    return 1
  fi
  if [[ "${SONIC_BUILD_PORTABLE_TRT:-0}" == 1 ]]; then
    dir="$PWD/logs/portable_trt"
    mkdir -p "$dir"
    echo "  building new portable TRT engines into $dir (takes minutes)"
    PORTABLE_TRT_ARGS=(--build-portable-trt "$dir")
    return 0
  fi
  for name in "$@"; do
    if [[ ! -f "$dir/$name.portable.trt" ]]; then
      .venv/bin/python -m s0.sonic.portable_trt "$@"
      break
    fi
  done
  for name in "$@"; do
    if [[ ! -f "$dir/$name.portable.trt" ]]; then
      echo "error: the shared portable TRT engine $dir/$name.portable.trt is missing." >&2
      echo "    Put the shared file there, or build your own with SONIC_BUILD_PORTABLE_TRT=1." >&2
      return 1
    fi
  done
  PORTABLE_TRT_ARGS=(--portable-trt "$dir")
}
