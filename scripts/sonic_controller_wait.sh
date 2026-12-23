# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

# Sourced by run_{teleop,replay,eval}_wbc.sh.
#
# wait_for_sonic_controller LOG PID [LIMIT_S]
#   Block until the SONIC controller writing to LOG is fully constructed
#   (all TensorRT engines loaded, CUDA graphs captured, control threads up).
#   Returns non-zero if PID exits or LIMIT_S (default 600) elapses first.
#
# On a cold TensorRT cache (fresh clone, or after the ONNX models, GPU or
# TensorRT version changed, e.g. after switching venvs/branches) the
# controller rebuilds each .trt engine, which takes minutes. If the sim
# started meanwhile, the robot would fall with no controller output, which
# looks like a broken policy. So: hold the sim back and say in the terminal
# what is going on.

SONIC_READY_MARKER="G1Deploy object created successfully"

wait_for_sonic_controller() {
  local log="$1" pid="$2" limit="${3:-600}"
  local waited=0 seen=0 building=0 last_note=0 i line f
  local -a lines
  echo "  waiting for the controller to load (the sim starts once it is ready)..."
  until grep -q "$SONIC_READY_MARKER" "$log" 2>/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "  controller DIED during startup — last log lines:"
      tail -15 "$log"
      return 1
    fi
    if (( waited >= limit )); then
      echo "  controller not ready after ${limit}s (CONTROLLER_WAIT) — last log lines:"
      tail -15 "$log"
      return 1
    fi

    # Report each TensorRT engine build as it starts and finishes.
    mapfile -t lines < <(grep -E "TRT file .*(needs to be regenerated|not found)|Successfully converted ONNX to TRT" "$log" 2>/dev/null)
    for (( i = seen; i < ${#lines[@]}; i++ )); do
      line="${lines[i]}"
      if [[ "$line" == *"Successfully converted"* ]]; then
        echo "  ✓ engine built: ${line##*: }"
      else
        if (( ! building )); then
          echo "  ==> No valid cached TensorRT engine: building it now. This takes a few minutes"
          echo "      and only happens once (after a model, GPU or TensorRT change)."
          echo "      Do NOT Ctrl+C: an interrupted build starts over on the next run."
          building=1
        fi
        f="$(sed -E 's/.*TRT file ([^ ]+) .*/\1/' <<< "$line")"
        if [[ "$line" == *"out of date"* ]]; then
          echo "  building engine: $f (cached copy is out of date)"
        else
          echo "  building engine: $f (no cached copy)"
        fi
      fi
    done
    seen=${#lines[@]}

    if (( building && waited - last_note >= 30 )); then
      echo "  ... still building TensorRT engines (${waited}s elapsed)"
      last_note=$waited
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "  controller ready (${waited}s)"
}
