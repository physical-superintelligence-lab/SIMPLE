# Reproducibility across GPUs

A SONIC WBC dataset stores the 64-dim token the policy sent each control step, not the joint commands.
Replaying it streams those tokens back through the SONIC controller, whose decoder runs inside the physics
loop. The replay matches the recording only if the decoder gives the same numbers on the replaying machine,
down to the last bit: contacts amplify a float-rounding difference until the robot drifts off the recorded
motion.

## The problem

By default the controller builds its TensorRT engines (`policy_model_decoder.trt`,
`encoder_model_encoder.trt`) on first run, separately in each container. TensorRT picks kernels by timing
them during the build, so every build rounds differently, even two builds on the same GPU model.
Recordings therefore replayed only in the container that recorded them.

What we measured, with the same inputs on an A100 and an RTX 4090:

| Component | Bit-identical across machines? |
|---|---|
| MuJoCo physics (Intel vs AMD CPU) | yes |
| SONIC networks on ONNX Runtime CPU | yes |
| ONNX Runtime CUDA, PyTorch CUDA FP32 | no (up to 5e-6 apart) |
| TensorRT engines built separately (default, or Ampere+ built on each GPU) | no |
| **One Ampere+ TensorRT engine file, copied to both GPUs** | **yes** |

## The fix: shared portable engines

The controller can build an engine with TensorRT's hardware compatibility level `AMPERE_PLUS` and TF32
off. One such file runs on any Ampere-or-newer GPU (A100, RTX 30/40/50, H100, ...) and gives bit-identical
outputs on each. Builds of it still differ from one another, so the engine is built once and shared, never
rebuilt:

- **Shared files:** `model_decoder.portable.trt`, `model_encoder.portable.trt` and, only for teleop,
  `planner_sonic.portable.trt`, in `gear_sonic.zip` of the Hugging Face dataset `USC-PSI-Lab/SIMPLE`, unpacked to
  `data/gear_sonic/policy/release`.
- **Download:** the launchers fetch the zip when an engine they need is missing (`python -m s0.sonic.portable_trt`).
  The planner's was added on 2026-12-23, so teleop downloads an older copy of the zip again.
- **Loading:** `scripts/run_{replay,eval,teleop}_wbc.sh` start the controller with `--portable-trt DIR` (replay: with
  `--sim-lockstep`). The controller only loads these files and stops with an error if one is missing or stale. Each
  file's header holds a hash of the ONNX model, the precision and the TensorRT version, not of the GPU.
- **Controller:** the option needs a controller binary built from the pinned `third_party/GR00T-WholeBodyControl`;
  rebuild it (`scripts/build_sonic_controller.sh`) or the image after updating.

## Rebuilding the engines

When the SONIC ONNX models or the TensorRT version change, the controller refuses the old engines. Build new ones with
`SONIC_BUILD_PORTABLE_TRT=1` in front of a launcher command: they go to `logs/portable_trt`, and every machine must
run the same files (with the models' hashes in `ONNX_SHA256` of `src/s0/sonic/trt_session.py`).

Data recorded with the old engines does not replay with the new ones, so re-record it.
