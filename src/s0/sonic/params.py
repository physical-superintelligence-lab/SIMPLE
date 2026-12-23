# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

"""G1 29-DOF constants of the SONIC deploy (gear_sonic_deploy policy_parameters.hpp).

MuJoCo order is the simulator/motor order; IsaacLab order is the policy order.
``MUJOCO_TO_ISAACLAB[i]`` is the MuJoCo index of IsaacLab joint ``i`` and
``ISAACLAB_TO_MUJOCO[i]`` the IsaacLab index of MuJoCo joint ``i``.
"""
import numpy as np

_ARMATURE = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
_EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
_OMEGA = 10 * 2.0 * 3.1415926535
_STIFFNESS = {k: a * _OMEGA * _OMEGA for k, a in _ARMATURE.items()}
_DAMPING = {k: 2.0 * 2.0 * a * _OMEGA for k, a in _ARMATURE.items()}

# Motor type per joint (MuJoCo order); "2x" doubles kp/kd but not the action scale.
_MOTORS = ["7520_22", "7520_22", "7520_14", "7520_22", "2x5020", "2x5020"] * 2 + [
    "7520_14", "2x5020", "2x5020"] + ["5020"] * 5 + ["4010"] * 2 + ["5020"] * 5 + ["4010"] * 2


def _gain(table, motor):
    return 2.0 * table[motor[2:]] if motor.startswith("2x") else table[motor]


KPS = np.array([_gain(_STIFFNESS, m) for m in _MOTORS], np.float32)
KDS = np.array([_gain(_DAMPING, m) for m in _MOTORS], np.float32)
ACTION_SCALE = np.array([0.25 * _EFFORT[m.removeprefix("2x")] / _STIFFNESS[m.removeprefix("2x")]
                         for m in _MOTORS])
DEFAULT_ANGLES = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0] * 2 + [0.0] * 3
                          + [0.2, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0] * 2)

ISAACLAB_TO_MUJOCO = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
                               11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28])
MUJOCO_TO_ISAACLAB = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                               16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
# Planner upper_body_position slots (IsaacLab indices), and lower-body indices
# for the teleop encoder (MuJoCo order) and the idle readapt (IsaacLab order).
UPPER_BODY_ISAACLAB = np.array([2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28])
LOWER_BODY_MUJOCO_ORDER = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18])
LOWER_BODY_ISAACLAB = np.array([0, 1, 3, 4, 6, 7, 9, 10, 13, 14, 17, 18])

# Planner locomotion modes (localmotion_kplanner.hpp, V2 has 27).
IDLE, RUN, CRAWLING = 0, 3, 8
STATIC_MODES = {0, 4, 5, 6, 7, 9}
SQUAT_MODES = {4, 5, 6, 7, 8, 14}
BOXING_MODES = {11, 12, 13, 15, 16}
NUM_PLANNER_MODES = 27
STAND_HEIGHT = 0.788740

# Dex3 (MuJoCo order): command limits, gains and the input defaults (closed)
# used when no hand joints are commanded.
HAND_KP, HAND_KD, HAND_MAX_DELTA = 1.5, 0.1, 0.25
HAND_MAX = {"left": np.array([1.05, 1.05, 1.75, 0.0, 0.0, 0.0, 0.0]),
            "right": np.array([1.05, 0.742, 0.0, 1.57, 1.75, 1.57, 1.75])}
HAND_MIN = {"left": np.array([-1.05, -0.724, 0.0, -1.57, -1.75, -1.57, -1.75]),
            "right": np.array([-1.05, -1.05, -1.75, 0.0, 0.0, 0.0, 0.0])}
HAND_DEFAULT = {"left": np.array([0, 0, 1.75, -1.57, -1.75, -1.57, -1.75]),
                "right": np.array([0, 0, -1.75, 1.57, 1.75, 1.57, 1.75])}

# VR 3-point fallbacks (input_interface.hpp) when no VR targets are streamed.
VR3_POSITION_DEFAULT = np.array([0.0903, 0.1615, -0.2411, 0.1280, -0.1522, -0.2461, 0.0241, -0.0081, 0.4028])
VR3_ORIENTATION_DEFAULT = np.array([0.7295, 0.3145, 0.5533, -0.2506, 0.7320, -0.2639, 0.5395, 0.3217,
                                    0.9991, 0.011, 0.0402, -0.0002])
