# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

"""SONIC kinematic locomotion planner (localmotion_kplanner.hpp) on its shared portable TensorRT engine."""
from dataclasses import dataclass

import numpy as np

from . import quat
from .params import MUJOCO_TO_ISAACLAB, NUM_PLANNER_MODES, STAND_HEIGHT


@dataclass
class Motion:
    """50 Hz reference: root position/quaternion (wxyz) and IsaacLab-order joints."""
    root_pos: np.ndarray   # (T, 3)
    root_quat: np.ndarray  # (T, 4)
    joint_pos: np.ndarray  # (T, 29), absolute angles
    joint_vel: np.ndarray  # (T, 29)
    encode_mode: int = 0

    def __len__(self):
        return len(self.joint_pos)

    def copy(self):
        return Motion(self.root_pos.copy(), self.root_quat.copy(), self.joint_pos.copy(),
                      self.joint_vel.copy(), self.encode_mode)


class Planner:
    LOOK_AHEAD = 2   # frames between the current frame and the generated plan's start
    SEED = 1234

    def __init__(self):
        self._session = None
        self.context = np.zeros((4, 36), np.float32)
        self.gen_frame = 0

    @property
    def session(self):
        """The planner's engine, loaded on first use: holding a pose and streaming tokens never run it."""
        if self._session is None:
            from .trt_session import PortableTrtSession
            self._session = PortableTrtSession("planner_sonic")
        return self._session

    def initialize(self, joint_q_mujoco):
        """Plan an IDLE stand from the robot's joints; the planner frame starts at the origin, yaw 0."""
        self.context[:] = 0
        self.context[:, 2] = STAND_HEIGHT
        self.context[:, 3] = 1.0
        self.context[:, 7:] = joint_q_mujoco
        self.gen_frame = 0
        return self._run(IDLE_COMMAND)

    def update(self, current_frame, motion, command):
        """Replan from ``motion`` (the merged plan being tracked) starting LOOK_AHEAD frames ahead."""
        self.gen_frame = current_frame + self.LOOK_AHEAD
        last = len(motion) - 1
        for n in range(4):  # 4 context frames at 30 Hz, sampled from the 50 Hz motion
            f = (self.gen_frame / 50.0 + n / 30.0) * 50.0
            f0 = min(int(np.floor(f)), last)
            f1 = min(f0 + 1, last)
            w1 = f - f0
            self.context[n, 0:3] = (1 - w1) * motion.root_pos[f0] + w1 * motion.root_pos[f1]
            self.context[n, 3:7] = quat.slerp(motion.root_quat[f0], motion.root_quat[f1], w1)
            self.context[n, 7 + MUJOCO_TO_ISAACLAB] = (1 - w1) * motion.joint_pos[f0] + w1 * motion.joint_pos[f1]
        return self._run(command)

    def _run(self, command):
        mode, movement, facing, speed, height = command
        if not 0 <= mode < NUM_PLANNER_MODES:
            mode = 0
        allowed = np.zeros((1, 11), np.int64)
        allowed[0, 3:6] = 1
        qpos, frames = self.session.run(["mujoco_qpos", "num_pred_frames"], {
            "context_mujoco_qpos": self.context[None],
            "target_vel": np.array([speed], np.float32),
            "mode": np.array([mode], np.int64),
            "movement_direction": np.asarray(movement, np.float32)[None],
            "facing_direction": np.asarray(facing, np.float32)[None],
            "random_seed": np.array([self.SEED], np.int64),
            "has_specific_target": np.zeros((1, 1), np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), np.float32),
            "specific_target_headings": np.zeros((1, 4), np.float32),
            "allowed_pred_num_tokens": allowed,
            "height": np.array([height], np.float32),
        })
        n30 = int(np.asarray(frames).ravel()[0])
        qpos = qpos[0, :n30].astype(np.float64)
        if n30 > 64 or np.isnan(qpos).any():
            raise RuntimeError(f"SONIC planner returned an invalid plan ({n30} frames)")
        return _resample_50hz(qpos)


IDLE_COMMAND = (0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -1.0, -1.0)


def _resample_50hz(qpos):
    n30 = len(qpos)
    n50 = int(np.floor(n30 / 30.0 * 50))
    f30 = np.arange(n50) / 50.0 * 30
    f0 = np.floor(f30).astype(int)
    f1 = np.minimum(f0 + 1, n30 - 1)
    w1 = (f30 - f0)[:, None]
    root_pos = (1 - w1) * qpos[f0, 0:3] + w1 * qpos[f1, 0:3]
    root_quat = np.array([quat.slerp(qpos[a, 3:7], qpos[b, 3:7], t) for a, b, t in zip(f0, f1, w1[:, 0])])
    joints = (1 - w1) * qpos[f0, 7:] + w1 * qpos[f1, 7:]
    joint_pos = joints[:, MUJOCO_TO_ISAACLAB]
    joint_vel = np.empty_like(joint_pos)
    joint_vel[:-1] = np.diff(joint_pos, axis=0) * 50.0
    joint_vel[-1] = joint_vel[-2]
    return Motion(root_pos, root_quat, joint_pos, joint_vel)


def merge(old, current_frame, new, gen_frame, blend_frames=8):
    """Rebase ``old`` to ``current_frame`` and cross-fade ``new`` (starting at ``gen_frame``) in over 8 frames.

    Returns None when the plan arrived too late to overlap the remaining motion."""
    length = gen_frame - current_frame + len(new)
    if length <= 0:
        return None
    f = np.arange(length)
    f_old = np.clip(f + current_frame, 0, len(old) - 1)
    f_new = np.clip(f + current_frame - gen_frame, 0, len(new) - 1)
    w = np.clip((f - max(0, gen_frame - current_frame)) / blend_frames, 0.0, 1.0)[:, None]
    return Motion(
        (1 - w) * old.root_pos[f_old] + w * new.root_pos[f_new],
        np.array([quat.slerp(old.root_quat[a], new.root_quat[b], t)
                  for a, b, t in zip(f_old, f_new, w[:, 0])]),
        (1 - w) * old.joint_pos[f_old] + w * new.joint_pos[f_new],
        (1 - w) * old.joint_vel[f_old] + w * new.joint_vel[f_new],
        old.encode_mode)
