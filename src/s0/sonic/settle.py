# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

"""The settle: SONIC alone holds the robot's start pose (env.reset's) before an episode's actions, in place of the
GR00T lower-body RL policy (the decoupled WBC) that used to stabilize the robot.

Teleop (PicoWbcAgent.use_streamed_sonic) streams HoldTokenEncoder's tokens to the in-process SonicController until the
operator takes over, and records the number of hold steps as the episode's ``settle_steps`` (environment_config).
Replay and eval run ``settle`` for that many steps, through the C++ controller in lockstep, before the recorded frames.
Every token is a function of the start pose and the current state alone, and both controllers run the same engines, so
the settles are identical: nothing about them needs recording.

The token is SONIC's release encoder (mode 0, on the shared portable TensorRT engine) holding the start pose as
SonicController.hold does: its 29 body joints for all 10 future frames, zero velocities, and its pelvis orientation
relative to the robot's. The hands hold their start positions.
"""

from __future__ import annotations

from functools import cache

import numpy as np

SETTLE_STEPS = 50  # control steps (1 s at 50 Hz): teleop's shortest hold


@cache
def _encoder():
    from .controller import release_encoder
    return release_encoder()


class HoldTokenEncoder:
    """Encodes SONIC's token holding ``robot``'s pose at construction (the start pose): ``token()`` on the current state.
    ``hands`` are the start hand positions in WHOLE_BODY_JOINTS (natural) order, as actions carry them."""

    def __init__(self, robot):
        from simple.robots.g1_sonic import WHOLE_BODY_JOINTS

        from .params import MUJOCO_TO_ISAACLAB

        self.data = robot.mjData
        adr = np.array([robot.mjModel.joint(name).qposadr[0] for name in WHOLE_BODY_JOINTS])
        body = self.data.qpos[adr[:29]][MUJOCO_TO_ISAACLAB]  # IsaacLab order
        self.hands = self.data.qpos[adr[29:]].copy()
        self.root = self.data.qpos[3:7].copy()  # wxyz
        self.encoder, self.layout, _ = _encoder()
        self.values = {"encoder_mode_4": [0, 0, 0, 0], "motion_joint_positions_10frame_step5": np.repeat(body[None], 10, 0),
                       "motion_joint_velocities_10frame_step5": np.zeros((10, 29))}

    def token(self) -> np.ndarray:
        from . import quat
        from .controller import encode

        anchor = quat.matrix(quat.mul(quat.conj(self.data.qpos[3:7]), self.root))[:, :2]
        return encode(self.encoder, self.layout, {**self.values, "motion_anchor_orientation_10frame_step5": [anchor] * 10})


def settle(env, agent, steps: int = SETTLE_STEPS, on_token=None):
    """Step ``env`` ``steps`` times with SONIC holding the robot's current pose, through ``agent``'s lockstep
    transport (ReplayWbcAgent.dispatch_action_vector). ``on_token(token)`` runs before each step, on the state the
    token was encoded from. Returns the last observation."""
    hold = HoldTokenEncoder(agent.robot)
    observation = None
    for _ in range(steps):
        token = hold.token()
        if on_token is not None:
            on_token(token)
        observation, _, _, _, _ = env.step(agent.dispatch_action_vector(np.concatenate([token, hold.hands])))
        env.unwrapped.update_viewer()
    return observation
