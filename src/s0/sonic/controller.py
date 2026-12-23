# Copyright (c) 2025-2026 The SIMPLE Authors
# SPDX-License-Identifier: MIT

"""In-process SONIC whole-body controller: a Python port of the simulation path of
gear_sonic_deploy's g1_deploy_onnx_ref (C++/TensorRT).

One ``step(proprio)`` per 20 ms control tick runs, in the controller's
``--sim-lockstep`` order: input handling, the 10 Hz planner, then the control
tick (state history, encoder, decoder, Dex3 hands, frame advance and plan
merge). Inputs are the controller's ZMQ topics (``command``, ``planner``, and
``pose`` v4 tokens), either as packed messages via ``send`` or through the
typed methods. ``get_synced`` returns the ``g1_debug`` packet fields that
SIMPLE's WbcDebugSubscriber exposes.

Left out of the port: the hardware path (DDS, TensorRT, threads, safety
monitors), the INIT ramp, reference CSV motions, SMPL/streamed-joint pose
messages and encoder mode 2. On its first control tick SONIC holds frame 0 of
the first plan instead of the default reference motion's first frame.
"""
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from simple.core.action import ActionCmd
from simple.utils import resolve_data_path

from . import quat
from .params import (ACTION_SCALE, BOXING_MODES, CRAWLING, DEFAULT_ANGLES, HAND_DEFAULT, HAND_KD, HAND_KP,
                     HAND_MAX, HAND_MAX_DELTA, HAND_MIN, IDLE, ISAACLAB_TO_MUJOCO, KDS, KPS, LOWER_BODY_ISAACLAB,
                     LOWER_BODY_MUJOCO_ORDER, MUJOCO_TO_ISAACLAB, RUN, SQUAT_MODES, STATIC_MODES,
                     UPPER_BODY_ISAACLAB, VR3_ORIENTATION_DEFAULT, VR3_POSITION_DEFAULT)
from .planner import Motion, Planner, merge

# The stance encoder drops these (unused by every encoder mode) from the release encoder input;
# the encoder layout is picked by the checkpoint's input size.
ENCODER_DROPPED = {"motion_root_z_position_10frame_step5", "motion_root_z_position"}
HEADER_SIZE = 1280  # packed ZMQ message header (gear_sonic zmq_planner_sender)
DTYPES = {"f32": np.float32, "f64": np.float64, "i32": np.int32, "i64": np.int64, "u8": np.uint8, "bool": np.bool_}
# Observation sizes (g1_deploy_onnx_ref GetObservationRegistry) of the supported entries.
OBS_DIMS = {
    "token_state": 64, "his_base_angular_velocity_10frame_step1": 30,
    "his_body_joint_positions_10frame_step1": 290, "his_body_joint_velocities_10frame_step1": 290,
    "his_last_actions_10frame_step1": 290, "his_gravity_dir_10frame_step1": 30,
    "encoder_mode_4": 4, "motion_joint_positions_10frame_step5": 290,
    "motion_joint_velocities_10frame_step5": 290, "motion_root_z_position_10frame_step5": 10,
    "motion_root_z_position": 1, "motion_anchor_orientation": 6, "motion_anchor_orientation_10frame_step5": 60,
    "motion_joint_positions_lowerbody_10frame_step5": 120,
    "motion_joint_velocities_lowerbody_10frame_step5": 120, "vr_3point_local_target": 9,
    "vr_3point_local_orn_target": 12, "smpl_joints_10frame_step1": 720,
    "smpl_anchor_orientation_10frame_step1": 60, "motion_joint_positions_wrists_10frame_step1": 60,
}
HISTORY = 10
PLANNER_EVERY = 5          # control ticks per planner tick (0.1 s / 0.02 s)
PLANNER_TIMEOUT_TICKS = 50  # no planner message for 1 s: fall back to IDLE
REPLAN_INTERVAL_S = {RUN: 0.1, CRAWLING: 0.2}  # others (boxing included): 1.0 s
ADAPT_TRIGGER, ADAPT_STOP, RECOVER_TRIGGER = 0.10, 0.05, 0.045  # idle readapt (rad, mean lower-body error)


def _asset(name) -> str:
    """The local path of a SONIC file, downloaded with gear_sonic.zip if missing."""
    return resolve_data_path(f"gear_sonic/{name}", auto_download=True)


def _config() -> dict:
    return yaml.safe_load(Path(_asset("policy/release/observation_config.yaml")).read_text())


def _session(name, *layouts):
    """Network NAME on its shared portable TensorRT engine, as scripts/run_replay_wbc.sh runs the C++ controller (replay
    and sim2sim): same networks, same kernels (s0.sonic.trt_session). Returned with the layout matching its input size."""
    from .trt_session import PortableTrtSession

    session = PortableTrtSession(name)
    for layout in layouts:
        if session.get_inputs()[0].shape[1] == layout["size"]:
            return session, layout
    raise ValueError(f"{name}: input size differs from observation_config.yaml")


def release_encoder():
    """SONIC's release encoder: (session, its input layout, the observations each encoder mode requires)."""
    config = _config()["encoder"]
    names = [o["name"] for o in config["encoder_observations"] if o.get("enabled", True)]
    encoder, layout = _session("model_encoder", _layout(names), _layout(n for n in names if n not in ENCODER_DROPPED))
    return encoder, layout, {m["mode_id"]: set(m["required_observations"]) for m in config["encoder_modes"]}


def encode(encoder, layout, values: dict) -> np.ndarray:
    """The encoder's 64-value token for the observations ``values`` (name -> array)."""
    obs = np.zeros((1, layout["size"]), np.float32)
    _put(obs, layout, values)
    return encoder.run(None, {encoder.get_inputs()[0].name: obs})[0].reshape(64).astype(np.float64)


class SonicController:
    def __init__(self):
        self.decoder_layout = _layout(o["name"] for o in _config()["observations"] if o.get("enabled", True))
        self.decoder, _ = _session("model_decoder", self.decoder_layout)
        self.encoder, self.encoder_layout, self.encoder_required = release_encoder()
        self.planner_model = Planner()
        self.reset()

    def reset(self):
        """Forget everything; the next ``command(start=True, ...)`` engages SONIC again."""
        self.started = self.stopped = False
        self.active = None                       # "planner" or "streamed"
        self._command = self._planner_msg = self._pose_msg = None
        self.planner_enabled = self.planner_initialized = False
        self.ticks_without_planner = 0
        self.movement = _movement(IDLE, (0, 0, 0), (1, 0, 0), -1.0, -1.0)
        self.last_movement = _movement(IDLE, (0, 0, 0), (1, 0, 0), -1.0, -1.0)
        self.replan_timer = np.float32(0)
        self.new_plan = None
        self.motion = self.planner_motion = None
        self.frame, self.play, self.play_next_tick = 0, False, False
        self.upper_body = (False, np.zeros(17), np.zeros(17))   # (active, position, velocity)
        self.hands = (False, HAND_DEFAULT["left"].copy(), HAND_DEFAULT["right"].copy())
        self.vr3 = (False, VR3_POSITION_DEFAULT.copy(), VR3_ORIENTATION_DEFAULT.copy())
        self.last_vr3_active = False
        self.external_token = None
        self.init_base_quat, self.delta_heading = None, 0.0
        self.reinit_heading, self.init_ref_root = False, np.array([1.0, 0, 0, 0])
        self.readapt_targets, self.readapt_state = None, "IDLE"
        self.history = deque(maxlen=HISTORY)
        self.action = np.zeros(29, np.float32)        # raw decoder output, IsaacLab order
        self.hand_action = {"left": np.zeros(7), "right": np.zeros(7)}
        self.token = np.zeros(64)
        self.ticks = self.index = 0
        self.synced = None

    # ------------------------------------------------------------------ inputs
    def send(self, message: bytes):
        """Accept a packed message from gear_sonic's zmq_planner_sender builders."""
        for topic in ("command", "planner", "pose"):
            if message.startswith(topic.encode()):
                fields = _unpack(message[len(topic):])
                break
        else:
            raise ValueError(f"unsupported SONIC message topic: {message[:16]!r}")
        if topic == "command":
            self.command(*(bool(fields[k].ravel()[0]) for k in ("start", "stop", "planner")))
        elif topic == "planner":
            self.planner(int(fields["mode"].ravel()[0]), fields["movement"], fields["facing"],
                         *(float(fields[k].ravel()[0]) if k in fields else -1.0 for k in ("speed", "height")),
                         **{k: fields.get(k) for k in ("upper_body_position", "upper_body_velocity",
                                                       "left_hand_joints", "right_hand_joints",
                                                       "vr_position", "vr_orientation")})
        else:
            if "token_state" not in fields:
                raise ValueError("only pose protocol v4 (token_state) is supported")
            self.pose(fields["token_state"], fields.get("left_hand_joints"), fields.get("right_hand_joints"))

    def command(self, start, stop, planner):
        self._command = (bool(start), bool(stop), bool(planner))

    def planner(self, mode, movement, facing, speed=-1.0, height=-1.0, upper_body_position=None,
                upper_body_velocity=None, left_hand_joints=None, right_hand_joints=None,
                vr_position=None, vr_orientation=None):
        """Planner command; arrays are in the wire order (upper body IsaacLab, hands MuJoCo, quats wxyz)."""
        f32 = lambda v: np.asarray(v, np.float32).astype(np.float64).ravel()  # noqa: E731 - wire precision
        if upper_body_position is not None:
            velocity = self.upper_body[2] if upper_body_velocity is None else f32(upper_body_velocity)
            self.upper_body = (self.upper_body[0], f32(upper_body_position), velocity)
        if left_hand_joints is not None or right_hand_joints is not None:
            self.hands = (self.hands[0],
                          self.hands[1] if left_hand_joints is None else f32(left_hand_joints),
                          self.hands[2] if right_hand_joints is None else f32(right_hand_joints))
        if vr_position is not None:
            orientation = VR3_ORIENTATION_DEFAULT if vr_orientation is None else f32(vr_orientation)
            self.vr3 = (True, f32(vr_position), orientation)
        else:
            self.vr3 = (False, self.vr3[1], self.vr3[2])
        self._planner_msg = dict(movement=_movement(int(mode), f32(movement), f32(facing), float(np.float32(speed)),
                                                    float(np.float32(height))),
                                 upper_body=upper_body_position is not None,
                                 hands=left_hand_joints is not None or right_hand_joints is not None)

    def pose(self, token_state, left_hand_joints=None, right_hand_joints=None):
        """Streamed v4 token (encoder bypassed) with optional Dex3 targets (MuJoCo order)."""
        token = np.asarray(token_state, np.float32).astype(np.float64).ravel()
        if token.shape != (64,):
            raise ValueError("SONIC token must have 64 values")
        hands = (left_hand_joints is not None or right_hand_joints is not None,
                 *(HAND_DEFAULT[s] if h is None else np.asarray(h, np.float32).astype(np.float64)
                   for s, h in (("left", left_hand_joints), ("right", right_hand_joints))))
        self._pose_msg = (token, hands)

    def track(self, motion: Motion, left_hand=None, right_hand=None):
        """Engage SONIC on ``motion`` through its own encoder: no planner and no streamed tokens. The reference is
        held at frame 0 (its joints for all future frames, zero velocities) until ``play`` is set, then plays one
        frame per tick and rewinds at its end. Its heading is anchored on the robot's at the first tick. Hand
        targets (MuJoCo order) replace the defaults; ``hands`` may be updated between ticks."""
        self.reset()
        self.started, self.active = True, "streamed"
        self.motion, self.frame, self.play, self.reinit_heading = motion, 0, False, True
        if left_hand is not None or right_hand is not None:
            self.hands = (True, *(HAND_DEFAULT[s] if h is None else np.asarray(h, np.float64)
                                  for s, h in (("left", left_hand), ("right", right_hand))))

    def hold(self, root, body_qpos, left_hand_qpos, right_hand_qpos):
        """Engage SONIC holding a whole-body pose at rest (``track`` on a one-frame Motion with zero velocities):
        ``root`` is the pelvis pose (pos + quat wxyz), ``body_qpos`` the 29 body joint angles in the robot's MuJoCo
        order (that of its proprio) and ``*_hand_qpos`` each hand's 7 Dex3 joint angles in its motor order."""
        root = np.asarray(root, np.float64)
        body = np.asarray(body_qpos, np.float64)
        hands = [np.asarray(h, np.float64) for h in (left_hand_qpos, right_hand_qpos)]
        if root.shape != (7,) or body.shape != (29,) or any(h.shape != (7,) for h in hands):
            raise ValueError(f"hold needs a (7,) root, (29,) body and (7,) hands, got {root.shape}, {body.shape}, "
                             f"{[h.shape for h in hands]}")
        body = body[MUJOCO_TO_ISAACLAB][None]
        self.track(Motion(root[None, :3], root[None, 3:], body, np.zeros_like(body)), *hands)

    # ----------------------------------------------------------------- outputs
    def get_synced(self):
        """The latest g1_debug fields (WbcDebugSubscriber.get_synced layout), None before CONTROL.

        As on the wire, ``token`` is this tick's token while ``q_target`` and the
        hand actions are the previous tick's command (the state-logger snapshot)."""
        return None if self.synced is None else {k: v.copy() if isinstance(v, np.ndarray) else v
                                                for k, v in self.synced.items()}

    age_s = 0.0  # in-process packets are never stale

    def close(self):
        pass

    # -------------------------------------------------------------------- tick
    def step(self, proprio):
        """One 20 ms control tick on SIMPLE proprio (G1Sonic.prepare_obs()).

        Returns this tick's command for env.step (a "wbc_torque" ActionCmd: the body and Dex3 PD targets in MuJoCo
        order, the token and the g1_debug snapshot) or None when SONIC is not controlling (not started, or stopped)."""
        # The controller reads float32 DDS LowState.
        state = {k: np.asarray(v, np.float32).astype(np.float64) for k, v in (
            ("q", proprio["body_q"]), ("dq", proprio["body_dq"]), ("quat", proprio["floating_base_pose"][3:7]),
            ("gyro", proprio["floating_base_vel"][3:6]), ("left_hand_q", proprio["left_hand_q"]),
            ("right_hand_q", proprio["right_hand_q"]))}
        self._handle_input()
        if self.planner_enabled and (not self.planner_initialized or self.ticks % PLANNER_EVERY == 0):
            self._run_planner(state)
        self.ticks += 1
        if self.motion is None and self.started and not self.stopped:
            self._advance(state)  # adopt the first plan before its first control tick
        if self.stopped or not self.started or (self.motion is None and self.external_token is None):
            self.synced = None
            return None
        cmd = self._control(state)
        hand_gains = [np.float32(cmd["hand_kp"])] * 7, [np.float32(cmd["hand_kd"])] * 7  # float32, as Dex3 HandCmd
        return ActionCmd("wbc_torque", low_cmd=_motor_cmds(cmd["q_target"], cmd["kp"], cmd["kd"]), use_sensor=False,
                         left_hand_cmd=_motor_cmds(cmd["left_hand_q"], *hand_gains),
                         right_hand_cmd=_motor_cmds(cmd["right_hand_q"], *hand_gains),
                         token=cmd["token"], wbc_debug=self.get_synced())

    def _handle_input(self):
        if self._command is not None:
            start, stop, planner = self._command
            self._command = None
            if stop:  # SONIC stops commanding until reset()
                self.stopped, self.planner_enabled = True, False
            mode = "planner" if planner else "streamed"
            if mode != self.active:
                self.active = mode
                self.play = False
                if mode == "planner":
                    if self._planner_msg is not None:
                        self.upper_body = (self._planner_msg["upper_body"], *self.upper_body[1:])
                        self.hands = (self._planner_msg["hands"], *self.hands[1:])
                else:  # safety reset into streamed tokens: hold a copy of the tracked motion
                    self.movement = _movement(IDLE, (0, 0, 0), (1, 0, 0), -1.0, -1.0)
                    self.external_token, self.reinit_heading = None, True
                    self.planner_enabled = self.planner_initialized = False
                    self._planner_msg = None
                    self.motion = None if self.motion is None else self.motion.copy()
                    self.planner_motion = self.new_plan = None
            if start and not self.started:
                self.started = True
                self.play, self.reinit_heading = False, True
            if self.active == "planner" and self.started and not self.planner_enabled:
                self.planner_enabled = True
                self.movement = _movement(IDLE, (0, 0, 0), (1, 0, 0), -1.0, -1.0)
        if self.active == "streamed" and self._pose_msg is not None:
            self.external_token, self.hands = self._pose_msg
            self.play = True
        self._pose_msg = None
        if self.play_next_tick:  # the first plan was adopted last tick: play it from the robot's heading now
            self.play = self.reinit_heading = True
            self.play_next_tick = False
        if self.active == "planner" and self.planner_enabled and self.planner_initialized:
            msg = self._planner_msg
            if msg is not None:
                self.ticks_without_planner = 0
                self.upper_body = (msg["upper_body"], *self.upper_body[1:])
                self.hands = (msg["hands"], *self.hands[1:])
                mode, movement, facing, speed, height = msg["movement"]
                if mode in SQUAT_MODES and height < 0.2:
                    height = 0.2
                if mode in STATIC_MODES:
                    speed = -1.0
                self.movement = _movement(mode, _normalize(movement), _normalize(facing), speed, height)
                self._planner_msg = None
            else:
                self.ticks_without_planner += 1
                if self.ticks_without_planner >= PLANNER_TIMEOUT_TICKS:
                    self.upper_body, self.hands = (False, *self.upper_body[1:]), (False, *self.hands[1:])
                    self.movement = _movement(IDLE, (0, 0, 0), self.movement[2], -1.0, -1.0)
        if self.vr3[0] != self.last_vr3_active and self.motion is not None and self.motion.encode_mode >= 0:
            self.motion.encode_mode = 1 if self.vr3[0] else 0
        self.last_vr3_active = self.vr3[0]

    def _run_planner(self, state):
        if not self.planner_initialized:
            self.planner_motion = None
            self.new_plan = self.planner_model.initialize(state["q"])
            self.planner_initialized = True
            return
        if self.planner_motion is None:
            return
        mode, movement, facing, speed, height = self.movement
        last = self.last_movement
        self.replan_timer += np.float32(0.1)
        interval = REPLAN_INTERVAL_S.get(mode, 1.0)
        due = self.replan_timer >= np.float32(interval)
        if due:
            self.replan_timer = np.float32(0)
        # Replans on any bitwise command change; moving modes also on speed/direction or the timer.
        if not (mode != last[0] or not np.array_equal(facing, last[2]) or height != last[4]
                or (mode not in STATIC_MODES and (speed != last[3] or not np.array_equal(movement, last[1])
                                                  or (due and speed != 0)))):
            return
        self.last_movement = self.movement
        self.new_plan = self.planner_model.update(self.frame, self.planner_motion, self.movement)

    def _control(self, state):
        q_isaac = state["q"][MUJOCO_TO_ISAACLAB] - DEFAULT_ANGLES[MUJOCO_TO_ISAACLAB]
        frame = (state["quat"], state["gyro"], q_isaac, state["dq"][MUJOCO_TO_ISAACLAB],
                 self.action.astype(np.float64), self.hand_action)
        if not self.history:
            # First tick after an engage (reset/track/hold): fill the decoder's history with this state, as the C++
            # controller's is when its policy engages (it logs the robot every tick from startup). Zero padding (an
            # upside-down gravity, no motion) made the release decoder kick: holding a standing pose, the feet slid
            # 13.4/5.2 mm in the first three ticks, 0.2/0.1 mm with this.
            self.history.extend([frame] * (HISTORY - 1))
        self.history.append(frame)
        if self.reinit_heading:
            self.init_base_quat, self.delta_heading = state["quat"], 0.0
            self.reinit_heading = False
            if self.motion is not None:
                self.init_ref_root = self.motion.root_quat[min(self.frame, len(self.motion) - 1)]
        if self.frame == 0 and self.motion is not None:
            self.init_ref_root = self.motion.root_quat[0]
        if self.external_token is not None:
            self.token = self.external_token
        else:
            self.token = self._encode(state)
        obs = np.zeros((1, self.decoder_layout["size"]), np.float32)
        frames = list(self.history)
        frames = [None] * (HISTORY - len(frames)) + frames  # oldest first (always full: see the first-tick fill)
        _put(obs, self.decoder_layout, {
            "token_state": self.token,
            "his_base_angular_velocity_10frame_step1": [np.zeros(3) if f is None else f[1] for f in frames],
            "his_body_joint_positions_10frame_step1": [np.zeros(29) if f is None else f[2] for f in frames],
            "his_body_joint_velocities_10frame_step1": [np.zeros(29) if f is None else f[3] for f in frames],
            "his_last_actions_10frame_step1": [np.zeros(29) if f is None else f[4] for f in frames],
            # A padded frame's all-zero quaternion rotates gravity to +z, as in the C++ logger.
            "his_gravity_dir_10frame_step1": [quat.rotate(quat.conj(np.zeros(4) if f is None else f[0]), [0, 0, -1.0])
                                              for f in frames],
        })
        self.action = self.decoder.run(None, {self.decoder.get_inputs()[0].name: obs})[0].reshape(29)
        q_target = (DEFAULT_ANGLES + self.action[ISAACLAB_TO_MUJOCO] * ACTION_SCALE).astype(np.float32)
        hands = {s: self.hands[1 + i] if self.hands[0] else HAND_DEFAULT[s] for i, s in enumerate(("left", "right"))}
        # float32, as the C++ controller's Dex3 HandCmd carries it (the body targets are float32 too).
        hand_target = {s: _hand_command(hands[s], state[f"{s}_hand_q"], s).astype(np.float32).astype(np.float64)
                       for s in hands}
        prev = frames[-1]
        self.synced = {
            "index": self.index, "token": self.token.copy(),
            "q_target": DEFAULT_ANGLES + prev[4][ISAACLAB_TO_MUJOCO] * ACTION_SCALE,
            "dq_target": np.zeros(29), "tau_ff": np.zeros(29),
            "kp": KPS.astype(np.float64), "kd": KDS.astype(np.float64),
            "left_hand_action": prev[5]["left"].copy(), "right_hand_action": prev[5]["right"].copy(),
            "init_base_quat": None if self.init_base_quat is None else self.init_base_quat.copy(),
            "delta_heading": self.delta_heading,
        }
        self.index += 1
        self.hand_action = hands
        if self.external_token is None:  # lockstep: streamed tokens freeze the reference cursor
            self._advance(state)
        return {"q_target": q_target.astype(np.float64), "kp": KPS.astype(np.float64), "kd": KDS.astype(np.float64),
                "left_hand_q": hand_target["left"], "right_hand_q": hand_target["right"],
                "hand_kp": HAND_KP, "hand_kd": HAND_KD, "token": self.token.copy()}

    # ----------------------------------------------------------- observations
    def _encode(self, state):
        motion, mode = self.motion, self.motion.encode_mode
        if mode not in (0, 1):
            raise NotImplementedError(f"SONIC encoder mode {mode} is not ported")
        last = len(motion) - 1

        def ahead(step):  # future frames; held at the current frame while not playing
            if not self.play:
                return np.full(10, min(self.frame, last))
            return np.minimum(self.frame + step * np.arange(10), last)
        velocity_ids = np.minimum(self.frame + 5 * np.arange(10), last)
        apply = quat.mul(quat.yaw_quat(quat.heading(self.init_base_quat)),
                         quat.yaw_quat(-quat.heading(self.init_ref_root)))
        if self.delta_heading != 0.0:
            apply = quat.mul(quat.yaw_quat(self.delta_heading), apply)

        def anchor(ids):
            return [quat.matrix(quat.mul(quat.conj(state["quat"]), quat.mul(apply, motion.root_quat[f])))[:, :2]
                    for f in ids]
        joint_pos, joint_vel = motion.joint_pos[ahead(5)], motion.joint_vel[velocity_ids]
        if not self.play:
            joint_vel = np.zeros_like(joint_vel)
        values = {"encoder_mode_4": [mode, 0, 0, 0]}
        if mode == 0:
            if self.upper_body[0]:
                joint_pos = joint_pos.copy()
                joint_pos[:, UPPER_BODY_ISAACLAB] = self.upper_body[1]
                if self.play:
                    joint_vel = joint_vel.copy()
                    joint_vel[:, UPPER_BODY_ISAACLAB] = self.upper_body[2]
            values.update({"motion_joint_positions_10frame_step5": joint_pos,
                           "motion_joint_velocities_10frame_step5": joint_vel,
                           "motion_anchor_orientation_10frame_step5": anchor(ahead(5))})
        else:
            values.update({"motion_joint_positions_lowerbody_10frame_step5": joint_pos[:, LOWER_BODY_MUJOCO_ORDER],
                           "motion_joint_velocities_lowerbody_10frame_step5": joint_vel[:, LOWER_BODY_MUJOCO_ORDER],
                           "vr_3point_local_target": self.vr3[1], "vr_3point_local_orn_target": self.vr3[2],
                           "motion_anchor_orientation": anchor(ahead(1)[:1])})
        if set(values) != self.encoder_required[mode]:
            raise ValueError(f"observation_config.yaml encoder mode {mode} differs from the port")
        return encode(self.encoder, self.encoder_layout, values)

    # --------------------------------------------------------- frame advance
    def _advance(self, state):
        """Adopt or cross-fade a new plan, then advance the reference one frame."""
        if self.planner_enabled and self.planner_initialized and self.new_plan is not None:
            plan, self.new_plan = self.new_plan, None
            if self.planner_motion is None:  # first plan: playback starts on the next tick
                plan.encode_mode = 0
                self.planner_motion = self.motion = plan
                self.frame, self.readapt_targets = 0, None
                self.play_next_tick = True
                return
            merged = merge(self.planner_motion, self.frame, plan, self.planner_model.gen_frame)
            if merged is not None:
                self.planner_motion = self.motion = merged
                self.frame, self.readapt_targets = 0, None
        if self.motion is None or not self.play:
            return
        if self.motion is self.planner_motion:
            frame = self.frame + 1
            if frame >= len(self.motion):
                frame = len(self.motion) - 1
                if self.movement[0] == IDLE:
                    self._idle_readapt(frame, state["q"])
            self.frame = frame
        else:  # held streamed-token motion: play to the end, then rewind
            self.frame += 1
            if self.frame >= len(self.motion):
                self.play, self.frame, self.reinit_heading = False, 0, True

    def _idle_readapt(self, frame, q_mujoco):
        """Blend the last plan frame's legs toward (large error) or back from the measured pose."""
        targets = self.motion.joint_pos[frame]
        if self.readapt_targets is None:
            self.readapt_targets, self.readapt_state = targets[LOWER_BODY_ISAACLAB].copy(), "IDLE"
        actual = q_mujoco[MUJOCO_TO_ISAACLAB][LOWER_BODY_ISAACLAB]
        error = np.mean(np.abs(targets[LOWER_BODY_ISAACLAB] - actual))
        if self.readapt_state == "IDLE":
            self.readapt_state = ("ADAPTING" if error > ADAPT_TRIGGER else
                                  "RECOVERING" if error < RECOVER_TRIGGER else "IDLE")
        elif self.readapt_state == "ADAPTING" and error < ADAPT_STOP:
            self.readapt_state = "IDLE"
        elif self.readapt_state == "RECOVERING" and error > ADAPT_TRIGGER:
            self.readapt_state = "ADAPTING"
        if self.readapt_state == "ADAPTING":
            targets[LOWER_BODY_ISAACLAB] = 0.98 * targets[LOWER_BODY_ISAACLAB] + 0.02 * actual
        elif self.readapt_state == "RECOVERING":
            targets[LOWER_BODY_ISAACLAB] = 0.98 * targets[LOWER_BODY_ISAACLAB] + 0.02 * self.readapt_targets


def _movement(mode, movement, facing, speed, height):
    return (int(mode), np.asarray(movement, float), np.asarray(facing, float), float(speed), float(height))


def _normalize(v):
    return np.asarray(v, float) / max(np.linalg.norm(v), 1e-12)


def _hand_command(target, measured, side):
    """Dex3 writeOnce: clip to the joint limits, then move at most 0.25 rad from the measured joints."""
    q = np.where((target > 0) & (HAND_MAX[side] > 0), np.minimum(target, HAND_MAX[side]), target)
    q = np.where((q < 0) & (HAND_MIN[side] < 0), np.maximum(q, HAND_MIN[side]), q)
    return measured + np.clip(q - measured, -HAND_MAX_DELTA, HAND_MAX_DELTA)


def _layout(names):
    layout, offset = {}, 0
    for name in names:
        if name not in OBS_DIMS:
            raise ValueError(f"SONIC observation {name} is not ported")
        layout[name] = (offset, offset + OBS_DIMS[name])
        offset += OBS_DIMS[name]
    layout["size"] = offset
    return layout


def _put(obs, layout, values):
    for name, value in values.items():
        a, b = layout[name]
        obs[0, a:b] = np.asarray(value, np.float64).ravel()


def _unpack(data):
    header = json.loads(data[:HEADER_SIZE].rstrip(b"\x00").decode())
    fields, offset = {}, HEADER_SIZE
    for field in header["fields"]:
        dtype = np.dtype(DTYPES[field["dtype"]]).newbyteorder("<")
        count = int(np.prod(field["shape"])) if field["shape"] else 1
        fields[field["name"]] = np.frombuffer(data, dtype, count, offset).reshape(field["shape"])
        offset += count * dtype.itemsize
    return fields


def _motor_cmds(q, kp, kd):
    """The fields of a Unitree LowCmd_/HandCmd_ that G1Sonic.apply_action reads."""
    return SimpleNamespace(motor_cmd=[SimpleNamespace(q=float(a), dq=0.0, kp=float(b), kd=float(c), tau=0.0)
                                      for a, b, c in zip(q, kp, kd)])
