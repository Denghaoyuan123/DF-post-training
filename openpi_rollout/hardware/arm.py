"""UR arm (RTDE) motion: velocity-continuous Hermite servo streamer + resets.

Faithfully extracted and merged from:
  * ``deploy_pi05_haoyuan.py`` — ``URArmRuntime`` RTDE init, ``get_actual_tcp_pose`` /
    ``get_tcp_wrench`` / ``get_gripper_position_raw`` / ``build_state`` / ``move_home``
    / ``close`` (lines 1374-1832).
  * ``deploy_pi05_haoyuan_spacemouse_record_mp4.py`` — ``_hermite_interp``,
    ``_trajectory_node_velocities``, ``_trajectory_segment_duration_s``,
    ``_stream_servo_trajectory``, ``_stream_servo_to_pose``, ``_wait_until_tcp_target``,
    ``get_dataset_robot_sample``, ``open_gripper``, ``stop_motion`` (lines 1780-2148,
    1845-1868, 2421-2588) and ``NoTricksSpaceMouseURArmRuntime`` move-to-pose reset
    logic from the _0608 file (lines 909-1109).
  * ``deploy_pi05_haoyuan_spacemouse_record_mp4_0708_velocity_continuous.py`` —
    ``OptimizedNoTricksSpaceMouseURArmRuntime`` boundary-velocity memory + preview
    planning + deferred batch telemetry + ``zeroFtSensor`` (lines 327-738).

Contract changes (CONTRACTS §2, §6, §11):
  (a) Takes a :class:`openpi_rollout.config.RobotConfig`; no argparse Namespace globals.
  (b) DROPS forceMode / hybrid motion<->force switching entirely.
  (c) The 4 SpaceMouse takeover exceptions are collapsed into ONE clean interrupt
      hook: methods accept ``should_yield: Callable[[], bool] | None`` which the
      servo loop polls every RTDE step. When it fires, motion is halted and the call
      returns with ``interrupted=True`` (the actual teleop takeover is driven by
      :class:`openpi_rollout.teleop.intervention.InterventionController` in the runtime).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from openpi_rollout.config import RobotConfig
from openpi_rollout.hardware import state as state_mod
from openpi_rollout.hardware.gripper import RobotiqGripperClient

# --- servo / wait tolerances (from deploy_pi05_haoyuan.py:52,58-61) ---------- #
DEFAULT_SERVO_STOP_ACCEL = 10.0
ACTION_WAIT_POS_TOL_M = 0.003
ACTION_WAIT_ROT_TOL_RAD = 0.03
ACTION_WAIT_TIMEOUT_S = 8.0
ACTION_WAIT_POLL_S = 0.02

# --- reset timing (from deploy_pi05_haoyuan.py:45-47) ------------------------ #
RESET_SPEEDSTOP_WAIT_S = 0.1
RESET_LIFT_WAIT_S = 0.2
RESET_MOVEJ_SETTLE_S = 0.5

# --- trajectory boundary-velocity memory (from _0708_velocity_continuous.py:61-64)
DEFAULT_TRAJECTORY_BOUNDARY_VELOCITY_BLEND = 0.75
DEFAULT_TRAJECTORY_BOUNDARY_VELOCITY_TIMEOUT_S = 0.25
DEFAULT_TRAJECTORY_BOUNDARY_MAX_POSE_GAP_M = 0.030
DEFAULT_TRAJECTORY_BOUNDARY_MAX_ROT_GAP_RAD = 0.20


class _YieldToTeleop(Exception):
    """Internal control-flow signal: the servo loop's ``should_yield`` hook fired.

    Collapses the legacy SpaceMouseTakeoverRequested / PolicyTeleopInterruptRequested /
    SpaceMouseInterventionComplete / FarXTransitionComplete exceptions into one.
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class URArm:
    """UR arm RTDE control/receive + Robotiq gripper, with a Hermite servo streamer."""

    def __init__(self, config: RobotConfig):
        try:
            from rtde_control import RTDEControlInterface
            from rtde_receive import RTDEReceiveInterface
        except ImportError as exc:  # pragma: no cover - hardware dependency
            raise RuntimeError(
                "ur_rtde is unavailable. Install rtde_control/rtde_receive in the "
                "hardware environment."
            ) from exc

        self._config = config
        # from deploy_pi05_haoyuan.py:1419-1451 (retry loop simplified to the common path)
        try:
            self._control = RTDEControlInterface(config.ip, float(config.rtde_control_frequency_hz))
        except TypeError:
            self._control = RTDEControlInterface(config.ip)
        self._receive = RTDEReceiveInterface(config.ip)
        self._gripper = RobotiqGripperClient(config)

        self._rtde_control_period_s = 1.0 / max(float(config.rtde_control_frequency_hz), 1.0)
        self._servo_control_enabled = True
        self._rtde_motion_mode: str | None = None  # "servo" | "speed" | None
        self._trajectory_velocity_state: dict[str, Any] | None = None

        self._last_valid_tcp_pose: np.ndarray | None = None
        self._last_valid_tcp_wrench: np.ndarray | None = None
        self._last_valid_gripper_raw: float | None = None

        if bool(config.zero_ft_sensor):
            self._zero_ft_sensor()

    # ------------------------------------------------------------------ #
    # F/T sensor bias (NOT force control) — from _0708_velocity_continuous.py:341-357
    # ------------------------------------------------------------------ #
    def _zero_ft_sensor(self) -> None:
        try:
            self._control.zeroFtSensor()
            import time

            time.sleep(0.05)
            wrench = np.asarray(self.get_tcp_wrench(), dtype=np.float64).reshape(6)
            print(
                "[URArm] zeroFtSensor applied at startup; post-zero wrench=",
                np.array2string(wrench, precision=3, suppress_small=True),
            )
        except Exception as exc:  # pragma: no cover - hardware dependency
            print(f"[URArm] zeroFtSensor warning: {exc}")

    # ------------------------------------------------------------------ #
    # State reads (finite-guarded, hold last-valid) — haoyuan:1477-1523
    # ------------------------------------------------------------------ #
    def get_actual_tcp_pose(self) -> np.ndarray:
        tcp_pose = np.asarray(self._receive.getActualTCPPose(), dtype=np.float64)
        if tcp_pose.shape != (6,):
            raise RuntimeError(f"Unexpected TCP pose shape: {tcp_pose.shape}")
        if np.all(np.isfinite(tcp_pose)):
            self._last_valid_tcp_pose = tcp_pose
            return tcp_pose
        if self._last_valid_tcp_pose is not None:
            return self._last_valid_tcp_pose.copy()
        raise RuntimeError("Received non-finite TCP pose from RTDE.")

    def get_tcp_wrench(self) -> np.ndarray:
        tcp_wrench = np.asarray(self._receive.getActualTCPForce(), dtype=np.float64)
        if tcp_wrench.shape != (6,):
            raise RuntimeError(f"Unexpected TCP wrench shape: {tcp_wrench.shape}")
        if np.all(np.isfinite(tcp_wrench)):
            self._last_valid_tcp_wrench = tcp_wrench
            return tcp_wrench
        if self._last_valid_tcp_wrench is not None:
            return self._last_valid_tcp_wrench.copy()
        raise RuntimeError("Received non-finite TCP wrench from RTDE.")

    def get_gripper_position_raw(self) -> float:
        try:
            value = float(self._gripper.get_current_position())
        except Exception:
            value = float("nan")
        if np.isfinite(value):
            self._last_valid_gripper_raw = value
            return value
        if self._last_valid_gripper_raw is not None:
            return float(self._last_valid_gripper_raw)
        raise RuntimeError("Failed to read gripper position.")

    def build_state(self) -> np.ndarray:
        """Raw 13-D proprio state (recorded verbatim). from haoyuan:1511-1523."""
        return state_mod.build_state(
            tcp_pose6=self.get_actual_tcp_pose(),
            gripper_raw=self.get_gripper_position_raw(),
            max_position=float(max(self._gripper.max_position, 1)),
            wrench6=self.get_tcp_wrench(),
        )

    def get_dataset_robot_sample(self) -> dict[str, Any]:
        """Raw robot sample used to build the recorded/observed state. from mp4:1845-1868."""
        import time

        receive = self._receive
        joint_state = np.asarray(receive.getActualQ(), dtype=np.float64)
        eef_pose = self.get_actual_tcp_pose()
        tcp_wrench = self.get_tcp_wrench()
        if hasattr(receive, "getJointTorques"):
            joint_torque = np.asarray(receive.getJointTorques(), dtype=np.float64)
            joint_torque_method = "getJointTorques"
        elif hasattr(receive, "getActualCurrentAsTorque"):
            joint_torque = np.asarray(receive.getActualCurrentAsTorque(), dtype=np.float64)
            joint_torque_method = "getActualCurrentAsTorque"
        else:
            joint_torque = np.full((6,), np.nan, dtype=np.float64)
            joint_torque_method = "unavailable"
        return {
            "timestamp": float(time.time()),
            "joint_state": joint_state,
            "eef_pose": eef_pose,
            "tcp_wrench": tcp_wrench,
            "joint_torque": joint_torque,
            "joint_torque_method": joint_torque_method,
            "gripper_position": float(self.get_gripper_position_raw()),
        }

    # ------------------------------------------------------------------ #
    # SO(3) / timing helpers (delegate to state.py)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rotvec_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
        return state_mod.rotvec_to_rotmat(rotvec)

    @staticmethod
    def _rotmat_to_rotvec(rotmat: np.ndarray) -> np.ndarray:
        return state_mod.rotmat_to_rotvec(rotmat)

    def _interpolate_rotvec_geodesic(self, a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
        return state_mod.interpolate_rotvec_geodesic(a, b, alpha)

    def _rotvec_geodesic_error_rad(self, a: np.ndarray, b: np.ndarray) -> float:
        return state_mod.rotvec_geodesic_error_rad(a, b)

    def _tcp_pose_error(self, current_pose: np.ndarray, target_pose: np.ndarray) -> tuple[float, float]:
        pos_err = float(np.max(np.abs(current_pose[:3] - target_pose[:3])))
        rot_err = self._rotvec_geodesic_error_rad(current_pose[3:], target_pose[3:])
        return pos_err, rot_err

    def _tcp_target_reached(
        self, current_pose: np.ndarray, target_pose: np.ndarray, *, pos_tol_m: float, rot_tol_rad: float
    ) -> bool:
        pos_err, rot_err = self._tcp_pose_error(current_pose, target_pose)
        return pos_err <= pos_tol_m and rot_err <= rot_tol_rad

    def _servo_motion_duration_s(self, start_pose: np.ndarray, target_pose: np.ndarray) -> float:
        # from deploy_pi05_haoyuan.py:1463-1475 (action_interval floor dropped: use rtde period)
        translation_delta_m = float(np.linalg.norm(target_pose[:3] - start_pose[:3]))
        rotation_delta_rad = self._rotvec_geodesic_error_rad(start_pose[3:], target_pose[3:])
        translation_speed_mps = max(float(self._config.linear_speed), 1e-6)
        angular_speed_rps = max(float(self._config.angular_speed), 1e-6)
        return max(
            translation_delta_m / translation_speed_mps,
            rotation_delta_rad / angular_speed_rps,
            self._rtde_control_period_s,
        )

    def _trajectory_segment_duration_s(
        self, start_pose: np.ndarray, target_pose: np.ndarray, desired_duration_s: float
    ) -> float:
        # from mp4:1983-1998
        translation_delta_m = float(np.linalg.norm(target_pose[:3] - start_pose[:3]))
        rotation_delta_rad = self._rotvec_geodesic_error_rad(start_pose[3:], target_pose[3:])
        translation_speed_mps = max(float(self._config.linear_speed), 1e-6)
        angular_speed_rps = max(float(self._config.angular_speed), 1e-6)
        return max(
            float(desired_duration_s),
            translation_delta_m / translation_speed_mps,
            rotation_delta_rad / angular_speed_rps,
            self._rtde_control_period_s,
        )

    @staticmethod
    def _hermite_interp(
        p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, duration_s: float, alpha: float
    ) -> np.ndarray:
        # from mp4:1937-1953
        u = float(np.clip(alpha, 0.0, 1.0))
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        return h00 * p0 + h10 * float(duration_s) * v0 + h01 * p1 + h11 * float(duration_s) * v1

    @staticmethod
    def _trajectory_node_velocities(
        values: np.ndarray, times_s: np.ndarray, *, max_norm: float | None = None
    ) -> np.ndarray:
        # from mp4:1955-1981 (centered finite differences, sign-consistent, norm-capped)
        points = np.asarray(values, dtype=np.float64)
        times = np.asarray(times_s, dtype=np.float64)
        velocities = np.zeros_like(points, dtype=np.float64)
        if len(points) < 3:
            return velocities
        for idx in range(1, len(points) - 1):
            prev_dt = max(float(times[idx] - times[idx - 1]), 1e-6)
            next_dt = max(float(times[idx + 1] - times[idx]), 1e-6)
            prev_v = (points[idx] - points[idx - 1]) / prev_dt
            next_v = (points[idx + 1] - points[idx]) / next_dt
            if float(np.dot(prev_v, next_v)) <= 0.0:
                continue
            velocity = 0.5 * (prev_v + next_v)
            if max_norm is not None:
                norm = float(np.linalg.norm(velocity))
                if norm > max_norm > 0.0:
                    velocity = velocity * (float(max_norm) / norm)
            velocities[idx] = velocity
        return velocities

    @staticmethod
    def _clamp_vector_norm(vector: np.ndarray, max_norm: float) -> np.ndarray:
        # from _0708_velocity_continuous.py:417-424
        value = np.asarray(vector, dtype=np.float64).reshape(3)
        limit = float(max_norm)
        norm = float(np.linalg.norm(value))
        if norm > limit > 0.0:
            return value * (limit / norm)
        return value

    # ------------------------------------------------------------------ #
    # RTDE motion-mode / stop primitives (also used by the teleop takeover)
    # ------------------------------------------------------------------ #
    def _call_control_stop(self, method_name: str, *args: float) -> None:
        method = getattr(self._control, method_name, None)
        if not callable(method):
            return
        try:
            method(*args)
        except TypeError:
            try:
                method()
            except Exception:
                pass
        except Exception:
            pass

    def halt_motion(self, *, force_servo: bool = False, force_speed: bool = False) -> None:
        """Stop whichever RTDE motion mode is active. from mp4:1780-1789."""
        if force_servo or self._rtde_motion_mode == "servo":
            self._call_control_stop("servoStop", DEFAULT_SERVO_STOP_ACCEL)
            if self._rtde_motion_mode == "servo":
                self._rtde_motion_mode = None
        if force_speed or self._rtde_motion_mode == "speed":
            self._call_control_stop("speedStop")
            if self._rtde_motion_mode == "speed":
                self._rtde_motion_mode = None

    def speed_l(self, velocity6: np.ndarray, acceleration: float, time_s: float) -> None:
        """Cartesian velocity command (used by the teleop takeover in intervention)."""
        self._control.speedL(np.asarray(velocity6, dtype=np.float64).reshape(6).tolist(), float(acceleration), float(time_s))
        self._rtde_motion_mode = "speed"

    def command_gripper_raw(self, raw_position: int) -> int:
        return self._gripper.command_position(int(raw_position))

    def command_gripper_norm(self, gripper_norm: float) -> int:
        return self._gripper.command_norm(gripper_norm)

    @property
    def gripper(self) -> RobotiqGripperClient:
        return self._gripper

    @property
    def config(self) -> RobotConfig:
        return self._config

    @property
    def gripper_open_norm(self) -> float:
        """Open position norm (used by teleop gripper-open button)."""
        return float(self._config.gripper_open_norm)

    def _clear_trajectory_velocity_memory(self) -> None:
        self._trajectory_velocity_state = None

    # ------------------------------------------------------------------ #
    # Single-pose servo streamer (interruptible) — mp4:1903-1935
    # ------------------------------------------------------------------ #
    def _stream_servo_to_pose(
        self,
        target_pose: np.ndarray,
        duration_s: float,
        *,
        should_yield: Callable[[], bool] | None = None,
    ) -> None:
        if not self._servo_control_enabled:
            raise RuntimeError("servo control has been disabled after a previous RTDE servo failure.")

        # A discrete single-pose servo breaks the trajectory velocity memory chain.
        self._clear_trajectory_velocity_memory()
        target_pose = np.asarray(target_pose, dtype=np.float64).reshape(6)
        start_pose = self.get_actual_tcp_pose()
        servo_duration_s = max(float(duration_s), self._servo_motion_duration_s(start_pose, target_pose))
        step_count = max(1, int(round(servo_duration_s / self._rtde_control_period_s)))
        translation_delta = target_pose[:3] - start_pose[:3]

        if self._rtde_motion_mode == "speed":
            self.halt_motion(force_speed=True)
        self._rtde_motion_mode = "servo"

        for step_idx in range(step_count):
            if should_yield is not None and should_yield():
                self.halt_motion(force_servo=True)
                raise _YieldToTeleop("during_model_servo")
            alpha = float(step_idx + 1) / float(step_count)
            interp_position = start_pose[:3] + translation_delta * alpha
            interp_rotvec = self._interpolate_rotvec_geodesic(start_pose[3:], target_pose[3:], alpha)
            command_pose = np.concatenate([interp_position, interp_rotvec], dtype=np.float64)
            if step_idx == step_count - 1:
                command_pose = target_pose
            t_start = self._control.initPeriod()
            self._control.servoL(
                command_pose.tolist(),
                0.0,
                0.0,
                self._rtde_control_period_s,
                self._config.servo_lookahead_time_s,
                self._config.servo_gain,
            )
            self._control.waitPeriod(t_start)

    def _wait_until_tcp_target(
        self,
        target_pose: np.ndarray,
        *,
        pos_tol_m: float,
        rot_tol_rad: float,
        timeout_s: float,
        keep_servoing: bool,
        should_yield: Callable[[], bool] | None = None,
    ) -> tuple[bool, np.ndarray, float]:
        # from mp4:2122-2147
        import time

        started_at = time.monotonic()
        last_pose = self.get_actual_tcp_pose()
        while True:
            if should_yield is not None and should_yield():
                self.halt_motion(force_servo=True)
                raise _YieldToTeleop("during_target_wait")
            if self._tcp_target_reached(last_pose, target_pose, pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad):
                return True, last_pose, time.monotonic() - started_at
            elapsed = time.monotonic() - started_at
            if elapsed >= timeout_s:
                return False, last_pose, elapsed
            if keep_servoing and self._servo_control_enabled:
                self._stream_servo_to_pose(target_pose, self._rtde_control_period_s, should_yield=should_yield)
            else:
                time.sleep(ACTION_WAIT_POLL_S)
            last_pose = self.get_actual_tcp_pose()

    # ------------------------------------------------------------------ #
    # Boundary-velocity memory — _0708_velocity_continuous.py:446-553
    # ------------------------------------------------------------------ #
    def _blend_compatible_boundary_velocity(
        self, *, carried_velocity: np.ndarray, nominal_velocity: np.ndarray, max_norm: float
    ) -> tuple[np.ndarray, bool, float]:
        carried = self._clamp_vector_norm(carried_velocity, max_norm)
        nominal = self._clamp_vector_norm(nominal_velocity, max_norm)
        carried_norm = float(np.linalg.norm(carried))
        nominal_norm = float(np.linalg.norm(nominal))
        if carried_norm <= 1e-8 or nominal_norm <= 1e-8:
            return nominal, False, float("nan")
        cosine = float(np.dot(carried, nominal) / (carried_norm * nominal_norm))
        if cosine < -0.10:
            return nominal, False, cosine
        carry_weight = float(DEFAULT_TRAJECTORY_BOUNDARY_VELOCITY_BLEND)
        blended = carry_weight * carried + (1.0 - carry_weight) * nominal
        return self._clamp_vector_norm(blended, max_norm), True, cosine

    def _boundary_velocity_from_memory(
        self, *, start_pose: np.ndarray, positions: np.ndarray, rot_coords: np.ndarray, times_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        import time

        stats: dict[str, Any] = {
            "enabled": True,
            "applied": False,
            "reason": "no_previous_velocity",
            "age_s": float("nan"),
            "pose_gap_m": float("nan"),
            "rotation_gap_rad": float("nan"),
            "position_direction_cosine": float("nan"),
            "rotation_direction_cosine": float("nan"),
        }
        zero = np.zeros((3,), dtype=np.float64)
        state = self._trajectory_velocity_state
        if state is None:
            return zero, zero, stats
        if len(positions) < 2 or len(rot_coords) < 2:
            stats["reason"] = "insufficient_targets"
            return zero, zero, stats

        now = time.monotonic()
        age_s = float(now - float(state.get("finished_monotonic", now)))
        previous_pose = np.asarray(state.get("pose", start_pose), dtype=np.float64).reshape(6)
        pose_gap_m = float(np.linalg.norm(np.asarray(start_pose[:3], dtype=np.float64) - previous_pose[:3]))
        rotation_gap_rad = self._rotvec_geodesic_error_rad(start_pose[3:6], previous_pose[3:6])
        stats.update({"age_s": age_s, "pose_gap_m": pose_gap_m, "rotation_gap_rad": float(rotation_gap_rad)})
        if age_s > DEFAULT_TRAJECTORY_BOUNDARY_VELOCITY_TIMEOUT_S:
            stats["reason"] = "stale_previous_velocity"
            return zero, zero, stats
        if pose_gap_m > DEFAULT_TRAJECTORY_BOUNDARY_MAX_POSE_GAP_M:
            stats["reason"] = "pose_gap_too_large"
            return zero, zero, stats
        if rotation_gap_rad > DEFAULT_TRAJECTORY_BOUNDARY_MAX_ROT_GAP_RAD:
            stats["reason"] = "rotation_gap_too_large"
            return zero, zero, stats

        first_dt = max(float(times_s[1] - times_s[0]), 1e-6)
        nominal_position_velocity = (positions[1] - positions[0]) / first_dt
        nominal_rotation_velocity = (rot_coords[1] - rot_coords[0]) / first_dt
        position_velocity, position_applied, position_cos = self._blend_compatible_boundary_velocity(
            carried_velocity=np.asarray(state.get("linear_velocity", zero), dtype=np.float64),
            nominal_velocity=nominal_position_velocity,
            max_norm=max(float(self._config.linear_speed), 1e-6),
        )
        rotation_velocity, rotation_applied, rotation_cos = self._blend_compatible_boundary_velocity(
            carried_velocity=np.asarray(state.get("angular_velocity", zero), dtype=np.float64),
            nominal_velocity=nominal_rotation_velocity,
            max_norm=max(float(self._config.angular_speed), 1e-6),
        )
        applied = bool(position_applied or rotation_applied)
        used_nominal = not applied and (
            float(np.linalg.norm(position_velocity)) > 1e-8 or float(np.linalg.norm(rotation_velocity)) > 1e-8
        )
        stats.update(
            {
                "applied": applied,
                "reason": "compatible_previous_velocity"
                if applied
                else ("used_nominal_boundary_velocity" if used_nominal else "direction_incompatible_or_stationary"),
                "position_direction_cosine": float(position_cos),
                "rotation_direction_cosine": float(rotation_cos),
            }
        )
        return position_velocity, rotation_velocity, stats

    # ------------------------------------------------------------------ #
    # Velocity-continuous trajectory streamer — merges mp4:2000-2120 with the
    # _0708 boundary-velocity + preview + deferred-telemetry optimizations.
    # ------------------------------------------------------------------ #
    def _stream_servo_trajectory(
        self,
        target_poses: np.ndarray,
        gripper_norms: np.ndarray,
        step_indices: np.ndarray,
        *,
        step_interval_s: float,
        preview_tcp_poses: np.ndarray | None,
        step_results: list[dict[str, Any]],
        command_state: dict[str, Any],
        should_yield: Callable[[], bool] | None,
    ) -> None:
        import time

        if not self._servo_control_enabled:
            raise RuntimeError("servo control has been disabled after a previous RTDE servo failure.")

        targets = np.asarray(target_poses, dtype=np.float64).reshape(-1, 6)
        grippers = np.asarray(gripper_norms, dtype=np.float64).reshape(-1)
        original_step_indices = np.asarray(step_indices, dtype=np.int64).reshape(-1)
        if len(targets) == 0:
            return
        if len(grippers) != len(targets) or len(original_step_indices) != len(targets):
            raise RuntimeError("Trajectory target, gripper, and step index counts do not match.")

        # Preview waypoints extend the spline past the executed window so boundary
        # velocities are continuous across RPCs (they are planned but NOT executed).
        if preview_tcp_poses is None:
            preview_targets = np.zeros((0, 6), dtype=np.float64)
        else:
            preview_arr = np.asarray(preview_tcp_poses, dtype=np.float64).reshape(-1, 6)
            preview_targets = preview_arr[np.all(np.isfinite(preview_arr), axis=1)] if len(preview_arr) else preview_arr

        started_at = time.monotonic()
        start_pose = self.get_actual_tcp_pose()
        planning_targets = (
            np.concatenate([targets, preview_targets], axis=0) if len(preview_targets) > 0 else targets
        )
        nodes = np.concatenate([start_pose.reshape(1, 6), planning_targets], axis=0)
        segment_durations = np.asarray(
            [
                self._trajectory_segment_duration_s(nodes[idx], nodes[idx + 1], step_interval_s)
                for idx in range(len(planning_targets))
            ],
            dtype=np.float64,
        )
        times_s = np.concatenate([[0.0], np.cumsum(segment_durations)])
        positions = nodes[:, :3].astype(np.float64, copy=True)
        rotations = [self._rotvec_to_rotmat(pose[3:6]) for pose in nodes]
        # SO(3) log coordinates for orientation timing (continuous angular velocity).
        rot_coords = np.zeros((len(nodes), 3), dtype=np.float64)
        for idx in range(len(nodes) - 1):
            relative_rot = rotations[idx].T @ rotations[idx + 1]
            rot_coords[idx + 1] = rot_coords[idx] + self._rotmat_to_rotvec(relative_rot)

        position_velocities = self._trajectory_node_velocities(
            positions, times_s, max_norm=max(float(self._config.linear_speed), 1e-6)
        )
        rotation_velocities = self._trajectory_node_velocities(
            rot_coords, times_s, max_norm=max(float(self._config.angular_speed), 1e-6)
        )
        boundary_position_velocity, boundary_rotation_velocity, boundary_stats = self._boundary_velocity_from_memory(
            start_pose=start_pose, positions=positions, rot_coords=rot_coords, times_s=times_s
        )
        position_velocities[0] = boundary_position_velocity
        rotation_velocities[0] = boundary_rotation_velocity

        if self._rtde_motion_mode == "speed":
            self.halt_motion(force_speed=True)
        self._rtde_motion_mode = "servo"

        # Deferred batch telemetry: read RTDE state only at batch boundaries; use
        # commanded waypoints as the lightweight per-step rollout state.
        previous_pose = start_pose.copy()
        batch_wrench = self.get_tcp_wrench()
        previous_gripper_raw = float(self.get_gripper_position_raw())
        last_gripper_command_raw = int(round(previous_gripper_raw))

        for segment_idx, target_pose in enumerate(targets):
            if should_yield is not None and should_yield():
                self.halt_motion(force_servo=True)
                raise _YieldToTeleop("during_model_trajectory")
            segment_started_wall = time.time()
            observation_sample = {
                "timestamp": float(segment_started_wall),
                "joint_state": np.full((6,), np.nan, dtype=np.float64),
                "eef_pose": previous_pose.copy(),
                "tcp_wrench": batch_wrench.copy(),
                "joint_torque": np.full((6,), np.nan, dtype=np.float64),
                "joint_torque_method": "deferred_batch_boundary_telemetry",
                "gripper_position": float(previous_gripper_raw),
            }
            guarded_gripper_norm = float(np.clip(grippers[segment_idx], 0.0, 1.0))
            desired_gripper_raw = self._gripper.normalized_to_raw(guarded_gripper_norm)
            if desired_gripper_raw != last_gripper_command_raw:
                gripper_raw = self._gripper.command_position(desired_gripper_raw)
                last_gripper_command_raw = int(round(gripper_raw))
            else:
                gripper_raw = float(last_gripper_command_raw)
            command_state["last_gripper_raw"] = float(gripper_raw)

            duration_s = float(segment_durations[segment_idx])
            servo_step_count = max(1, int(round(duration_s / self._rtde_control_period_s)))
            pos0 = positions[segment_idx]
            pos1 = positions[segment_idx + 1]
            pos_v0 = position_velocities[segment_idx]
            pos_v1 = position_velocities[segment_idx + 1]
            rot_q0 = rot_coords[segment_idx]
            rot_q1 = rot_coords[segment_idx + 1]
            rot_v0 = rotation_velocities[segment_idx]
            rot_v1 = rotation_velocities[segment_idx + 1]
            base_rotation = rotations[segment_idx]

            for servo_step_idx in range(servo_step_count):
                if should_yield is not None and should_yield():
                    self.halt_motion(force_servo=True)
                    raise _YieldToTeleop("during_model_trajectory")
                alpha = float(servo_step_idx + 1) / float(servo_step_count)
                interp_position = self._hermite_interp(pos0, pos1, pos_v0, pos_v1, duration_s, alpha)
                interp_rot_coord = self._hermite_interp(rot_q0, rot_q1, rot_v0, rot_v1, duration_s, alpha)
                interp_delta_rot = self._rotvec_to_rotmat(interp_rot_coord - rot_q0)
                interp_rotvec = self._rotmat_to_rotvec(base_rotation @ interp_delta_rot)
                command_pose = np.concatenate([interp_position, interp_rotvec], dtype=np.float64)
                if servo_step_idx == servo_step_count - 1:
                    command_pose = target_pose
                t_start = self._control.initPeriod()
                self._control.servoL(
                    command_pose.tolist(),
                    0.0,
                    0.0,
                    self._rtde_control_period_s,
                    self._config.servo_lookahead_time_s,
                    self._config.servo_gain,
                )
                self._control.waitPeriod(t_start)

            step_results.append(
                {
                    "step_idx": int(original_step_indices[segment_idx]),
                    "commanded_tcp_pose": target_pose.copy(),
                    "commanded_gripper_raw": float(gripper_raw),
                    "commanded_gripper_norm": float(np.clip(guarded_gripper_norm, 0.0, 1.0)),
                    "actual_tcp_pose": target_pose.copy(),
                    "actual_gripper_raw": float(gripper_raw),
                    "actual_pose_source": "commanded_waypoint_estimate",
                    "target_reached": True,
                    "target_check_skipped": True,
                    "wait_time_s": 0.0,
                    "pos_err_m": float("nan"),
                    "rot_err_rad": float("nan"),
                    "command_elapsed_s": float(time.monotonic() - started_at),
                    "trajectory_segment_duration_s": float(duration_s),
                    "trajectory_segment_steps": int(servo_step_count),
                    "trajectory_preview_count": int(len(preview_targets)),
                    "trajectory_boundary_velocity_carried": bool(boundary_stats.get("applied", False)),
                    "trajectory_boundary_velocity_reason": str(boundary_stats.get("reason", "")),
                    "robot_sample": observation_sample,
                }
            )
            previous_pose = target_pose.copy()
            previous_gripper_raw = float(gripper_raw)

        final_node_index = len(targets)
        self._trajectory_velocity_state = {
            "pose": targets[-1].copy(),
            "linear_velocity": position_velocities[final_node_index].copy(),
            "angular_velocity": rotation_velocities[final_node_index].copy(),
            "finished_monotonic": time.monotonic(),
            "preview_count": int(len(preview_targets)),
        }

    def execute_action_trajectory(
        self,
        tcp_poses: np.ndarray,
        gripper_norms: np.ndarray,
        step_indices: np.ndarray,
        *,
        step_interval_s: float,
        preview_tcp_poses: np.ndarray | None = None,
        check_target_reached: bool = True,
        wait_pos_tol_m: float = ACTION_WAIT_POS_TOL_M,
        wait_rot_tol_rad: float = ACTION_WAIT_ROT_TOL_RAD,
        wait_timeout_s: float = ACTION_WAIT_TIMEOUT_S,
        should_yield: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Stream an executable window of TCP waypoints as one velocity-continuous batch.

        ``should_yield`` is polled every RTDE step; when it fires, motion halts and the
        returned payload has ``interrupted=True`` (the caller drives the teleop takeover).
        from mp4:2470-2588 (locked exec) + _0708:986-1062 (preview wrapper + final pose).
        """
        target_poses = np.asarray(tcp_poses, dtype=np.float64).reshape(-1, 6)
        grippers = np.asarray(gripper_norms, dtype=np.float64).reshape(-1)
        original_step_indices = np.asarray(step_indices, dtype=np.int64).reshape(-1)
        if len(target_poses) == 0:
            raise RuntimeError("Cannot execute an empty policy trajectory.")
        if len(grippers) != len(target_poses) or len(original_step_indices) != len(target_poses):
            raise RuntimeError("Trajectory target, gripper, and step index counts do not match.")

        step_results: list[dict[str, Any]] = []
        command_state: dict[str, Any] = {"last_gripper_raw": None}
        final_target_pose = np.asarray(target_poses[-1], dtype=np.float64)

        try:
            self._stream_servo_trajectory(
                target_poses,
                grippers,
                original_step_indices,
                step_interval_s=max(self._rtde_control_period_s, float(step_interval_s)),
                preview_tcp_poses=preview_tcp_poses,
                step_results=step_results,
                command_state=command_state,
                should_yield=should_yield,
            )
            if check_target_reached:
                target_reached, final_pose, wait_time_s = self._wait_until_tcp_target(
                    final_target_pose,
                    pos_tol_m=wait_pos_tol_m,
                    rot_tol_rad=wait_rot_tol_rad,
                    timeout_s=wait_timeout_s,
                    keep_servoing=True,
                    should_yield=should_yield,
                )
            else:
                target_reached = True
                final_pose = self.get_actual_tcp_pose()
                wait_time_s = 0.0
        except _YieldToTeleop as exc:
            self.halt_motion(force_servo=True, force_speed=True)
            actual_pose = self.get_actual_tcp_pose()
            actual_gripper = self.get_gripper_position_raw()
            current_idx = min(len(step_results), len(target_poses) - 1)
            pos_err_m, rot_err_rad = self._tcp_pose_error(actual_pose, target_poses[current_idx])
            return {
                "trajectory_streamed": True,
                "interrupted": True,
                "interrupt_reason": exc.reason,
                "step_results": step_results,
                "commanded_tcp_pose": np.asarray(target_poses[current_idx], dtype=np.float64),
                "commanded_gripper_raw": float(
                    command_state["last_gripper_raw"]
                    if command_state.get("last_gripper_raw") is not None
                    else actual_gripper
                ),
                "actual_tcp_pose": actual_pose,
                "actual_gripper_raw": float(actual_gripper),
                "target_reached": False,
                "wait_time_s": 0.0,
                "pos_err_m": float(pos_err_m),
                "rot_err_rad": float(rot_err_rad),
            }

        # Replace the final step's estimated pose with the one measured batch-end pose.
        if step_results:
            pos_err_m, rot_err_rad = self._tcp_pose_error(final_pose, final_target_pose)
            step_results[-1].update(
                {
                    "actual_tcp_pose": np.asarray(final_pose, dtype=np.float64),
                    "actual_pose_source": "measured_batch_end",
                    "actual_gripper_raw": float(self.get_gripper_position_raw()),
                    "target_reached": bool(target_reached),
                    "target_check_skipped": not bool(check_target_reached),
                    "wait_time_s": float(wait_time_s),
                    "pos_err_m": float(pos_err_m),
                    "rot_err_rad": float(rot_err_rad),
                }
            )

        actual_gripper = self.get_gripper_position_raw()
        pos_err_m, rot_err_rad = self._tcp_pose_error(final_pose, final_target_pose)
        return {
            "trajectory_streamed": True,
            "interrupted": False,
            "interrupt_reason": None,
            "step_results": step_results,
            "commanded_tcp_pose": final_target_pose,
            "commanded_gripper_raw": float(
                command_state["last_gripper_raw"]
                if command_state.get("last_gripper_raw") is not None
                else actual_gripper
            ),
            "actual_tcp_pose": np.asarray(final_pose, dtype=np.float64),
            "actual_gripper_raw": float(actual_gripper),
            "target_reached": bool(target_reached),
            "wait_time_s": float(wait_time_s),
            "pos_err_m": float(pos_err_m),
            "rot_err_rad": float(rot_err_rad),
        }

    # ------------------------------------------------------------------ #
    # Resets / gripper / stop
    # ------------------------------------------------------------------ #
    def stop_motion(self) -> dict[str, Any]:
        """Halt all motion; return the settled pose/gripper. from mp4:1791-1800."""
        self.halt_motion(force_servo=True, force_speed=True)
        return {
            "actual_tcp_pose": self.get_actual_tcp_pose(),
            "actual_gripper_raw": float(self.get_gripper_position_raw()),
            "stopped": True,
        }

    def open_gripper(self, gripper_norm: float | None = None) -> dict[str, Any]:
        """Open (clamped to >= gripper_open_norm). from mp4:1802-1820."""
        self.halt_motion(force_servo=True, force_speed=True)
        open_norm = float(self._config.gripper_open_norm)
        norm = open_norm if gripper_norm is None else max(open_norm, float(np.clip(gripper_norm, 0.0, 1.0)))
        commanded_raw = self._gripper.command_norm(norm)
        return {
            "commanded_gripper_norm": float(norm),
            "commanded_gripper_raw": float(commanded_raw),
            "actual_tcp_pose": self.get_actual_tcp_pose(),
            "actual_gripper_raw": float(self.get_gripper_position_raw()),
            "target_reached": True,
        }

    def move_home(self, *, close_gripper: bool = False) -> dict[str, Any]:
        """Reset: speedStop -> blind lift by reset_lift_delta_z -> moveJ home.

        from deploy_pi05_haoyuan.py:1760-1810 (config-driven reset params).
        """
        import time

        cfg = self._config
        target_joint_pose = np.asarray(cfg.home_joint_pose, dtype=np.float64).reshape(6)
        previous_tcp_pose = self.get_actual_tcp_pose()
        previous_gripper_raw = self.get_gripper_position_raw()

        self.halt_motion(force_servo=True, force_speed=True)
        time.sleep(RESET_SPEEDSTOP_WAIT_S)

        lift_tcp_pose = previous_tcp_pose.copy()
        lift_tcp_pose[2] += float(cfg.reset_lift_delta_z)
        self._control.moveL(lift_tcp_pose.tolist(), float(cfg.reset_lift_speed), float(cfg.reset_lift_accel))
        time.sleep(RESET_LIFT_WAIT_S)

        self._control.moveJ(
            target_joint_pose.tolist(), float(cfg.reset_movej_speed), float(cfg.reset_movej_accel)
        )
        time.sleep(RESET_MOVEJ_SETTLE_S)

        commanded_gripper_raw = None
        if close_gripper:
            commanded_gripper_raw = float(self._gripper.command_position(self._gripper.max_position))

        result: dict[str, Any] = {
            "commanded_joint_pose": target_joint_pose.tolist(),
            "lift_tcp_pose": lift_tcp_pose.tolist(),
            "previous_tcp_pose": previous_tcp_pose.tolist(),
            "previous_gripper_raw": float(previous_gripper_raw),
            "actual_tcp_pose": self.get_actual_tcp_pose().tolist(),
            "actual_gripper_raw": float(self.get_gripper_position_raw()),
        }
        if commanded_gripper_raw is not None:
            result["commanded_gripper_raw"] = float(commanded_gripper_raw)
        return result

    def _try_inverse_kinematics(
        self, target_tcp_pose: np.ndarray, qnear: np.ndarray
    ) -> tuple[np.ndarray | None, str]:
        # from _0608:882-907
        get_ik = getattr(self._control, "getInverseKinematics", None)
        if not callable(get_ik):
            return None, "getInverseKinematics unavailable"
        target_list = np.asarray(target_tcp_pose, dtype=np.float64).reshape(6).tolist()
        qnear_list = np.asarray(qnear, dtype=np.float64).reshape(6).tolist()
        attempts = ((target_list, qnear_list, 1e-4, 1e-4), (target_list, qnear_list), (target_list,))
        last_error = "no valid IK solution"
        for args in attempts:
            try:
                solution = np.asarray(get_ik(*args), dtype=np.float64).reshape(-1)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if solution.size == 6 and np.all(np.isfinite(solution)):
                return solution.astype(np.float64, copy=True), f"getInverseKinematics/{len(args)}args"
            last_error = f"invalid IK result shape={solution.shape}"
        return None, last_error

    def move_to_tcp_pose(
        self,
        tcp_pose: np.ndarray,
        *,
        close_gripper: bool = False,
        gripper_norm: float | None = None,
        target_joint_pose: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Blind reset to an absolute TCP pose: lift -> translate xyz -> orient, with a
        moveJ (IK/home) fallback if the linear reset misses. from _0608:909-1109 (trimmed:
        drops the teleop control-restart / model-command-active machinery)."""
        import time

        cfg = self._config
        target_tcp_pose = np.asarray(tcp_pose, dtype=np.float64).reshape(6)
        previous_joint_pose = np.asarray(self._receive.getActualQ(), dtype=np.float64)
        previous_tcp_pose = self.get_actual_tcp_pose()

        self.halt_motion(force_servo=True, force_speed=True)
        time.sleep(RESET_SPEEDSTOP_WAIT_S)

        lift_speed = max(1e-3, min(float(cfg.linear_speed), float(cfg.reset_lift_speed)))
        lift_acc = max(1e-3, min(float(cfg.linear_acceleration), float(cfg.reset_lift_accel)))
        home_speed = max(1e-3, float(cfg.linear_speed))
        home_acc = max(1e-3, float(cfg.linear_acceleration))

        lift_tcp_pose = previous_tcp_pose.copy()
        lift_tcp_pose[2] += float(cfg.reset_lift_delta_z)
        self._control.moveL(lift_tcp_pose.tolist(), lift_speed, lift_acc)
        time.sleep(RESET_LIFT_WAIT_S)

        translation_target = target_tcp_pose.copy()
        translation_target[3:6] = lift_tcp_pose[3:6]
        self._control.moveL(translation_target.tolist(), home_speed, home_acc)
        time.sleep(RESET_MOVEJ_SETTLE_S)

        self._control.moveL(target_tcp_pose.tolist(), home_speed, home_acc)
        time.sleep(RESET_MOVEJ_SETTLE_S)
        post_linear_tcp_pose = self.get_actual_tcp_pose()
        post_linear_pos_err_m = float(np.linalg.norm(post_linear_tcp_pose[:3] - target_tcp_pose[:3]))

        move_j_fallback_used = False
        move_j_fallback_reason = ""
        resolved_joint_pose = None if target_joint_pose is None else np.asarray(target_joint_pose, dtype=np.float64).reshape(6)
        if post_linear_pos_err_m > 0.02:
            ik_joint_pose, ik_status = self._try_inverse_kinematics(target_tcp_pose, previous_joint_pose)
            if ik_joint_pose is not None:
                resolved_joint_pose = ik_joint_pose
                move_j_fallback_reason = f"linear reset missed target by {post_linear_pos_err_m:.4f}m; {ik_status}"
            elif resolved_joint_pose is not None:
                move_j_fallback_reason = (
                    f"linear reset missed target by {post_linear_pos_err_m:.4f}m; IK failed ({ik_status}); "
                    "using configured home_joint_pose"
                )
            if resolved_joint_pose is not None:
                self.halt_motion(force_servo=True, force_speed=True)
                time.sleep(RESET_SPEEDSTOP_WAIT_S)
                move_j_fallback_used = True
                self._control.moveJ(
                    np.asarray(resolved_joint_pose, dtype=np.float64).reshape(6).tolist(),
                    float(cfg.reset_movej_speed),
                    float(cfg.reset_movej_accel),
                )
                time.sleep(RESET_MOVEJ_SETTLE_S)

        commanded_gripper_norm = gripper_norm
        if close_gripper:
            commanded_gripper_norm = 1.0
        commanded_gripper_raw = None
        if commanded_gripper_norm is not None:
            commanded_gripper_norm = float(np.clip(commanded_gripper_norm, float(cfg.gripper_open_norm), 1.0))
            commanded_gripper_raw = float(self._gripper.command_norm(commanded_gripper_norm))

        result: dict[str, Any] = {
            "commanded_tcp_pose": target_tcp_pose.tolist(),
            "lift_tcp_pose": lift_tcp_pose.tolist(),
            "previous_tcp_pose": previous_tcp_pose.tolist(),
            "actual_tcp_pose": self.get_actual_tcp_pose().tolist(),
            "actual_gripper_raw": float(self.get_gripper_position_raw()),
            "post_linear_pos_err_m": float(post_linear_pos_err_m),
            "move_j_fallback_used": bool(move_j_fallback_used),
        }
        if move_j_fallback_reason:
            result["move_j_fallback_reason"] = move_j_fallback_reason
        if resolved_joint_pose is not None:
            result["commanded_joint_pose"] = np.asarray(resolved_joint_pose, dtype=np.float64).tolist()
        if commanded_gripper_raw is not None:
            result["commanded_gripper_raw"] = float(commanded_gripper_raw)
            result["commanded_gripper_norm"] = float(commanded_gripper_norm)
        return result

    def close(self) -> None:
        # from deploy_pi05_haoyuan.py:1812-1832
        self.halt_motion(force_servo=True, force_speed=True)
        try:
            self._control.stopScript()
        except Exception:
            pass
        for iface in (self._control, self._receive):
            try:
                if hasattr(iface, "disconnect"):
                    iface.disconnect()
            except Exception:
                pass
        self._gripper.disconnect()
