"""In-process hardware runtime: UR arm + cameras + optional teleop intervention.

Faithfully extracted from
``deploy_pi05_haoyuan_spacemouse_record_mp4_0708_velocity_continuous.py``
``OptimizedThreeCameraHardwareRuntime`` (lines 738-1069) with the contract changes
(CONTRACTS §1, §7, §11):

* IN-PROCESS ONLY: no pickle Bridge / ``--hardware-helper`` subprocess. The runtime
  composes concrete objects: :class:`openpi_rollout.hardware.arm.URArm`, a
  :class:`openpi_rollout.hardware.cameras.MultiCameraManager`, and an optional
  :class:`openpi_rollout.teleop.intervention.InterventionController`.
* Config comes from :class:`openpi_rollout.config.HostConfig`.
* The SpaceMouse takeover is wired through ONE clean interrupt hook: the servo loop
  polls ``should_yield`` which forwards to ``intervention.wants_control()``. When the
  arm yields, the runtime runs the takeover, then honours the "return to policy from
  the actual robot state" contract (wait ``post_release_observation_delay_s`` so the
  next observation samples the settled post-takeover state).

Camera-manager / intervention interfaces this module depends on (built by sibling
agents against CONTRACTS §7 / §10):

    MultiCameraManager:
        start() / close()
        nearest_snapshot(wall_ts) -> dict | None      # keys per §1 (see _blank_ages)
        match_step_snapshots(list[float]) -> list[dict | None]   # unique frame / step

    InterventionController:
        start() / close()
        wants_control() -> bool                        # polled every RTDE step
        run_takeover(reason: str) -> InterventionResult # (interrupted, actual_tcp_pose,
                                                        #  actual_gripper_raw, teleop_trace, reason)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from openpi_rollout.config import HostConfig
from openpi_rollout.hardware import state as state_mod
from openpi_rollout.hardware.arm import URArm

_CAMERA_ROLES = ("hand", "external", "right_wrist")


class HardwareRuntime:
    """Composes the arm, cameras, and optional intervention behind an in-process API."""

    def __init__(
        self,
        config: HostConfig,
        *,
        arm: URArm | None = None,
        camera_manager: Any | None = None,
        intervention: Any | None = None,
    ):
        self._config = config
        self._arm = arm if arm is not None else URArm(config.robot)
        self._cameras = camera_manager if camera_manager is not None else self._build_camera_manager(config)
        self._intervention = intervention if intervention is not None else self._build_intervention(config)

    # ------------------------------------------------------------------ #
    # Lazy dependency construction (best-effort; inject to override)
    # ------------------------------------------------------------------ #
    def _build_camera_manager(self, config: HostConfig) -> Any:
        from openpi_rollout.hardware.cameras import MultiCameraManager  # sibling agent module

        return MultiCameraManager(config.cameras.specs, config.cameras)

    def _build_intervention(self, config: HostConfig) -> Any | None:
        if not config.teleop.enabled:
            return None
        try:
            from openpi_rollout.teleop.intervention import InterventionController
            from openpi_rollout.teleop.spacemouse import SpaceMouseReader

            reader = SpaceMouseReader(config.teleop)
        except Exception as exc:  # pragma: no cover - optional dependency (spnav/daemon)
            print(f"[HardwareRuntime] intervention disabled (SpaceMouse init failed): {exc}")
            return None
        return InterventionController(reader, self._arm, config.teleop)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        start = getattr(self._cameras, "start", None)
        if callable(start):
            start()
        if self._intervention is not None:
            start = getattr(self._intervention, "start", None)
            if callable(start):
                start()

    def close(self) -> None:
        if self._intervention is not None:
            try:
                # InterventionController exposes stop() (not close()).
                stop = getattr(self._intervention, "stop", None) or getattr(
                    self._intervention, "close", None
                )
                if callable(stop):
                    stop()
            except Exception:
                pass
        try:
            close = getattr(self._cameras, "close", None)
            if callable(close):
                close()
        except Exception:
            pass
        self._arm.close()

    # ------------------------------------------------------------------ #
    # Accessors
    # ------------------------------------------------------------------ #
    @property
    def arm(self) -> URArm:
        return self._arm

    @property
    def intervention(self) -> Any | None:
        return self._intervention

    # ------------------------------------------------------------------ #
    # Observation — from _0708_velocity_continuous.py:969-984
    # ------------------------------------------------------------------ #
    def _state_from_robot_sample(self, sample: dict[str, Any]) -> np.ndarray:
        eef_pose = np.asarray(sample.get("eef_pose", np.zeros(6)), dtype=np.float32).reshape(6)
        tcp_wrench = np.asarray(sample.get("tcp_wrench", np.zeros(6)), dtype=np.float32).reshape(6)
        gripper_raw = float(sample.get("gripper_position", 0.0))
        return state_mod.build_state(
            tcp_pose6=eef_pose,
            gripper_raw=gripper_raw,
            max_position=float(max(self._arm.gripper.max_position, 1)),
            wrench6=tcp_wrench,
        )

    def get_observation(self) -> dict[str, Any]:
        """Nearest camera snapshot + fresh 13-D state + timestamps/age (CONTRACTS §1)."""
        request_wall_timestamp = time.time()
        snapshot = self._nearest_camera_snapshot(request_wall_timestamp)
        robot_sample = self._arm.get_dataset_robot_sample()
        state_wall_timestamp = float(robot_sample.get("timestamp", time.time()))

        obs: dict[str, Any] = dict(snapshot) if snapshot is not None else {}
        obs["state"] = self._state_from_robot_sample(robot_sample)
        obs["robot_sample"] = robot_sample
        obs["observation_wall_timestamp_unix_s"] = state_wall_timestamp
        obs["observation_camera_age_s"] = {
            role: max(0.0, state_wall_timestamp - float(obs.get(f"{role}_timestamp", state_wall_timestamp)))
            for role in _CAMERA_ROLES
        }
        # Ensure the per-role timestamp keys always exist (§1).
        for role in _CAMERA_ROLES:
            obs.setdefault(f"{role}_timestamp", state_wall_timestamp)
        return obs

    def _nearest_camera_snapshot(self, wall_timestamp_unix_s: float) -> dict[str, Any] | None:
        nearest = getattr(self._cameras, "nearest_snapshot", None)
        if not callable(nearest):
            return None
        snapshot = nearest(wall_timestamp_unix_s)
        if snapshot is None:
            return None
        return self._frames_to_obs_keys(snapshot)

    @staticmethod
    def _frames_to_obs_keys(frames: dict[str, Any]) -> dict[str, Any]:
        """Map a ``{role: CameraFrame}`` snapshot to CONTRACTS §1 obs keys
        (``{role}_image`` / ``{role}_timestamp`` / ``{role}_age_s`` / ``{role}_depth``)."""
        obs: dict[str, Any] = {}
        for role, frame in frames.items():
            rgb = getattr(frame, "rgb", None)
            if rgb is None:
                continue
            obs[f"{role}_image"] = np.asarray(rgb).copy()
            obs[f"{role}_timestamp"] = float(getattr(frame, "timestamp", 0.0))
            obs[f"{role}_age_s"] = float(getattr(frame, "age_s", 0.0))
            depth = getattr(frame, "depth", None)
            if depth is not None:
                obs[f"{role}_depth"] = np.asarray(depth).copy()
        return obs

    # ------------------------------------------------------------------ #
    # Action execution + intervention wiring — from _0708:986-1062
    # ------------------------------------------------------------------ #
    def execute_action_trajectory(
        self,
        tcp_poses: np.ndarray,
        gripper_norms: np.ndarray,
        step_indices: np.ndarray,
        *,
        step_interval_s: float,
        preview_tcp_poses: np.ndarray | None = None,
        check_target_reached: bool = True,
    ) -> dict[str, Any]:
        """Delegate the velocity-continuous batch to the arm, wire the interrupt hook to
        ``intervention.wants_control()``, run the takeover on yield, and match camera
        frames to control steps for recording."""
        started_wall = time.time()

        # Drain any live BACKGROUND (idle) takeover BEFORE servoing so a monitor-driven
        # speedL can never overlap the policy servoL on the same RTDE interface.
        # consume_background_intervention() blocks while a background takeover is in
        # progress and returns the result once it settles (intervention.py).
        if self._intervention is not None:
            consume = getattr(self._intervention, "consume_background_intervention", None)
            if callable(consume):
                bg = consume()
                if bg is not None and getattr(bg, "interrupted", False):
                    return self._background_takeover_payload(bg)

        should_yield = None
        if self._intervention is not None:
            wants = getattr(self._intervention, "wants_control", None)
            if callable(wants):
                should_yield = wants

        # Gate the SpaceMouse background monitor: while the policy is servoing it must
        # only LATCH (not drive speedL), so the mid-servo interrupt hook owns the
        # takeover. Keep the mark asserted THROUGH the takeover too (mirrors the
        # original _mark_model_command_active(True) ... finally False, mp4:2396-2419),
        # so the monitor never double-drives the RTDE interface.
        mark = getattr(self._intervention, "mark_policy_active", None) if self._intervention else None
        if callable(mark):
            mark(True)
        try:
            payload = self._arm.execute_action_trajectory(
                tcp_poses,
                gripper_norms,
                step_indices,
                step_interval_s=step_interval_s,
                preview_tcp_poses=preview_tcp_poses,
                check_target_reached=check_target_reached,
                should_yield=should_yield,
            )

            if payload.get("interrupted") and self._intervention is not None:
                payload = self._run_intervention_takeover(payload)
        finally:
            if callable(mark):
                mark(False)

        self._match_camera_frames_to_steps(payload, started_wall)
        return payload

    def _background_takeover_payload(self, result: Any) -> dict[str, Any]:
        """Wrap a drained background InterventionResult as an execute payload so the
        rollout re-observes from the settled post-takeover state (no steps executed)."""
        delay_s = float(self._config.teleop.post_release_observation_delay_s)
        if delay_s > 0.0:
            time.sleep(delay_s)
        payload: dict[str, Any] = {
            "interrupted": True,
            "spacemouse_interrupted": True,
            "spacemouse_reason": str(getattr(result, "reason", "during_inference_or_idle")),
            "step_results": [],
        }
        actual_tcp_pose = getattr(result, "actual_tcp_pose", None)
        if actual_tcp_pose is not None:
            payload["actual_tcp_pose"] = np.asarray(actual_tcp_pose, dtype=np.float64).reshape(6)
        actual_gripper_raw = getattr(result, "actual_gripper_raw", None)
        if actual_gripper_raw is not None:
            payload["actual_gripper_raw"] = float(actual_gripper_raw)
        teleop_trace = getattr(result, "teleop_trace", None)
        if teleop_trace is not None:
            payload["spacemouse_teleop_trace"] = teleop_trace
        return payload

    def _run_intervention_takeover(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Hand control to the SpaceMouse, then return to the policy from the settled
        robot state (CONTRACTS §7)."""
        reason = str(payload.get("interrupt_reason") or "during_model_trajectory")
        run_takeover = getattr(self._intervention, "run_takeover", None)
        if not callable(run_takeover):
            return payload

        result = run_takeover(reason)
        # InterventionResult(interrupted, actual_tcp_pose, actual_gripper_raw, teleop_trace, reason)
        payload["spacemouse_interrupted"] = bool(getattr(result, "interrupted", True))
        payload["spacemouse_reason"] = str(getattr(result, "reason", reason))
        teleop_trace = getattr(result, "teleop_trace", None)
        if teleop_trace is not None:
            payload["spacemouse_teleop_trace"] = teleop_trace
        actual_tcp_pose = getattr(result, "actual_tcp_pose", None)
        if actual_tcp_pose is not None:
            payload["actual_tcp_pose"] = np.asarray(actual_tcp_pose, dtype=np.float64).reshape(6)
        actual_gripper_raw = getattr(result, "actual_gripper_raw", None)
        if actual_gripper_raw is not None:
            payload["actual_gripper_raw"] = float(actual_gripper_raw)

        # Return to the policy from the ACTUAL robot state: settle before re-observing so
        # the next observation reflects where teleop left the arm (not a stale setpoint).
        delay_s = float(self._config.teleop.post_release_observation_delay_s)
        if delay_s > 0.0:
            time.sleep(delay_s)
        return payload

    def _match_camera_frames_to_steps(self, payload: dict[str, Any], started_wall: float) -> None:
        """Attach a unique camera frame to each executed step for recording. from _0708:1032-1056."""
        match = getattr(self._cameras, "match_step_snapshots", None)
        step_results = list(payload.get("step_results", []))
        if not callable(match) or not step_results:
            return
        step_wall_timestamps = [
            float(
                (step_result.get("robot_sample") or {}).get(
                    "timestamp", started_wall + float(step_result.get("command_elapsed_s", 0.0))
                )
            )
            for step_result in step_results
        ]
        matched = match(step_wall_timestamps)
        for step_result, step_wall, snapshot in zip(step_results, step_wall_timestamps, matched, strict=True):
            robot_sample = step_result.get("robot_sample") or {}
            if snapshot is not None and robot_sample:
                # match_step_snapshots returns {role: CameraFrame}; map to §1 obs keys.
                snapshot = self._frames_to_obs_keys(snapshot)
                snapshot["state"] = self._state_from_robot_sample(robot_sample)
                snapshot["robot_sample"] = robot_sample
                snapshot["matched_step_wall_timestamp_unix_s"] = float(step_wall)
                step_result["rollout_observation"] = snapshot

    # ------------------------------------------------------------------ #
    # Reset / gripper / stop (delegate to arm)
    # ------------------------------------------------------------------ #
    def move_home(self, *, close_gripper: bool = False) -> dict[str, Any]:
        return self._arm.move_home(close_gripper=close_gripper)

    def move_to_tcp_pose(
        self, tcp_pose: np.ndarray, *, close_gripper: bool = False, gripper_norm: float | None = None
    ) -> dict[str, Any]:
        return self._arm.move_to_tcp_pose(tcp_pose, close_gripper=close_gripper, gripper_norm=gripper_norm)

    def open_gripper(self, gripper_norm: float | None = None) -> dict[str, Any]:
        return self._arm.open_gripper(gripper_norm)

    def stop_motion(self) -> dict[str, Any]:
        return self._arm.stop_motion()
