"""Full-takeover SpaceMouse intervention controller ("随时干预").

Faithfully extracted from
``deploy_pi05_haoyuan_spacemouse_record_mp4.py``:
  * background monitor + ``_check_spacemouse_takeover`` + ``_model_command_active``
    gate/latch + ``takeover_mutex`` handshake, lines 1605-1741, 1780-1843;
  * ``_run_spacemouse_takeover`` (the speedL takeover loop), lines 2176-2290;
  * ``_append_spacemouse_trace_sample``, lines 2149-2174.

Contract-mandated changes (CONTRACTS §7, §11):
  * Config is :class:`openpi_rollout.config.TeleopConfig`; robot access is the
    in-process :class:`openpi_rollout.hardware.arm.URArm` (``arm._control.speedL/
    speedStop/servoStop``, ``get_actual_tcp_pose/get_tcp_wrench/
    get_gripper_position_raw``, and its gripper client).
  * The four takeover exceptions (SpaceMouseTakeoverRequested /
    PolicyTeleopInterruptRequested / SpaceMouseInterventionComplete /
    FarXTransitionComplete) collapse into ONE :class:`InterventionResult`.
  * Dropped: forceMode / hybrid motion↔force switch, control-interface restart,
    post-takeover settle, file-based teleop-interrupt (single process now).

Handshake preserved verbatim so "随时干预" stays correct:
  * ``mark_policy_active(True)`` around policy servoing; ``False`` on idle/inference.
  * While the policy is actively servoing, ONLY the servo loop starts a takeover,
    via :meth:`wants_control` polled every RTDE step; the background monitor merely
    arms a short latch.
  * While idle/inference, ONLY the background monitor starts a takeover; the
    rollout drains it via :meth:`consume_background_intervention`.
  * ``takeover_mutex`` serializes the two paths so servoL and speedL never overlap.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from openpi_rollout.config import TeleopConfig

if TYPE_CHECKING:  # avoid import cycle / hardware import at module load
    from openpi_rollout.hardware.arm import URArm

# from deploy_pi05_haoyuan.py:52
DEFAULT_SERVO_STOP_ACCEL = 10.0
# from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1454 (stop_deceleration default)
DEFAULT_STOP_DECELERATION = 5.0
# from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1453 (command_period_multiplier default)
COMMAND_PERIOD_MULTIPLIER = 0.5
# from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1629 (_spacemouse_takeover_latch_s)
TAKEOVER_LATCH_S = 0.25
# Trace cadence during takeover. Upstream used max(action_interval, command_period);
# AsyncConfig is not visible here, so a fixed default stands in (see deviations).
DEFAULT_TRACE_SAMPLE_INTERVAL_S = 0.15
# Fallback "open" aperture when the arm does not expose a gripper_open_norm; matches
# RobotConfig.gripper_open_norm (open POSITION norm = 1 - aperture; ram default 0.60).
# Live path reads arm.gripper_open_norm; this is only a safety fallback.
DEFAULT_GRIPPER_OPEN_NORM = 0.60


@dataclasses.dataclass
class InterventionResult:
    """Single result object replacing the four takeover exceptions (§7)."""

    interrupted: bool
    actual_tcp_pose: np.ndarray
    actual_gripper_raw: float
    teleop_trace: list[dict[str, Any]]
    reason: str


class InterventionController:
    """Full-takeover controller driven by a :class:`SpaceMouseReader`."""

    def __init__(self, reader, arm: "URArm", cfg: TeleopConfig):
        self._reader = reader
        self._arm = arm
        self._cfg = cfg

        # Serializes servo-loop and background-monitor takeover paths.
        self._takeover_mutex = threading.RLock()
        self._takeover_active = False

        # Handshake state (guarded by _state_lock).
        self._state_lock = threading.Lock()
        self._model_command_active = False
        self._background_takeover_active = False
        self._latched_until_s = 0.0

        # Accumulated background-takeover result awaiting drain by the rollout.
        self._bg_interrupted = False
        self._bg_trace: list[dict[str, Any]] = []
        self._bg_pose: np.ndarray | None = None
        self._bg_gripper_raw = 0.0
        self._bg_reason = ""

        self._background_stop_event = threading.Event()
        self._background_thread: threading.Thread | None = None

        self._command_period_s = max(
            1.0 / max(20.0, float(cfg.poll_hz)),
            float(cfg.command_time_s) * COMMAND_PERIOD_MULTIPLIER,
        )

        # Resolve the gripper client + its open aperture once.
        self._gripper = getattr(arm, "gripper", None) or getattr(arm, "_gripper", None)
        self._gripper_open_norm = float(getattr(arm, "gripper_open_norm", DEFAULT_GRIPPER_OPEN_NORM))

    # -- lifecycle -------------------------------------------------------- #
    def start(self) -> None:
        """Start the SpaceMouse device reader + the background monitor thread."""
        if not self._cfg.enabled:
            return
        # Start the device reader thread so has_output()/motion()/buttons() are live.
        reader_start = getattr(self._reader, "start", None)
        if callable(reader_start):
            reader_start()
        if self._background_thread is not None:
            return
        self._background_thread = threading.Thread(
            target=self._background_monitor,
            name="spacemouse-intervention-monitor",
            daemon=True,
        )
        self._background_thread.start()

    def stop(self) -> None:
        self._background_stop_event.set()
        thread = self._background_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._background_thread = None
        reader_stop = getattr(self._reader, "stop", None)
        if callable(reader_stop):
            try:
                reader_stop()
            except Exception:
                pass

    # -- servo-loop poll -------------------------------------------------- #
    def mark_policy_active(self, active: bool) -> None:
        """Gate: True while the policy is servoing, False during idle/inference."""
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1724-1726
        with self._state_lock:
            self._model_command_active = bool(active)

    def wants_control(self) -> bool:
        """Polled every RTDE step by the servo loop; True => call run_takeover().

        Mirrors ``_check_spacemouse_takeover``: request a takeover when we are not
        already in one and the SpaceMouse has output OR a fresh monitor latch is
        active (set by the background thread while the policy was servoing).
        """
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1664-1669
        if self._takeover_active:
            return False
        latch_active = time.monotonic() < self._latched_until_s
        return bool(self._reader.has_output()) or latch_active

    # -- takeover --------------------------------------------------------- #
    def run_takeover(self, reason: str) -> InterventionResult:
        """Full takeover: halt policy motion, speedL the SpaceMouse until idle."""
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:2176-2290
        with self._takeover_mutex:
            self._takeover_active = True
            with self._state_lock:
                self._latched_until_s = 0.0

            started_at = time.monotonic()
            last_active_at = started_at
            trace_sample_interval_s = max(DEFAULT_TRACE_SAMPLE_INTERVAL_S, self._command_period_s)
            teleop_trace: list[dict[str, Any]] = []
            print(f"[SpaceMouse] Taking over robot control ({reason}).")

            # Halt whatever the policy was doing (servoL or speedL) before teleop.
            self._halt_robot_motion(force_servo=True, force_speed=True)
            self._append_trace_sample(teleop_trace, started_at=started_at)
            next_trace_sample_at = time.monotonic() + trace_sample_interval_s

            sent_speed_command = False
            try:
                while not self._background_stop_event.is_set():
                    loop_started = time.monotonic()
                    motion = self._reader.motion().astype(np.float64, copy=False)
                    buttons = self._reader.buttons()
                    motion_active = bool(np.any(np.abs(motion) > 0.0))
                    button_active = bool(
                        self._cfg.gripper_buttons
                        and (buttons.get(0, False) or buttons.get(1, False))
                    )
                    if motion_active or button_active:
                        last_active_at = loop_started

                    if self._cfg.gripper_buttons:
                        self._drive_gripper(buttons)

                    self._arm._control.speedL(
                        motion.tolist(),
                        self._cfg.acceleration,
                        self._cfg.command_time_s,
                    )
                    sent_speed_command = True

                    if loop_started >= next_trace_sample_at:
                        self._append_trace_sample(
                            teleop_trace, started_at=started_at, sample_monotonic_s=loop_started
                        )
                        next_trace_sample_at = loop_started + trace_sample_interval_s

                    idle_s = loop_started - last_active_at
                    if idle_s >= self._cfg.release_grace_s:
                        break

                    elapsed_s = time.monotonic() - loop_started
                    sleep_s = max(0.0, self._command_period_s - elapsed_s)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
            finally:
                # Hard-stop: kill the speed command and clear takeover state.
                self._halt_robot_motion(force_speed=sent_speed_command)
                self._takeover_active = False

            finished_at = time.monotonic()
            actual_pose = self._arm.get_actual_tcp_pose()
            actual_gripper = float(self._arm.get_gripper_position_raw())

            # Ensure the trace ends at the true final pose/gripper.
            if teleop_trace:
                last_sample = teleop_trace[-1]
                last_pose = np.asarray(last_sample.get("tcp_pose", np.full((6,), np.nan)), dtype=np.float64)
                last_rel_s = float(last_sample.get("relative_time_s", 0.0))
                append_final = (
                    not np.all(np.isfinite(last_pose))
                    or np.linalg.norm(last_pose[:3] - actual_pose[:3]) > 1e-4
                    or abs(float(last_sample.get("gripper_raw", actual_gripper)) - actual_gripper) > 0.5
                    or (finished_at - started_at - last_rel_s) >= 0.5 * trace_sample_interval_s
                )
            else:
                append_final = True
            if append_final:
                self._append_trace_sample(
                    teleop_trace,
                    started_at=started_at,
                    sample_monotonic_s=finished_at,
                    tcp_pose=actual_pose,
                    gripper_raw=actual_gripper,
                )

            print(
                "[SpaceMouse] Released control after "
                f"{finished_at - started_at:.3f}s; current TCP: "
                f"{np.array2string(np.asarray(actual_pose), precision=4, suppress_small=True)}"
            )
            return InterventionResult(
                interrupted=True,
                actual_tcp_pose=actual_pose,
                actual_gripper_raw=actual_gripper,
                teleop_trace=teleop_trace,
                reason=reason,
            )

    # -- background monitor ---------------------------------------------- #
    def _background_monitor(self) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1688-1722
        poll_s = 1.0 / max(20.0, float(self._cfg.poll_hz))
        while not self._background_stop_event.is_set():
            try:
                if not self._reader.has_output():
                    time.sleep(poll_s)
                    continue

                with self._state_lock:
                    model_command_active = self._model_command_active
                    if not model_command_active:
                        self._background_takeover_active = True
                    else:
                        # Policy is servoing: latch so the servo loop's
                        # wants_control() catches it; do NOT drive speedL here.
                        self._latched_until_s = time.monotonic() + TAKEOVER_LATCH_S

                if model_command_active:
                    time.sleep(poll_s)
                    continue

                result: InterventionResult | None = None
                try:
                    result = self.run_takeover("during_inference_or_idle")
                finally:
                    with self._state_lock:
                        self._background_takeover_active = False
                        self._bg_interrupted = True
                        if result is not None:
                            self._bg_trace.extend(result.teleop_trace)
                            self._bg_pose = result.actual_tcp_pose
                            self._bg_gripper_raw = result.actual_gripper_raw
                            self._bg_reason = result.reason
            except Exception as exc:  # keep the monitor alive
                print(f"[SpaceMouse] Background monitor error: {exc}")
                time.sleep(0.2)

    def consume_background_intervention(self) -> InterventionResult | None:
        """Drain any background takeover since the last call (blocks if one is live).

        Called by the rollout at the top of a policy-execution step (mirrors
        ``_consume_background_intervention`` / ``consume_intervention_since_last_action``).
        Returns ``None`` when no background takeover happened.
        """
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1822-1843
        while True:
            with self._state_lock:
                if not self._background_takeover_active:
                    interrupted = self._bg_interrupted
                    trace = list(self._bg_trace)
                    pose = self._bg_pose
                    gripper = self._bg_gripper_raw
                    reason = self._bg_reason
                    self._bg_interrupted = False
                    self._bg_trace = []
                    self._bg_pose = None
                    break
            time.sleep(0.005)

        if not interrupted:
            return None
        if pose is None:
            pose = self._arm.get_actual_tcp_pose()
            gripper = float(self._arm.get_gripper_position_raw())
        return InterventionResult(
            interrupted=True,
            actual_tcp_pose=pose,
            actual_gripper_raw=float(gripper),
            teleop_trace=trace,
            reason=reason or "during_inference_or_idle",
        )

    # -- helpers ---------------------------------------------------------- #
    def _drive_gripper(self, buttons: dict[int, bool]) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:2213-2219
        if self._gripper is None:
            return
        max_position = int(self._gripper.max_position)
        if buttons.get(0, False) and not buttons.get(1, False):
            self._gripper.command_position(int(round(self._gripper_open_norm * max_position)))
        elif buttons.get(1, False) and not buttons.get(0, False):
            self._gripper.command_position(max_position)

    def _halt_robot_motion(self, *, force_servo: bool = False, force_speed: bool = False) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1780-1789
        if force_servo:
            self._call_control_stop("servoStop", DEFAULT_SERVO_STOP_ACCEL)
        if force_speed:
            self._call_control_stop("speedStop", DEFAULT_STOP_DECELERATION)

    def _call_control_stop(self, method_name: str, *args: float) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1728-1740
        method = getattr(self._arm._control, method_name, None)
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

    def _append_trace_sample(
        self,
        teleop_trace: list[dict[str, Any]],
        *,
        started_at: float,
        sample_monotonic_s: float | None = None,
        tcp_pose: np.ndarray | None = None,
        gripper_raw: float | None = None,
    ) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:2149-2174
        now = time.monotonic() if sample_monotonic_s is None else float(sample_monotonic_s)
        pose = (
            self._arm.get_actual_tcp_pose()
            if tcp_pose is None
            else np.asarray(tcp_pose, dtype=np.float64).reshape(6)
        )
        gripper = (
            float(self._arm.get_gripper_position_raw()) if gripper_raw is None else float(gripper_raw)
        )
        sample: dict[str, Any] = {
            "relative_time_s": float(max(0.0, now - started_at)),
            "monotonic_s": float(now),
            "wall_timestamp_unix_s": float(time.time()),
            "tcp_pose": np.asarray(pose, dtype=np.float64).copy(),
            "gripper_raw": float(gripper),
        }
        if self._cfg.record_wrench_in_trace:
            try:
                tcp_wrench = self._arm.get_tcp_wrench()
            except Exception:
                tcp_wrench = np.full((6,), np.nan, dtype=np.float64)
            sample["tcp_wrench"] = np.asarray(tcp_wrench, dtype=np.float64).reshape(6).copy()
        teleop_trace.append(sample)
