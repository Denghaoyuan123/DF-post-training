"""Async chunked-inference action buffer + executable-window installer.

Faithfully extracted from the 0619 sliding-window async client and the 0708
velocity-continuous startup fast-forward:

  * dataclasses ``_SubmittedInference`` / ``_ReadyInference`` / ``_BufferedAction`` /
    ``_AsyncActionBuffer`` — from
    ``deploy_pi05_haoyuan_spacemouse_record_mp4_0619_async.py:759-828``
  * ``install_ready_inference`` (executable-window selection + rotvec continuization +
    smoothing + latency pose-rebase + per-step entries) — from the same file's
    ``_install_ready_inference`` / ``_plan_action_chunk`` / ``_apply_async_latency_pose_rebase``
    / ``_interpolated_buffer_entries`` (1782-2033, 1640-1739, 1267-1301) and
    ``deploy_pi05_haoyuan.py:876-941``
  * ``StartupFastForward`` (skip stationary near-reset chunks) — from
    ``deploy_pi05_haoyuan_spacemouse_record_mp4_0708_velocity_continuous.py:1348-1533``

Changes vs. source (per CONTRACTS §2/§5/§11):
  * config comes from :class:`openpi_rollout.config.AsyncConfig` instead of ``_Runtime.args``
    / the client's ``self._config`` / ``self._async_*`` instance state;
  * ``_install_ready_inference`` becomes the free function ``install_ready_inference``;
  * DROPPED the chunk-handoff blend / direction-guard / rotation-guard branch, the
    ``_apply_policy_orientation_lock`` / ``_apply_far_x_rotation_guard`` no-ops, the
    ``lock_yaw_pitch_to_initial`` planner branch, all metric/print side-effects, and every
    RL / forceMode branch;
  * ``merge_step`` per CONTRACTS §5 emits one ``_BufferedAction`` per policy step
    (substep interpolation factor fixed to 1 — the substep field has no AsyncConfig knob).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
from typing import Any, Sequence

import numpy as np

from ..config import AsyncConfig

# from deploy_pi05_haoyuan_spacemouse_record_mp4_0619_async.py:63
LATENCY_SKIP_SAFETY_STEPS = 1

# from deploy_pi05_haoyuan.py:56-57 (0-based exec window minimum length)
CHUNK_EXEC_END_INDEX = 9  # step 10 -> a chunk must plan at least 10 actions

# from deploy_pi05_haoyuan_spacemouse_record_mp4_0708_velocity_continuous.py:65-70
DEFAULT_STARTUP_STATIONARY_THRESHOLD_M = 0.002
DEFAULT_STARTUP_FAST_FORWARD_RESET_RADIUS_M = 0.020
DEFAULT_STARTUP_FAST_FORWARD_MAX_SKIP_STEPS = 16
DEFAULT_STARTUP_FAST_FORWARD_MAX_DISCARD_CHUNKS = 1
DEFAULT_STARTUP_MIN_EXECUTABLE_PATH_M = 0.006
DEFAULT_STARTUP_LOW_MOTION_MAX_DISCARD_CHUNKS = 2


# --------------------------------------------------------------------------- #
# Rotvec math (inlined pure-numpy; from deploy_pi05_haoyuan.py:144-189, 858-874) #
# --------------------------------------------------------------------------- #
def _rotvec_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
    # from deploy_pi05_haoyuan.py:144-161
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta <= 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = rv / theta
    kx, ky, kz = axis.tolist()
    k = np.asarray(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)
    return eye + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def _rotmat_to_rotvec(rotmat: np.ndarray) -> np.ndarray:
    # from deploy_pi05_haoyuan.py:164-189
    r = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(r))
    cos_theta = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    if np.pi - theta <= 1e-6:
        diag = np.diag(r)
        axis = np.sqrt(np.maximum((diag + 1.0) * 0.5, 0.0))
        if axis[0] >= axis[1] and axis[0] >= axis[2]:
            axis[1] = np.copysign(axis[1], r[0, 1] + r[1, 0])
            axis[2] = np.copysign(axis[2], r[0, 2] + r[2, 0])
        elif axis[1] >= axis[0] and axis[1] >= axis[2]:
            axis[0] = np.copysign(axis[0], r[0, 1] + r[1, 0])
            axis[2] = np.copysign(axis[2], r[1, 2] + r[2, 1])
        else:
            axis[0] = np.copysign(axis[0], r[0, 2] + r[2, 0])
            axis[1] = np.copysign(axis[1], r[1, 2] + r[2, 1])
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm <= 1e-12:
            return np.zeros(3, dtype=np.float64)
        axis = axis / axis_norm
        return (axis * theta).astype(np.float64)
    sin_theta = float(np.sin(theta))
    axis = np.asarray(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
        dtype=np.float64,
    ) / (2.0 * sin_theta)
    return (axis * theta).astype(np.float64)


def _equivalent_rotvec_candidates(rotvec: np.ndarray, max_wraps: int = 2) -> list[np.ndarray]:
    # from deploy_pi05_haoyuan.py:858-869
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta <= 1e-12:
        return [rv.copy()]
    axis = rv / theta
    return [
        (axis * (theta + 2.0 * np.pi * float(wrap_idx))).astype(np.float64, copy=False)
        for wrap_idx in range(-max_wraps, max_wraps + 1)
    ]


def _continuousize_rotvec(rotvec: np.ndarray, reference_rotvec: np.ndarray) -> np.ndarray:
    # from deploy_pi05_haoyuan.py:871-874
    candidates = _equivalent_rotvec_candidates(rotvec)
    reference = np.asarray(reference_rotvec, dtype=np.float64).reshape(3)
    return min(candidates, key=lambda candidate: float(np.linalg.norm(candidate - reference)))


def continuousize_action_chunk(
    action_chunk: np.ndarray,
    reference_rotvec: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Branch-cut-continuous rotvec sequence starting from ``reference_rotvec``.

    Keeps each step's rotvec on the same 2*pi branch as the previous corrected step
    so ``servoL`` never spins through an equivalent-but-far representation.
    """
    # from deploy_pi05_haoyuan.py:876-893
    corrected_chunk = np.asarray(action_chunk, dtype=np.float32).copy()
    reference = np.asarray(reference_rotvec, dtype=np.float64).reshape(3)
    correction_count = 0
    for action_idx in range(len(corrected_chunk)):
        raw_rotvec = np.asarray(corrected_chunk[action_idx, 3:6], dtype=np.float64)
        corrected_rotvec = _continuousize_rotvec(raw_rotvec, reference)
        corrected_chunk[action_idx, 3:6] = corrected_rotvec.astype(np.float32)
        if float(np.linalg.norm(corrected_rotvec - raw_rotvec)) > 1e-6:
            correction_count += 1
        reference = corrected_rotvec
    return corrected_chunk, correction_count


# --------------------------------------------------------------------------- #
# Async dataclasses (from ..._0619_async.py:759-828)                            #
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class _SubmittedInference:
    future: "concurrent.futures.Future[dict[str, Any]]"
    inference_step: int
    infer_mode: str
    use_latency_skip: bool
    trigger_remaining: int
    started_at_monotonic: float
    input_state: np.ndarray
    action_counter_at_submit: int
    observation_wall_timestamp_unix_s: float = float("nan")
    observation_camera_age_s: dict[str, float] | None = None


@dataclasses.dataclass
class _ReadyInference:
    actions: np.ndarray
    inference_step: int
    infer_mode: str
    inference_duration_s: float
    total_latency_s: float
    latency_skip_steps: int
    trigger_remaining: int
    input_state: np.ndarray
    action_counter_at_submit: int
    observation_wall_timestamp_unix_s: float = float("nan")
    observation_camera_age_s: dict[str, float] | None = None
    latency_estimate_steps: int = 0
    aligned_executed_steps: int | None = None
    action_counter_at_install: int | None = None


@dataclasses.dataclass
class _BufferedAction:
    action: np.ndarray
    policy_action: np.ndarray
    step_idx: int
    used_action_idx: int
    step_order: int
    policy_step_order: int
    substep_index: int
    substep_count: int


@dataclasses.dataclass
class _AsyncActionBuffer:
    entries: list[_BufferedAction]
    action_chunk: np.ndarray
    step_indices: list[int]
    used_action_indices: list[int]
    chunk_context: dict[str, Any]
    start_index: int
    exec_end_index: int
    index: int = 0

    @property
    def remaining(self) -> int:
        # from ..._0619_async.py:814-817
        remaining_entries = self.entries[int(self.index):]
        return len({int(entry.policy_step_order) for entry in remaining_entries})

    @property
    def remaining_substeps(self) -> int:
        # from ..._0619_async.py:819-821
        return max(0, len(self.entries) - int(self.index))

    @property
    def at_policy_step_boundary(self) -> bool:
        # from ..._0619_async.py:823-827
        if int(self.index) >= len(self.entries):
            return True
        return int(self.entries[int(self.index)].substep_index) == 0


# --------------------------------------------------------------------------- #
# Planning / window helpers                                                     #
# --------------------------------------------------------------------------- #
def plan_action_chunk(
    actions: np.ndarray,
    *,
    chunk_size: int,
    reference_rotvec: np.ndarray | None = None,
) -> np.ndarray:
    """Truncate to the planned length and apply rotvec branch-cut continuity."""
    # from deploy_pi05_haoyuan.py:917-941 (lock_yaw_pitch branch dropped, see module docstring)
    min_required_chunk = CHUNK_EXEC_END_INDEX + 1
    planned_len = min(len(actions), max(int(chunk_size), min_required_chunk))
    planned_chunk = np.asarray(actions[:planned_len], dtype=np.float32).copy()
    if reference_rotvec is not None:
        planned_chunk, _ = continuousize_action_chunk(planned_chunk, reference_rotvec)
    return planned_chunk


def _apply_latency_pose_rebase(
    action_chunk: np.ndarray,
    *,
    infer_mode: str,
    last_executed_policy_action: np.ndarray | None,
    start_index: int,
    exec_end_index: int,
    enabled: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Anchor a delayed absolute-action chunk at the pose actually reached during inference.

    Replaces action[start-1]'s expected pose with the real install pose and carries the
    SE(3) offset through the executable window, preserving the policy's local deltas
    (including intentional reversals).
    """
    # from ..._0619_async.py:1640-1692
    corrected = np.asarray(action_chunk, dtype=np.float32).copy()
    stats: dict[str, Any] = {"enabled": bool(enabled), "applied": False, "reason": "disabled"}
    if not enabled:
        return corrected, stats
    if infer_mode == "sync":
        stats["reason"] = "sync_chunk"
        return corrected, stats
    if last_executed_policy_action is None:
        stats["reason"] = "no_install_pose"
        return corrected, stats
    start = max(0, int(start_index))
    end = min(int(exec_end_index), len(corrected) - 1)
    if start <= 0 or end < start:
        stats["reason"] = "no_previous_policy_target"
        return corrected, stats

    reference_index = start - 1
    install_pose = np.asarray(last_executed_policy_action[:6], dtype=np.float64).copy()
    expected_install_pose = np.asarray(corrected[reference_index, :6], dtype=np.float64).copy()
    translation_offset = install_pose[:3] - expected_install_pose[:3]
    install_rotation = _rotvec_to_rotmat(install_pose[3:6])
    expected_rotation = _rotvec_to_rotmat(expected_install_pose[3:6])
    rotation_offset = install_rotation @ expected_rotation.T

    for action_index in range(start, end + 1):
        pose = np.asarray(corrected[action_index, :6], dtype=np.float64).copy()
        corrected[action_index, :3] = (pose[:3] + translation_offset).astype(np.float32)
        corrected_rotation = rotation_offset @ _rotvec_to_rotmat(pose[3:6])
        corrected[action_index, 3:6] = _rotmat_to_rotvec(corrected_rotation).astype(np.float32)

    rebased_first_pose = np.asarray(corrected[start, :6], dtype=np.float64)
    stats = {
        "enabled": True,
        "applied": True,
        "reason": "async_absolute_action_latency_compensation",
        "reference_action_index": int(reference_index),
        "first_action_index": int(start),
        "translation_offset_norm_m": float(np.linalg.norm(translation_offset)),
        "rotation_offset_norm_rad": float(np.linalg.norm(_rotmat_to_rotvec(rotation_offset))),
        "rebased_first_step_norm_m": float(np.linalg.norm(rebased_first_pose[:3] - install_pose[:3])),
    }
    return corrected, stats


def _buffer_entries(
    adjusted_chunk: np.ndarray,
    *,
    step_indices: list[int],
    used_action_indices: list[int],
) -> list[_BufferedAction]:
    """One ``_BufferedAction`` per policy step (substep interpolation factor fixed to 1)."""
    # from ..._0619_async.py:1267-1301 (factor collapsed to 1 per CONTRACTS §5)
    entries: list[_BufferedAction] = []
    for policy_step_order, (step_idx, used_action_idx) in enumerate(
        zip(step_indices, used_action_indices, strict=True)
    ):
        base_action = np.asarray(adjusted_chunk[used_action_idx, :7], dtype=np.float64).copy()
        entries.append(
            _BufferedAction(
                action=base_action.copy(),
                policy_action=base_action.copy(),
                step_idx=int(step_idx),
                used_action_idx=int(used_action_idx),
                step_order=int(len(entries)),
                policy_step_order=int(policy_step_order),
                substep_index=0,
                substep_count=1,
            )
        )
    return entries


def install_ready_inference(
    ready: _ReadyInference,
    *,
    chunk_seq: int,
    cfg: AsyncConfig,
    last_executed_rotvec: np.ndarray | None,
    last_executed_policy_action: np.ndarray | None = None,
    latency_pose_rebase: bool = True,
) -> _AsyncActionBuffer:
    """Turn a ready inference into an executable :class:`_AsyncActionBuffer`.

    Selects the executable window ``[start_index .. exec_end_index]`` from
    ``chunk_exec_start_step`` + latency-skip + ``max_action_execute_horizon``, applies
    rotvec continuization (against ``last_executed_rotvec`` for branch-cut continuity),
    smoothing (identity), latency pose-rebase, then emits one ``_BufferedAction`` per
    policy step with ``merge_step`` stride.
    """
    # from ..._0619_async.py:1782-2033 (handoff-blend / orientation-lock / far-x branches dropped)
    reference_rotvec = (
        np.asarray(last_executed_rotvec, dtype=np.float64)
        if last_executed_rotvec is not None
        else np.asarray(ready.input_state[3:6], dtype=np.float64)
    )
    planned_chunk = plan_action_chunk(
        ready.actions, chunk_size=int(cfg.chunk_size), reference_rotvec=reference_rotvec
    )
    n_steps = len(planned_chunk)
    if n_steps <= 0:
        raise RuntimeError("Model returned an empty action chunk.")

    chunk_exec_start_index = max(0, int(cfg.chunk_exec_start_step_1based) - 1)
    max_horizon = max(1, int(cfg.max_action_execute_horizon))

    default_start = int(chunk_exec_start_index)
    latency_start = int(ready.latency_skip_steps) if ready.infer_mode != "sync" else 0
    start_index = max(default_start, latency_start)
    start_index = min(start_index, n_steps - 1)

    horizon = min(n_steps, max_horizon)
    exec_end_index = horizon - 1
    if exec_end_index < start_index:
        start_index = min(default_start, n_steps - 1)
        exec_end_index = n_steps - 1
    if exec_end_index < start_index:
        raise RuntimeError(
            f"Cannot build executable async buffer from chunk length {n_steps}, "
            f"start={start_index}, horizon={horizon}."
        )

    chunk_context: dict[str, Any] = {
        "chunk_seq": int(chunk_seq),
        "inference_step": int(ready.inference_step),
        "chunk_source": str(ready.infer_mode),
        "async_latency_skip_steps": int(ready.latency_skip_steps),
        "async_latency_estimate_steps": int(ready.latency_estimate_steps),
        "action_counter_at_submit": int(ready.action_counter_at_submit),
        "action_counter_at_install": int(
            ready.action_counter_at_install
            if ready.action_counter_at_install is not None
            else ready.action_counter_at_submit + int(ready.latency_skip_steps)
        ),
        "async_total_latency_s": round(float(ready.total_latency_s), 6),
        "async_trigger_remaining": int(ready.trigger_remaining),
        "observation_wall_timestamp_unix_s": float(ready.observation_wall_timestamp_unix_s),
        "observation_camera_age_s": dict(ready.observation_camera_age_s or {}),
    }

    # Smoothing is an identity passthrough in the 0608 base (_smooth_execution_window_pose).
    adjusted_chunk = np.asarray(planned_chunk, dtype=np.float32).copy()
    adjusted_chunk, latency_rebase_stats = _apply_latency_pose_rebase(
        adjusted_chunk,
        infer_mode=ready.infer_mode,
        last_executed_policy_action=last_executed_policy_action,
        start_index=start_index,
        exec_end_index=exec_end_index,
        enabled=bool(latency_pose_rebase),
    )
    chunk_context.update(
        {
            "async_latency_pose_rebase_applied": bool(latency_rebase_stats["applied"]),
            "async_latency_pose_rebase_offset_m": float(
                latency_rebase_stats.get("translation_offset_norm_m", 0.0)
            ),
            "async_latency_pose_rebase_first_step_m": float(
                latency_rebase_stats.get("rebased_first_step_norm_m", 0.0)
            ),
        }
    )

    merge_step = max(1, int(cfg.merge_step))
    step_indices = list(range(start_index, exec_end_index + 1, merge_step))
    used_action_indices = [min(step_idx + merge_step - 1, exec_end_index) for step_idx in step_indices]
    entries = _buffer_entries(
        adjusted_chunk,
        step_indices=step_indices,
        used_action_indices=used_action_indices,
    )
    if not entries:
        raise RuntimeError("No executable actions after async window selection.")

    return _AsyncActionBuffer(
        entries=entries,
        action_chunk=np.asarray(adjusted_chunk, dtype=np.float32).copy(),
        step_indices=step_indices,
        used_action_indices=used_action_indices,
        chunk_context=chunk_context,
        start_index=int(start_index),
        exec_end_index=int(exec_end_index),
    )


# --------------------------------------------------------------------------- #
# Startup fast-forward (skip stationary near-reset chunks)                       #
# --------------------------------------------------------------------------- #
class StartupFastForward:
    """Skip/discard stationary chunks emitted right after a reset near home.

    Holds the cross-chunk discard counters so a fresh instance is minted per episode.
    Behind ``AsyncConfig.startup_fast_forward``; ``apply`` is a no-op when disabled.
    """

    # from ..._0708_velocity_continuous.py:1225-1533
    def __init__(
        self,
        *,
        enabled: bool = True,
        stationary_threshold_m: float = DEFAULT_STARTUP_STATIONARY_THRESHOLD_M,
        reset_radius_m: float = DEFAULT_STARTUP_FAST_FORWARD_RESET_RADIUS_M,
        max_skip_steps: int = DEFAULT_STARTUP_FAST_FORWARD_MAX_SKIP_STEPS,
        max_discard_chunks: int = DEFAULT_STARTUP_FAST_FORWARD_MAX_DISCARD_CHUNKS,
        min_executable_path_m: float = DEFAULT_STARTUP_MIN_EXECUTABLE_PATH_M,
        low_motion_max_discard_chunks: int = DEFAULT_STARTUP_LOW_MOTION_MAX_DISCARD_CHUNKS,
    ) -> None:
        self.enabled = bool(enabled)
        self.stationary_threshold_m = max(0.0, float(stationary_threshold_m))
        self.reset_radius_m = max(0.0, float(reset_radius_m))
        self.max_skip_steps = max(0, int(max_skip_steps))
        self.max_discard_chunks = max(0, int(max_discard_chunks))
        self.min_executable_path_m = max(0.0, float(min_executable_path_m))
        self.low_motion_max_discard_chunks = max(0, int(low_motion_max_discard_chunks))
        self.reset()

    def reset(self) -> None:
        self._was_near_reset = False
        self._discarded_chunks = 0
        self._low_motion_discarded_chunks = 0

    @staticmethod
    def _gripper_binary_stable(entries: list[_BufferedAction]) -> bool:
        # from ..._0708_velocity_continuous.py:1358-1363
        if not entries:
            return True
        gripper_values = np.asarray([float(entry.action[6]) for entry in entries], dtype=np.float64)
        gripper_binary = gripper_values >= 0.5
        return bool(np.all(gripper_binary == gripper_binary[0]))

    @staticmethod
    def _drop_prefix(action_buffer: _AsyncActionBuffer, *, skip_entries: int) -> None:
        # from ..._0708_velocity_continuous.py:1365-1397
        skip_entries = max(0, min(int(skip_entries), len(action_buffer.entries)))
        if skip_entries <= 0:
            return
        remaining_entries = list(action_buffer.entries[skip_entries:])
        remaining_policy_orders = sorted({int(e.policy_step_order) for e in remaining_entries})
        order_map = {old: new for new, old in enumerate(remaining_policy_orders)}
        action_buffer.entries = [
            dataclasses.replace(
                entry,
                step_order=int(order_map[int(entry.policy_step_order)]),
                policy_step_order=int(order_map[int(entry.policy_step_order)]),
            )
            for entry in remaining_entries
        ]
        action_buffer.step_indices = [
            int(action_buffer.step_indices[old])
            for old in remaining_policy_orders
            if 0 <= old < len(action_buffer.step_indices)
        ]
        action_buffer.used_action_indices = [
            int(action_buffer.used_action_indices[old])
            for old in remaining_policy_orders
            if 0 <= old < len(action_buffer.used_action_indices)
        ]
        if action_buffer.step_indices:
            action_buffer.start_index = int(action_buffer.step_indices[0])
        action_buffer.index = 0

    @staticmethod
    def _drop_all(action_buffer: _AsyncActionBuffer) -> None:
        # from ..._0708_velocity_continuous.py:1399-1403
        action_buffer.entries = []
        action_buffer.step_indices = []
        action_buffer.used_action_indices = []
        action_buffer.index = 0

    def apply(
        self,
        action_buffer: _AsyncActionBuffer,
        *,
        ready: _ReadyInference,
        home_tcp_pose: Sequence[float],
    ) -> None:
        """Discard a fully-stationary chunk, or skip its stationary prefix, in place."""
        # from ..._0708_velocity_continuous.py:1405-1533
        if not self.enabled or not action_buffer.entries or int(action_buffer.index) != 0:
            return
        input_position = np.asarray(ready.input_state[:3], dtype=np.float64).reshape(3)
        home_position = np.asarray(home_tcp_pose[:3], dtype=np.float64).reshape(3)
        reset_distance_m = float(np.linalg.norm(input_position - home_position))
        if self.reset_radius_m > 0.0 and reset_distance_m > self.reset_radius_m:
            self.reset()
            return
        if not self._was_near_reset:
            self._discarded_chunks = 0
            self._low_motion_discarded_chunks = 0
            self._was_near_reset = True

        entries = list(action_buffer.entries)
        threshold_m = self.stationary_threshold_m
        if threshold_m <= 0.0:
            return
        if not self._gripper_binary_stable(entries):
            return

        positions = np.asarray([entry.action[:3] for entry in entries], dtype=np.float64).reshape(-1, 3)
        if len(positions) >= 2:
            executable_path_m = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
        else:
            executable_path_m = 0.0

        # Low total-motion chunk: discard for an immediate refresh.
        if self.min_executable_path_m > 0.0 and executable_path_m < self.min_executable_path_m:
            if self._low_motion_discarded_chunks < self.low_motion_max_discard_chunks:
                self._low_motion_discarded_chunks += 1
                self._drop_all(action_buffer)
                return

        distances_from_input = np.linalg.norm(positions - input_position.reshape(1, 3), axis=1)
        real_motion_indices = np.flatnonzero(distances_from_input >= threshold_m)
        if len(real_motion_indices) == 0:
            if self._discarded_chunks >= self.max_discard_chunks:
                return
            self._discarded_chunks += 1
            self._drop_all(action_buffer)
            return

        candidate_index = int(real_motion_indices[0])
        max_skip = min(self.max_skip_steps, max(0, len(entries) - 1))
        skip_entries = min(candidate_index, max_skip)
        if skip_entries <= 0:
            return
        prefix_entries = entries[: skip_entries + 1]
        if not self._gripper_binary_stable(prefix_entries):
            return
        self._drop_prefix(action_buffer, skip_entries=int(skip_entries))
