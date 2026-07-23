"""Pure-position motion safety clamp (velocity-continuous, force-free).

Faithfully extracted from ``deploy_pt_model_new.py:387-582`` (``_pt_filter_action_sequence``
and its helpers at 56-166), which clamps per-step / first-step / acceleration for xyz and
for the geodesic rotvec step, carrying velocity memory across execution slices.

Changes vs. source (per CONTRACTS §10/§11):
  * config comes from :class:`openpi_rollout.config.SafetyFilterConfig` instead of
    ``_Runtime.args``; default disabled (``cfg.enabled``);
  * exposed as ``MotionSafetyFilter.filter_action_sequence`` + a ``reset()`` hook
    instead of the ``_apply_pt_safety_filter_to_next_slice`` buffer-mutation wrapper
    (buffer mutation / metrics / printing belong to ``rollout.py``);
  * position-only — this is NOT force control (no ``forceMode`` code is ported).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import SafetyFilterConfig
from .action_buffer import _rotmat_to_rotvec, _rotvec_to_rotmat


# --------------------------------------------------------------------------- #
# Helpers (from deploy_pt_model_new.py:89-166)                                  #
# --------------------------------------------------------------------------- #
def _limit_vector_norm(vector: np.ndarray, max_norm: float) -> np.ndarray:
    # from deploy_pt_model_new.py:89-95
    value = np.asarray(vector, dtype=np.float64).reshape(-1).copy()
    limit = float(max_norm)
    norm = float(np.linalg.norm(value))
    if norm > limit > 0.0:
        value *= limit / norm
    return value


def _finite_pose_or_none(pose: np.ndarray | None) -> np.ndarray | None:
    # from deploy_pt_model_new.py:98-104
    if pose is None:
        return None
    value = np.asarray(pose, dtype=np.float64).reshape(-1)
    if value.size < 6 or not np.all(np.isfinite(value[:6])):
        return None
    return value[:6].copy()


def _rotvec_step_from_current_to_target(current_rotvec: np.ndarray, target_rotvec: np.ndarray) -> np.ndarray:
    # from deploy_pt_model_new.py:107-110
    current_rotation = _rotvec_to_rotmat(np.asarray(current_rotvec, dtype=np.float64).reshape(3))
    target_rotation = _rotvec_to_rotmat(np.asarray(target_rotvec, dtype=np.float64).reshape(3))
    return _rotmat_to_rotvec(target_rotation @ current_rotation.T)


def _apply_rotvec_step(current_rotvec: np.ndarray, step_rotvec: np.ndarray) -> np.ndarray:
    # from deploy_pt_model_new.py:113-116
    current_rotation = _rotvec_to_rotmat(np.asarray(current_rotvec, dtype=np.float64).reshape(3))
    next_rotation = _rotvec_to_rotmat(np.asarray(step_rotvec, dtype=np.float64).reshape(3)) @ current_rotation
    return _rotmat_to_rotvec(next_rotation).astype(np.float64)


def _rotvec_distance_rad(a: np.ndarray, b: np.ndarray) -> float:
    # from deploy_pt_model_new.py:119-120
    return float(np.linalg.norm(_rotvec_step_from_current_to_target(a, b)))


def _pose_step_stats(anchor_pose: np.ndarray | None, actions: np.ndarray) -> dict[str, float]:
    # from deploy_pt_model_new.py:133-166
    poses = np.asarray(actions, dtype=np.float64).reshape(-1, 7)
    zero = {"first_xyz_step_m": 0.0, "max_xyz_step_m": 0.0, "first_rot_step_rad": 0.0, "max_rot_step_rad": 0.0}
    if len(poses) == 0:
        return dict(zero)
    anchor = _finite_pose_or_none(anchor_pose)
    if anchor is None:
        nodes = poses[:, :6]
    else:
        nodes = np.concatenate([anchor.reshape(1, 6), poses[:, :6]], axis=0)
    if len(nodes) < 2:
        return dict(zero)
    xyz_steps = np.linalg.norm(nodes[1:, :3] - nodes[:-1, :3], axis=1)
    rot_steps = np.asarray(
        [_rotvec_distance_rad(nodes[idx, 3:6], nodes[idx + 1, 3:6]) for idx in range(len(nodes) - 1)],
        dtype=np.float64,
    )
    return {
        "first_xyz_step_m": float(xyz_steps[0]),
        "max_xyz_step_m": float(np.max(xyz_steps)),
        "first_rot_step_rad": float(rot_steps[0]),
        "max_rot_step_rad": float(np.max(rot_steps)),
    }


class MotionSafetyFilter:
    """Per-slice absolute-pose motion clamp with cross-slice velocity memory.

    ``filter_action_sequence`` clamps each step's xyz translation and geodesic rotvec
    step against per-step / first-step / acceleration limits, projecting the clamped step
    back onto the requested direction (never overshoot, never reverse). The residual
    per-axis velocity is remembered so limits stay continuous across execution slices;
    :meth:`reset` clears it at episode boundaries.
    """

    # from deploy_pt_model_new.py:447-582
    def __init__(self, cfg: SafetyFilterConfig):
        self._cfg = cfg
        self.enabled = bool(cfg.enabled)
        self._prev_xyz_step = np.zeros((3,), dtype=np.float64)
        self._prev_rot_step = np.zeros((3,), dtype=np.float64)

    def reset(self) -> None:
        """Clear the carried velocity memory (call at episode / trajectory boundaries)."""
        # from deploy_pt_model_new.py:296-298
        self._prev_xyz_step = np.zeros((3,), dtype=np.float64)
        self._prev_rot_step = np.zeros((3,), dtype=np.float64)

    def filter_action_sequence(
        self,
        raw_actions: np.ndarray,
        *,
        anchor_pose: np.ndarray | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return ``(filtered_actions[N,7], stats)``; identity copy when disabled."""
        raw = np.asarray(raw_actions, dtype=np.float64).reshape(-1, 7)
        filtered = raw.copy()
        if not self.enabled:
            return filtered.astype(np.float32), {"enabled": False, "adjusted_steps": 0}
        if len(filtered) == 0:
            return filtered.astype(np.float32), {"enabled": True, "adjusted_steps": 0}

        max_xyz_step_m = float(self._cfg.max_xyz_step_m)
        first_step_max_xyz_m = min(max_xyz_step_m, float(self._cfg.max_first_xyz_step_m))
        max_xyz_accel_step_m = float(self._cfg.max_xyz_accel_m)
        max_rot_step_rad = float(self._cfg.max_rot_step_rad)
        first_step_max_rot_rad = min(max_rot_step_rad, float(self._cfg.max_first_rot_step_rad))
        max_rot_accel_step_rad = float(self._cfg.max_rot_accel_rad)

        anchor = _finite_pose_or_none(anchor_pose)
        if anchor is None:
            current_pose = filtered[0, :6].copy()
            start_index = 1
            xyz_step = np.zeros((3,), dtype=np.float64)
            rot_step = np.zeros((3,), dtype=np.float64)
        else:
            current_pose = anchor.copy()
            start_index = 0
            xyz_step = np.asarray(self._prev_xyz_step, dtype=np.float64).reshape(3).copy()
            rot_step = np.asarray(self._prev_rot_step, dtype=np.float64).reshape(3).copy()

        adjusted_steps = 0
        max_xyz_adjustment_m = 0.0
        max_rot_adjustment_rad = 0.0
        max_applied_xyz_accel_m = 0.0
        max_applied_rot_accel_rad = 0.0
        max_requested_xyz_step_m = 0.0
        max_requested_rot_step_rad = 0.0

        for action_index in range(start_index, len(filtered)):
            target_pose = np.asarray(raw[action_index, :6], dtype=np.float64).copy()
            is_first_filtered_step = action_index == start_index
            xyz_step_limit = first_step_max_xyz_m if is_first_filtered_step and anchor is not None else max_xyz_step_m
            rot_step_limit = first_step_max_rot_rad if is_first_filtered_step and anchor is not None else max_rot_step_rad

            requested_xyz_step = target_pose[:3] - current_pose[:3]
            max_requested_xyz_step_m = max(max_requested_xyz_step_m, float(np.linalg.norm(requested_xyz_step)))
            desired_xyz_step = _limit_vector_norm(requested_xyz_step, xyz_step_limit)
            xyz_accel = _limit_vector_norm(desired_xyz_step - xyz_step, max_xyz_accel_step_m)
            next_xyz_step = _limit_vector_norm(xyz_step + xyz_accel, xyz_step_limit)

            requested_xyz_norm_sq = float(np.dot(requested_xyz_step, requested_xyz_step))
            if requested_xyz_norm_sq > 1e-12:
                projected = float(np.dot(next_xyz_step, requested_xyz_step))
                if projected > requested_xyz_norm_sq:
                    next_xyz_step = requested_xyz_step.copy()
                elif projected < 0.0:
                    next_xyz_step = np.zeros((3,), dtype=np.float64)

            requested_rot_step = _rotvec_step_from_current_to_target(current_pose[3:6], target_pose[3:6])
            max_requested_rot_step_rad = max(max_requested_rot_step_rad, float(np.linalg.norm(requested_rot_step)))
            desired_rot_step = _limit_vector_norm(requested_rot_step, rot_step_limit)
            rot_accel = _limit_vector_norm(desired_rot_step - rot_step, max_rot_accel_step_rad)
            next_rot_step = _limit_vector_norm(rot_step + rot_accel, rot_step_limit)

            requested_rot_norm_sq = float(np.dot(requested_rot_step, requested_rot_step))
            if requested_rot_norm_sq > 1e-12:
                projected_rot = float(np.dot(next_rot_step, requested_rot_step))
                if projected_rot > requested_rot_norm_sq:
                    next_rot_step = requested_rot_step.copy()
                elif projected_rot < 0.0:
                    next_rot_step = np.zeros((3,), dtype=np.float64)

            next_pose = current_pose.copy()
            next_pose[:3] = current_pose[:3] + next_xyz_step
            next_pose[3:6] = _apply_rotvec_step(current_pose[3:6], next_rot_step)
            filtered[action_index, :6] = next_pose

            xyz_adjustment_m = float(np.linalg.norm(filtered[action_index, :3] - raw[action_index, :3]))
            rot_adjustment_rad = _rotvec_distance_rad(raw[action_index, 3:6], filtered[action_index, 3:6])
            if xyz_adjustment_m > 1e-6 or rot_adjustment_rad > 1e-5:
                adjusted_steps += 1
            max_xyz_adjustment_m = max(max_xyz_adjustment_m, xyz_adjustment_m)
            max_rot_adjustment_rad = max(max_rot_adjustment_rad, rot_adjustment_rad)
            max_applied_xyz_accel_m = max(max_applied_xyz_accel_m, float(np.linalg.norm(next_xyz_step - xyz_step)))
            max_applied_rot_accel_rad = max(max_applied_rot_accel_rad, float(np.linalg.norm(next_rot_step - rot_step)))

            current_pose = next_pose
            xyz_step = next_xyz_step
            rot_step = next_rot_step

        if len(filtered) > start_index:
            self._prev_xyz_step = xyz_step.astype(np.float64)
            self._prev_rot_step = rot_step.astype(np.float64)
        elif anchor is None:
            self.reset()

        raw_stats = _pose_step_stats(anchor, raw)
        filtered_stats = _pose_step_stats(anchor, filtered)
        stats = {
            "enabled": True,
            "anchor_available": bool(anchor is not None),
            "adjusted_steps": int(adjusted_steps),
            "raw_first_xyz_step_m": float(raw_stats["first_xyz_step_m"]),
            "raw_max_xyz_step_m": float(raw_stats["max_xyz_step_m"]),
            "filtered_first_xyz_step_m": float(filtered_stats["first_xyz_step_m"]),
            "filtered_max_xyz_step_m": float(filtered_stats["max_xyz_step_m"]),
            "raw_first_rot_step_rad": float(raw_stats["first_rot_step_rad"]),
            "raw_max_rot_step_rad": float(raw_stats["max_rot_step_rad"]),
            "filtered_first_rot_step_rad": float(filtered_stats["first_rot_step_rad"]),
            "filtered_max_rot_step_rad": float(filtered_stats["max_rot_step_rad"]),
            "max_requested_xyz_step_m": float(max_requested_xyz_step_m),
            "max_requested_rot_step_rad": float(max_requested_rot_step_rad),
            "max_xyz_adjustment_m": float(max_xyz_adjustment_m),
            "max_rot_adjustment_rad": float(max_rot_adjustment_rad),
            "max_applied_xyz_accel_step_m": float(max_applied_xyz_accel_m),
            "max_applied_rot_accel_step_rad": float(max_applied_rot_accel_rad),
            "xyz_step_limit_m": float(max_xyz_step_m),
            "first_xyz_step_limit_m": float(first_step_max_xyz_m),
            "xyz_accel_limit_step_m": float(max_xyz_accel_step_m),
            "rot_step_limit_rad": float(max_rot_step_rad),
            "first_rot_step_limit_rad": float(first_step_max_rot_rad),
            "rot_accel_limit_step_rad": float(max_rot_accel_step_rad),
        }
        return filtered.astype(np.float32), stats
