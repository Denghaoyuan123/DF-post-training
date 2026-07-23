"""13-D proprioceptive state + SO(3) rotvec helpers for the pi0.5 rollout stack.

Faithfully extracted (only globals -> args/params changed) from:
  * ``deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py`` — ``STATE_LABELS``,
    ``REFERENCE_POLICY_ROTVEC``, ``_equivalent_rotvec_candidates``,
    ``_canonicalize_rotvec_for_policy``, ``_state_for_policy`` (lines 63-76, 206-257).
  * ``deploy_pi05_haoyuan.py`` — ``_rotvec_to_rotmat`` / ``_rotmat_to_rotvec`` /
    ``_interpolate_rotvec_geodesic`` / ``_rotvec_geodesic_error_rad`` (lines 1525-1602).

The 13-D state is the trained-model input contract:
``[x, y, z, rx, ry, rz, gripper, fx, fy, fz, tx, ty, tz]`` — TCP pose (xyz + rotvec)
++ normalized gripper aperture ++ TCP wrench (force + torque). The wrench dims 7..12
MUST stay (dropping force *control* does not drop the wrench *read*).

Recorded state keeps the raw continuous values; only :func:`state_for_policy`
canonicalizes the rotvec branch and binarizes the gripper for the POLICY input.
"""

from __future__ import annotations

import numpy as np

# from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:67
STATE_LABELS: tuple[str, ...] = (
    "x", "y", "z", "rx", "ry", "rz", "gripper", "fx", "fy", "fz", "tx", "ty", "tz"
)

# from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:130
# The RAM training branch reference rotvec (home_tcp_pose[3:6] of the "ram" preset).
# Canonicalization pulls RTDE-equivalent rotvecs onto this branch so the policy sees
# the same orientation representation it was trained on.
REFERENCE_POLICY_ROTVEC = np.asarray((0.1166, 3.1137, 0.0688), dtype=np.float64)

# from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:57-59
# Open POSITION norm (= 1 - aperture); ram default 0.60 -> binary threshold 0.80.
# Live callers always pass RobotConfig.gripper_open_norm; this is only a safety fallback.
DEFAULT_GRIPPER_OPEN_NORM = 0.60


# --------------------------------------------------------------------------- #
# SO(3) rotvec <-> rotmat + geodesic helpers                                    #
# from deploy_pi05_haoyuan.py:1525-1602                                         #
# --------------------------------------------------------------------------- #
def rotvec_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: rotation vector -> 3x3 rotation matrix."""
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta <= 1e-12:
        return np.eye(3, dtype=np.float64)

    axis = rv / theta
    kx, ky, kz = axis.tolist()
    k = np.asarray(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)
    return eye + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def rotmat_to_rotvec(rotmat: np.ndarray) -> np.ndarray:
    """Inverse Rodrigues (branch-safe near theta == pi): rotation matrix -> rotvec."""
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
        return axis * theta

    denom = 2.0 * np.sin(theta)
    axis = np.asarray(
        [
            (r[2, 1] - r[1, 2]) / denom,
            (r[0, 2] - r[2, 0]) / denom,
            (r[1, 0] - r[0, 1]) / denom,
        ],
        dtype=np.float64,
    )
    return axis * theta


def interpolate_rotvec_geodesic(
    start_rotvec: np.ndarray, target_rotvec: np.ndarray, alpha: float
) -> np.ndarray:
    """Shortest-path SO(3) interpolation between two rotvecs at fraction ``alpha``."""
    start_rot = rotvec_to_rotmat(start_rotvec)
    target_rot = rotvec_to_rotmat(target_rotvec)
    relative_rot = start_rot.T @ target_rot
    relative_rotvec = rotmat_to_rotvec(relative_rot)
    interp_relative_rot = rotvec_to_rotmat(relative_rotvec * float(alpha))
    interp_rot = start_rot @ interp_relative_rot
    return rotmat_to_rotvec(interp_rot)


def rotvec_geodesic_error_rad(current_rotvec: np.ndarray, target_rotvec: np.ndarray) -> float:
    """Geodesic angle (rad) between two orientations expressed as rotvecs."""
    current_rot = rotvec_to_rotmat(current_rotvec)
    target_rot = rotvec_to_rotmat(target_rotvec)
    relative_rot = current_rot.T @ target_rot
    cos_angle = float((np.trace(relative_rot) - 1.0) * 0.5)
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.arccos(cos_angle))


# --------------------------------------------------------------------------- #
# rotvec branch-cut canonicalization                                            #
# from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:227-246                #
# --------------------------------------------------------------------------- #
def _equivalent_rotvec_candidates(rotvec: np.ndarray, max_wraps: int = 2) -> list[np.ndarray]:
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta <= 1e-12:
        return [rv.copy()]

    axis = rv / theta
    return [
        (axis * (theta + 2.0 * np.pi * float(wrap_idx))).astype(np.float64, copy=False)
        for wrap_idx in range(-max_wraps, max_wraps + 1)
    ]


def canonicalize_rotvec(rotvec: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Pick the RTDE-equivalent rotvec representation closest to ``reference``.

    RTDE reports orientation as an axis-angle vector that can wrap by 2*pi about the
    same axis; the policy was trained on a specific branch. Choosing the candidate
    nearest ``reference`` (default :data:`REFERENCE_POLICY_ROTVEC`) keeps the policy
    input on the training branch and avoids pi / -pi flips.
    """
    ref = REFERENCE_POLICY_ROTVEC if reference is None else np.asarray(reference, dtype=np.float64).reshape(3)
    candidates = _equivalent_rotvec_candidates(rotvec)
    return min(candidates, key=lambda candidate: float(np.linalg.norm(candidate - ref)))


# --------------------------------------------------------------------------- #
# 13-D state assembly                                                           #
# from deploy_pi05_haoyuan.py:1511-1523                                         #
# --------------------------------------------------------------------------- #
def build_state(
    tcp_pose6: np.ndarray,
    gripper_raw: float,
    max_position: float,
    wrench6: np.ndarray,
) -> np.ndarray:
    """Assemble the raw 13-D proprio state (recorded verbatim; NOT policy-massaged).

    ``[tcp_pose(6)] ++ [gripper_norm(1)] ++ [tcp_wrench(6)]`` as float32[13].
    ``gripper_norm = clip(gripper_raw / max_position, 0, 1)``.
    """
    eef_pose = np.asarray(tcp_pose6, dtype=np.float32).reshape(6)
    tcp_wrench = np.asarray(wrench6, dtype=np.float32).reshape(6)
    denom = float(max(float(max_position), 1.0))
    gripper_norm = float(np.clip(float(gripper_raw) / denom, 0.0, 1.0))
    return np.concatenate(
        [eef_pose, np.asarray([gripper_norm], dtype=np.float32), tcp_wrench]
    ).astype(np.float32, copy=False)


def state_for_policy(
    state13: np.ndarray,
    gripper_open_is_one: bool,
    gripper_open_norm: float = DEFAULT_GRIPPER_OPEN_NORM,
) -> np.ndarray:
    """Massage the raw 13-D state into the POLICY input (does not mutate the input).

    * ``state[3:6]`` (rotvec) is canonicalized onto :data:`REFERENCE_POLICY_ROTVEC`.
    * ``state[6]`` (gripper) is BINARIZED at the midpoint between the "open" aperture
      and fully-closed (``0.5 * (gripper_open_norm + 1.0)``); the binary polarity
      follows ``gripper_open_is_one`` (a1_0708 uses ``high == closed`` i.e. False).
    * Wrench dims 7..12 are passed through untouched (model input contract).

    from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:249-257
    """
    state = np.asarray(state13, dtype=np.float32).copy()
    if state.shape != (len(STATE_LABELS),):
        return state
    if np.all(np.isfinite(state[3:6])):
        state[3:6] = canonicalize_rotvec(state[3:6]).astype(np.float32, copy=False)
    if np.isfinite(state[6]):
        gripper_norm = float(np.clip(state[6], 0.0, 1.0))
        threshold = 0.5 * (float(np.clip(gripper_open_norm, 0.0, 1.0)) + 1.0)
        is_closed = gripper_norm >= threshold
        if gripper_open_is_one:
            # open == 1.0 : closed reads low.
            state[6] = 0.0 if is_closed else 1.0
        else:
            # high == closed (a1_0708 convention) : closed reads high.
            state[6] = 1.0 if is_closed else 0.0
    return state
