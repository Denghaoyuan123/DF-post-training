"""Single configuration surface for the clean pi0.5 rollout stack.

Everything host-specific lives here so that migrating to a new robot host is
"edit one YAML + sync the checkpoint". Load with :func:`load_config`.

The dataclasses below are the contract every other module is built against;
do not scatter host constants back into the code.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
from typing import Any

# --------------------------------------------------------------------------- #
# Defaults (faithfully lifted from deploy_pi05_haoyuan*.py so behaviour matches
# the current framework out of the box).                                       #
# --------------------------------------------------------------------------- #

DEFAULT_HOME_TCP_POSE = (0.2506, -0.2463, 0.3242, 1.1388, -2.9149, -0.0240)
DEFAULT_HOME_JOINT_POSE = (0.9519, -1.7670, 1.9762, -1.7274, -1.5715, -0.5454)

# SpaceMouse -> robot base-frame axis remap (out = [-z, x, y]); see teleop.spacemouse.
DEFAULT_SPACEMOUSE_AXIS_TRANSFORM = ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


@dataclasses.dataclass(frozen=True)
class ServerConfig:
    """Websocket policy server (GPU box). The client only needs ``client_host``/``port``."""

    checkpoint_dir: str = "/home/pine/post_training/force_all_45000on199999"
    policy_config: str = "pine_foundry_rl_a1_0708"
    host: str = "0.0.0.0"  # server bind address
    client_host: str = "127.0.0.1"  # <-- set to the remote GPU box IP for off-host inference
    port: int = 8001
    guidance_scale: float = 1.0  # keep 1.0 == positive_conditional CFG sampling
    default_prompt: str | None = None
    xla_mem_fraction: float = 0.9  # raised from 0.7 now that RL torch trainer is gone


@dataclasses.dataclass(frozen=True)
class RobotConfig:
    """UR arm (RTDE) + Robotiq socket gripper. IP is shared by arm and gripper."""

    ip: str = "192.168.1.10"
    gripper_port: int = 63352
    rtde_control_frequency_hz: float = 100.0
    servo_lookahead_time_s: float = 0.06
    servo_gain: int = 400
    linear_speed: float = 0.15
    linear_acceleration: float = 0.04
    angular_speed: float = 0.35
    home_tcp_pose: tuple[float, ...] = DEFAULT_HOME_TCP_POSE
    home_joint_pose: tuple[float, ...] = DEFAULT_HOME_JOINT_POSE
    # Gripper convention: a1_0708 checkpoint uses HIGH == closed.
    gripper_open_is_one: bool = False
    # OPEN *position* norm (Robotiq 0=open,1=closed), NOT the physical aperture:
    #   open_position_norm = 1.0 - desired_open_aperture
    #   ram/non-cpu: aperture 0.40 -> 0.60 ; cpu: aperture 0.60 -> 0.40
    # The policy-input binary threshold is derived as 0.5*(open_norm+1.0) (0.80 for ram),
    # and executed gripper is clamped >= this value. (base0608._task_gripper_policy)
    gripper_open_norm: float = 0.60
    # Robotiq raw command caps (near-zero force is tuned for delicate PC parts).
    gripper_speed_percent: int = 35
    gripper_force_percent: float = 0.1
    # Reset motion (move_home): speedStop -> blind lift -> moveJ home.
    reset_lift_delta_z: float = 0.17
    reset_lift_speed: float = 0.25
    reset_lift_accel: float = 0.50
    reset_movej_speed: float = 1.05
    reset_movej_accel: float = 0.50
    reset_before_first_inference_wait_s: float = 2.0
    # F/T sensor: zero the bias at startup (keeps wrench-in-state healthy; NOT force control).
    zero_ft_sensor: bool = True


@dataclasses.dataclass(frozen=True)
class CameraSpec:
    """One RealSense stream. ``serial=None`` auto-enumerates (fragile with >1 unit)."""

    role: str  # hand | external | right_wrist
    policy_key: str  # observation/image | observation/wrist_image | observation/right_wrist_image
    serial: str | None = None
    width: int = 640
    height: int = 480
    allow_missing: bool = False
    static_image_path: str | None = None  # feed a fixed image instead of a live camera
    record_depth: bool = False


@dataclasses.dataclass(frozen=True)
class CamerasConfig:
    capture_fps: int = 15
    policy_image_hw: tuple[int, int] = (480, 640)  # trained-model contract; keep fixed
    ring_size: int = 16
    start_retries: int = 20
    start_retry_delay_s: float = 0.5
    busy_hardware_reset: bool = True
    # Freshness guard: reject frames that don't advance / are older than max_age_s.
    max_frame_age_s: float | None = 0.5
    specs: tuple[CameraSpec, ...] = (
        CameraSpec("external", "observation/image", serial=None, width=1280, height=720),
        CameraSpec("hand", "observation/wrist_image", serial=None, width=640, height=480),
        CameraSpec("right_wrist", "observation/right_wrist_image", serial="409122273232", width=640, height=480),
    )


@dataclasses.dataclass(frozen=True)
class TeleopConfig:
    """3Dconnexion SpaceMouse full-takeover intervention."""

    enabled: bool = True
    backend: str = "spnav"  # spnav | pyspacemouse
    translation_scale: float = 0.08
    rotation_scale: float = 0.30
    deadzone: float = 0.30  # output_threshold
    max_value: float = 500.0  # device full-scale for spnav
    poll_hz: int = 200
    acceleration: float = 0.5
    command_time_s: float = 0.01
    stale_timeout_s: float = 0.12
    release_grace_s: float = 0.05  # idle time before control returns to the policy
    post_release_observation_delay_s: float = 0.10
    gripper_buttons: bool = True  # button0=open, button1=close during takeover
    axis_transform: tuple[tuple[float, ...], ...] = DEFAULT_SPACEMOUSE_AXIS_TRANSFORM
    record_wrench_in_trace: bool = False


@dataclasses.dataclass(frozen=True)
class ControlConfig:
    """Keyboard-driven episode lifecycle keys."""

    success_key: str = "r"
    failure_key: str = "f"
    teleop_key: str = "a"
    policy_key: str = "s"
    pause_key: str | None = None  # optional freeze/resume (default off)
    reset_on_success: bool = True
    reset_on_failure: bool = True
    enable_pynput: bool = False  # optional global-hotkey backend
    control_file: str | None = None  # optional /tmp file remote trigger (s/f/a/p)


@dataclasses.dataclass(frozen=True)
class AsyncConfig:
    """Async chunked inference + velocity-continuous execution timing."""

    chunk_size: int = 50  # a1_0708 is h50; must be >= 50
    merge_step: int = 1
    max_action_execute_horizon: int = 10
    inference_trigger_remaining: int = 2
    chunk_exec_start_step_1based: int = 3
    async_prefetch_safety_steps: int = 2
    control_batch_size: int = 4
    trajectory_preview_actions: int = 4
    adaptive_inference_trigger: bool = True
    inference_duration_estimate_s: float = 0.30
    action_interval_s: float = 0.15  # loop interval (~6.67 Hz policy)
    startup_fast_forward: bool = True  # skip stationary near-reset chunks
    lock_yaw_pitch_to_initial: bool = False


@dataclasses.dataclass(frozen=True)
class SafetyFilterConfig:
    """Optional pure-position motion clamp (default OFF)."""

    enabled: bool = False
    max_xyz_step_m: float = 0.03
    max_first_xyz_step_m: float = 0.02
    max_xyz_accel_m: float = 0.02
    max_rot_step_rad: float = 0.15
    max_first_rot_step_rad: float = 0.10
    max_rot_accel_rad: float = 0.10


@dataclasses.dataclass(frozen=True)
class GripperGuardConfig:
    """Optional workspace-geometry grasp-hold heuristics (default OFF; task/table specific)."""

    enabled: bool = False
    guard_x_min: float = -0.38
    guard_z_min: float = 0.25
    grasp_hold_release_x: float = -0.10


@dataclasses.dataclass(frozen=True)
class RecordingConfig:
    formats: tuple[str, ...] = ("lerobot", "raw")  # both by default
    output_dir: str = "./rollouts"
    lerobot_output_dir: str = "./rollouts/lerobot"
    raw_output_dir: str = "./rollouts/raw"
    session_video_dir: str | None = None  # always-on whole-session mp4 (default off = None)
    fps: int = 10
    video_fps: int = 15
    ffmpeg_bin: str = "ffmpeg"
    include_force_in_state: bool = True  # keep 13-D state (matches checkpoint)


@dataclasses.dataclass(frozen=True)
class TaskConfig:
    preset: str = "ram"
    prompt: str = "RAM"
    # reset_pose_source: "config" uses home_tcp_pose; "file" overrides from reset_pose_file.
    reset_pose_source: str = "config"
    reset_pose_file: str | None = None
    n_iterations: int = 200000


@dataclasses.dataclass(frozen=True)
class HostConfig:
    server: ServerConfig = dataclasses.field(default_factory=ServerConfig)
    robot: RobotConfig = dataclasses.field(default_factory=RobotConfig)
    cameras: CamerasConfig = dataclasses.field(default_factory=CamerasConfig)
    teleop: TeleopConfig = dataclasses.field(default_factory=TeleopConfig)
    control: ControlConfig = dataclasses.field(default_factory=ControlConfig)
    async_: AsyncConfig = dataclasses.field(default_factory=AsyncConfig)
    safety_filter: SafetyFilterConfig = dataclasses.field(default_factory=SafetyFilterConfig)
    gripper_guard: GripperGuardConfig = dataclasses.field(default_factory=GripperGuardConfig)
    recording: RecordingConfig = dataclasses.field(default_factory=RecordingConfig)
    task: TaskConfig = dataclasses.field(default_factory=TaskConfig)


# --------------------------------------------------------------------------- #
# YAML loading                                                                 #
# --------------------------------------------------------------------------- #

_SECTION_TYPES = {
    "server": ServerConfig,
    "robot": RobotConfig,
    "cameras": CamerasConfig,
    "teleop": TeleopConfig,
    "control": ControlConfig,
    "async": AsyncConfig,
    "safety_filter": SafetyFilterConfig,
    "gripper_guard": GripperGuardConfig,
    "recording": RecordingConfig,
    "task": TaskConfig,
}


def _coerce_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_coerce_tuple(v) for v in value)
    return value


def _build_section(section_type: type, raw: dict[str, Any]) -> Any:
    """Instantiate a section dataclass from a plain dict, tolerating list<->tuple."""
    if raw is None:
        return section_type()
    field_names = {f.name for f in dataclasses.fields(section_type)}
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in field_names:
            raise ValueError(f"Unknown key {key!r} in [{section_type.__name__}]")
        kwargs[key] = _coerce_tuple(value)
    # Cameras: build CameraSpec list from the `specs` mapping/list if provided.
    if section_type is CamerasConfig and "specs" in kwargs and kwargs["specs"] is not None:
        specs = tuple(
            spec if isinstance(spec, CameraSpec) else CameraSpec(**spec)
            for spec in kwargs["specs"]
        )
        kwargs["specs"] = specs
    return section_type(**kwargs)


def load_config(path: str | pathlib.Path | None = None) -> HostConfig:
    """Load a :class:`HostConfig` from YAML (or all-defaults if ``path`` is None).

    The ``async`` YAML section maps to the ``async_`` field (``async`` is a keyword).
    """
    if path is None:
        return HostConfig()

    import yaml  # lazy import so importing config.py never requires PyYAML

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    unknown = set(raw) - set(_SECTION_TYPES)
    if unknown:
        raise ValueError(f"Unknown config section(s): {sorted(unknown)}")

    sections: dict[str, Any] = {}
    for name, section_type in _SECTION_TYPES.items():
        field_name = "async_" if name == "async" else name
        sections[field_name] = _build_section(section_type, raw.get(name))

    return HostConfig(**sections)


def apply_env_overrides(config: HostConfig) -> HostConfig:
    """Apply a small set of env-var overrides (handy for quick migration / CI)."""
    server = config.server
    robot = config.robot
    overrides_server: dict[str, Any] = {}
    overrides_robot: dict[str, Any] = {}
    if os.getenv("OPENPI_POLICY_HOST"):
        overrides_server["client_host"] = os.environ["OPENPI_POLICY_HOST"]
    if os.getenv("OPENPI_POLICY_PORT"):
        overrides_server["port"] = int(os.environ["OPENPI_POLICY_PORT"])
    if os.getenv("PT_CHECKPOINT_DIR"):
        overrides_server["checkpoint_dir"] = os.environ["PT_CHECKPOINT_DIR"]
    if os.getenv("UR_ROBOT_IP") or os.getenv("ROBOT_IP"):
        overrides_robot["ip"] = os.getenv("UR_ROBOT_IP") or os.environ["ROBOT_IP"]
    new_server = dataclasses.replace(server, **overrides_server) if overrides_server else server
    new_robot = dataclasses.replace(robot, **overrides_robot) if overrides_robot else robot
    return dataclasses.replace(config, server=new_server, robot=new_robot)


def validate(config: HostConfig) -> list[str]:
    """Return a list of human-readable warnings/errors (empty == looks OK)."""
    problems: list[str] = []
    if config.async_.chunk_size < 50:
        problems.append("async.chunk_size < 50: a1_0708 is an h50 checkpoint; chunk_size must be >= 50.")
    if len(config.cameras.specs) != 3:
        problems.append("cameras.specs != 3: the a1_0708 policy expects exactly 3 image keys.")
    keys = {s.policy_key for s in config.cameras.specs}
    expected = {"observation/image", "observation/wrist_image", "observation/right_wrist_image"}
    if keys != expected:
        problems.append(f"camera policy_keys {sorted(keys)} != required {sorted(expected)}.")
    if config.task.reset_pose_source == "file" and not config.task.reset_pose_file:
        problems.append("task.reset_pose_source == 'file' but task.reset_pose_file is unset.")
    if not (0.0 < config.server.xla_mem_fraction <= 1.0):
        problems.append("server.xla_mem_fraction must be in (0, 1].")
    return problems
