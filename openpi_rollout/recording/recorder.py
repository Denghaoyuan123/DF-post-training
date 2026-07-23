"""Episode recorders for the clean pi0.5 rollout stack.

Two on-disk formats, one uniform protocol (:class:`EpisodeRecorder`):

* :class:`LeRobotEpisodeRecorder` (DEFAULT) -- LeRobot v2.1 layout
  (parquet + mp4 + ``meta/``). ``finalize(success=True)`` exports in a background
  thread; ``finalize(success!=True)`` / ``discard()`` write nothing.
  Extracted from ``deploy_pi05_haoyuan_spacemouse_record_mp4.py:1064-1438``.
* :class:`RawPolicyEpisodeRecorder` -- one directory per episode with
  ``steps.jsonl`` + ``*.npy`` + 3 mp4 + ``metadata.json``.
  Extracted from ``deploy_pi05_haoyuan_spacemouse_record_mp4_0619_async.py:321-756``.
  **discard() now truly deletes the episode directory** (``shutil.rmtree``) instead
  of the old ``finalize(success=False)`` that kept files (CONTRACTS §8, bug #1).

:func:`make_recorder_factory` returns a zero-arg callable that mints a fresh
recorder (or a :class:`_TeeEpisodeRecorder` over every ``config.recording.formats``
entry) per episode.

Changes vs. source: config comes from :class:`openpi_rollout.config.HostConfig` instead
of an argparse Namespace / ``base_deploy.RuntimeConfig``; the DataFoundry recorder,
high-rate action logging, spacemouse-trace ``context`` plumbing and the pickle-stdio
helper are dropped (CONTRACTS §11).
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import threading
import time
import traceback
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from openpi_rollout.config import HostConfig

from .ffmpeg_writer import FFmpegRawVideoWriter

# --------------------------------------------------------------------------- #
# Constants that used to live in deploy_..._0608.py. STATE_LABELS is pulled from
# the hardware.state sibling when available (single source of truth), else a
# local copy so this module always imports. POLICY_IMAGE_SHAPE is derived from
# config.cameras.policy_image_hw at runtime (no fixed dependency needed).
# from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:61-67
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - depends on sibling build order
    from openpi_rollout.hardware.state import STATE_LABELS  # type: ignore
except Exception:  # noqa: BLE001
    STATE_LABELS = ("x", "y", "z", "rx", "ry", "rz", "gripper", "fx", "fy", "fz", "tx", "ty", "tz")

ACTION_LABELS = ("x", "y", "z", "rx", "ry", "rz", "gripper")  # from ..._0619_async.py:68
REFERENCE_DATASET_PATH = "/home/pine/openpi/ram_only_sample_2real_2static"  # 0608:61
# Dataset-side gripper binarization threshold (raw dataset convention: open=1, closed=0).
POLICY_GRIPPER_BINARY_THRESHOLD = 0.50  # from deploy_..._0608.py:58/66

_LEROBOT_WRITE_LOCK = threading.Lock()  # from ..._record_mp4.py:52


# --------------------------------------------------------------------------- #
# Shared helpers (verbatim from source unless noted).                          #
# --------------------------------------------------------------------------- #
def _sanitize_instruction(raw_instruction: str) -> str:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:109-111
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw_instruction or "").strip()).strip("._-")
    return safe or "untitled"


def _jsonable(value: Any) -> Any:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:179-190
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _resize_rgb_for_policy(rgb_image: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize an RGB image to the trained-model image shape (config.cameras.policy_image_hw).

    Mirrors ``deploy_..._0608.py:206-224 _resize_rgb_for_policy`` but takes the target
    (height, width) from config instead of a module constant.
    """
    import cv2

    image = np.asarray(rgb_image, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"RGB image must have shape [H, W, 3], got {image.shape}")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if tuple(image.shape) == (target_h, target_w, 3):
        return image
    interpolation = (
        cv2.INTER_AREA
        if image.shape[0] >= target_h and image.shape[1] >= target_w
        else cv2.INTER_LINEAR
    )
    return cv2.resize(image, (target_w, target_h), interpolation=interpolation).astype(np.uint8, copy=False)


def _dataset_binary_gripper_open_value(value: Any) -> float:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4_0619_async.py:310-318
    try:
        norm = float(value)
    except (TypeError, ValueError):
        norm = 0.0
    if not np.isfinite(norm):
        norm = 0.0
    norm = float(np.clip(norm, 0.0, 1.0))
    return 0.0 if norm >= float(POLICY_GRIPPER_BINARY_THRESHOLD) else 1.0


def _camera_dims(config: HostConfig, role: str, default_wh: tuple[int, int]) -> tuple[int, int]:
    """(width, height) of the camera with ``role`` from config.cameras.specs."""
    for spec in config.cameras.specs:
        if spec.role == role:
            return int(spec.width), int(spec.height)
    return default_wh


# --------------------------------------------------------------------------- #
# LeRobot v2.1 meta helpers (verbatim from ..._record_mp4.py:952-1061).        #
# --------------------------------------------------------------------------- #
def _lerobot_video_feature(*, width: int, height: int, fps: int) -> dict[str, Any]:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:952-969
    width = int(width)
    height = int(height)
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": height,
            "video.width": width,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": int(fps),
            "video.channels": 3,
            "has_audio": False,
        },
    }


def _lerobot_info(
    total_episodes: int,
    total_frames: int,
    fps: int,
    *,
    video_fps: int,
    hand_width: int,
    hand_height: int,
    external_width: int,
    external_height: int,
    include_force: bool = True,
) -> dict[str, Any]:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:972-1029
    return {
        "codebase_version": "v2.1",
        "robot_type": "Industrial_Arm",
        "total_episodes": int(total_episodes),
        "total_frames": int(total_frames),
        "total_tasks": 1,
        "total_chunks": 1,
        "chunks_size": int(total_episodes),
        "fps": int(fps),
        "splits": {"train": f"0:{int(total_episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "include_force": bool(include_force),
        "features": {
            "action": {
                "dtype": "float32",
                "shape": [7],
                "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [13],
                "names": ["x", "y", "z", "rx", "ry", "rz", "gripper", "fx", "fy", "fz", "tx", "ty", "tz"],
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "observation.images.hand": _lerobot_video_feature(width=hand_width, height=hand_height, fps=video_fps),
            "observation.images.view1": _lerobot_video_feature(
                width=external_width, height=external_height, fps=video_fps
            ),
            "observation.images.view2": _lerobot_video_feature(
                width=external_width, height=external_height, fps=video_fps
            ),
        },
        "total_videos": int(total_episodes) * 3,
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }


def _array_stats(values: np.ndarray) -> dict[str, Any]:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1032-1040
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": np.nanmin(arr, axis=0).tolist(),
        "max": np.nanmax(arr, axis=0).tolist(),
        "mean": np.nanmean(arr, axis=0).tolist(),
        "std": np.nanstd(arr, axis=0).tolist(),
        "count": [int(len(arr))],
    }


def _scalar_stats(values: np.ndarray) -> dict[str, Any]:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1043-1051
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "min": [float(np.nanmin(arr))],
        "max": [float(np.nanmax(arr))],
        "mean": [float(np.nanmean(arr))],
        "std": [float(np.nanstd(arr))],
        "count": [int(len(arr))],
    }


def _image_stats_stub(count: int) -> dict[str, Any]:
    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1054-1061
    return {
        "min": [[[0.0]], [[0.0]], [[0.0]]],
        "max": [[[1.0]], [[1.0]], [[1.0]]],
        "mean": [[[0.4]], [[0.4]], [[0.4]]],
        "std": [[[0.3]], [[0.3]], [[0.3]]],
        "count": [int(count)],
    }


# --------------------------------------------------------------------------- #
# Recorder protocol (CONTRACTS §8).                                            #
# --------------------------------------------------------------------------- #
@runtime_checkable
class EpisodeRecorder(Protocol):
    """Uniform per-episode recorder interface (CONTRACTS §8)."""

    def append_observation(self, obs: dict[str, Any], state: np.ndarray) -> None: ...
    def append_action(self, action: np.ndarray, result: dict[str, Any]) -> None: ...
    def mark_success(self) -> None: ...
    def finalize(self, *, success: bool = True, status: str = "stopped") -> pathlib.Path: ...
    def discard(self, *, status: str = "failure") -> pathlib.Path: ...
    def save(self, success: bool) -> pathlib.Path: ...


# --------------------------------------------------------------------------- #
# LeRobot v2.1 recorder (DEFAULT).                                             #
# --------------------------------------------------------------------------- #
class LeRobotEpisodeRecorder:
    """LeRobot v2.1 parquet + mp4 + meta recorder.

    Extracted from ``deploy_pi05_haoyuan_spacemouse_record_mp4.py:1064-1438``.
    ``discard()`` / ``finalize(success!=True)`` write nothing; only
    ``finalize(success=True)`` exports (in a background thread).
    """

    def __init__(self, config: HostConfig, *, root: pathlib.Path | str | None = None):
        rec = config.recording
        self.config = config
        self.root = pathlib.Path(root or rec.lerobot_output_dir).expanduser().resolve()
        self.prompt = str(config.task.prompt)
        self.instruction = _sanitize_instruction(self.prompt)
        self.task = str(config.task.preset or "ram")
        self.fps = max(1, int(rec.fps))
        self.video_fps = max(1, int(rec.video_fps))
        self.ffmpeg_bin = str(rec.ffmpeg_bin)
        self.include_force = bool(rec.include_force_in_state)
        self.hand_width, self.hand_height = _camera_dims(config, "hand", (640, 480))
        self.external_width, self.external_height = _camera_dims(config, "external", (1280, 720))
        self.episode_time = time.strftime("%Y%m%d%H%M%S")
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._finalized = False
        self._writer_thread: threading.Thread | None = None
        self._success = False
        self._success_timestamp: float | None = None
        # from ..._record_mp4.py:1090-1108
        self._timestamps_hand: list[float] = []
        self._timestamps_external: list[float] = []
        self._timestamps_robot: list[float] = []
        self._timestamps_action: list[float] = []
        self._hand_frames: list[np.ndarray] = []
        self._external_frames: list[np.ndarray] = []
        self._joint_state: list[np.ndarray] = []
        self._eef_pose: list[np.ndarray] = []
        self._tcp_wrench: list[np.ndarray] = []
        self._joint_torque: list[np.ndarray] = []
        self._gripper_position: list[float] = []
        self._action: list[np.ndarray] = []
        self._commanded_tcp_pose: list[np.ndarray] = []
        self._commanded_gripper_raw: list[float] = []
        self._actual_tcp_pose_after_action: list[np.ndarray] = []
        self._actual_gripper_raw_after_action: list[float] = []
        self._target_reached: list[bool] = []
        self._subtask_timestamps: list[float] = []
        print(f"[Client] LeRobot dataset recording enabled: {self.root}")

    @property
    def finalized(self) -> bool:
        return self._finalized

    # from ..._record_mp4.py:1114-1126
    def append_observation(self, obs: dict[str, Any], state: np.ndarray) -> None:
        with self._lock:
            if self._finalized:
                return
            external = np.asarray(obs["external_image"], dtype=np.uint8)
            hand = np.asarray(obs["hand_image"], dtype=np.uint8)
            external_ts = float(obs.get("external_timestamp") or time.time())
            hand_ts = float(obs.get("hand_timestamp") or external_ts)
            self._external_frames.append(external.copy())
            self._hand_frames.append(hand.copy())
            self._timestamps_external.append(external_ts)
            self._timestamps_hand.append(hand_ts)
            self._append_robot_sample_locked(obs.get("robot_sample"), fallback_state=state)

    # from ..._record_mp4.py:1128-1152
    def _append_robot_sample_locked(
        self, sample: dict[str, Any] | None, *, fallback_state: np.ndarray | None = None
    ) -> None:
        timestamp = time.time()
        if sample:
            timestamp = float(sample.get("timestamp", timestamp))
            joint_state = np.asarray(sample.get("joint_state", np.full((6,), np.nan)), dtype=np.float64)
            eef_pose = np.asarray(sample.get("eef_pose", np.full((6,), np.nan)), dtype=np.float64)
            tcp_wrench = np.asarray(sample.get("tcp_wrench", np.full((6,), np.nan)), dtype=np.float64)
            joint_torque = np.asarray(sample.get("joint_torque", np.full((6,), np.nan)), dtype=np.float64)
            gripper_position = float(sample.get("gripper_position", np.nan))
        elif fallback_state is not None:
            state = np.asarray(fallback_state, dtype=np.float64)
            joint_state = np.full((6,), np.nan, dtype=np.float64)
            eef_pose = state[:6] if state.size >= 6 else np.full((6,), np.nan, dtype=np.float64)
            tcp_wrench = state[7:13] if state.size >= 13 else np.full((6,), np.nan, dtype=np.float64)
            joint_torque = np.full((6,), np.nan, dtype=np.float64)
            gripper_position = float(np.clip(state[6], 0.0, 1.0) * 255.0) if state.size >= 7 else np.nan
        else:
            return

        self._timestamps_robot.append(timestamp)
        self._joint_state.append(joint_state.reshape(-1))
        self._eef_pose.append(eef_pose.reshape(-1))
        self._tcp_wrench.append(tcp_wrench.reshape(-1))
        self._joint_torque.append(joint_torque.reshape(-1))
        self._gripper_position.append(float(gripper_position))

    # from ..._record_mp4.py:1160-1174
    def append_action(self, action: np.ndarray, result: dict[str, Any]) -> None:
        with self._lock:
            if self._finalized:
                return
            action_arr = np.asarray(action[:7], dtype=np.float64).copy()
            action_arr[6] = float(np.clip(action_arr[6], 0.0, 1.0))
            self._timestamps_action.append(time.time())
            self._action.append(action_arr)
            self._commanded_tcp_pose.append(
                np.asarray(result.get("commanded_tcp_pose", action_arr[:6]), dtype=np.float64)
            )
            self._commanded_gripper_raw.append(float(result.get("commanded_gripper_raw", np.nan)))
            self._actual_tcp_pose_after_action.append(
                np.asarray(result.get("actual_tcp_pose", np.full((6,), np.nan)), dtype=np.float64)
            )
            self._actual_gripper_raw_after_action.append(float(result.get("actual_gripper_raw", np.nan)))
            self._target_reached.append(bool(result.get("target_reached", True)))

    # from ..._record_mp4.py:1176-1180
    def mark_success(self) -> None:
        with self._lock:
            self._success = True
            self._success_timestamp = time.time()
            self._subtask_timestamps.append(float(self._success_timestamp))

    # from ..._record_mp4.py:1182-1209
    def _snapshot_locked(self, status: str, finalize_error: str = "") -> dict[str, Any]:
        return {
            "status": status,
            "finalize_error": finalize_error,
            "success": bool(self._success),
            "success_timestamp": float(self._success_timestamp or 0.0),
            "episode_time": self.episode_time,
            "started_at": float(self.started_at),
            "finished_at": float(time.time()),
            "timestamps_hand": np.asarray(self._timestamps_hand, dtype=np.float64),
            "timestamps_external": np.asarray(self._timestamps_external, dtype=np.float64),
            "timestamps_robot": np.asarray(self._timestamps_robot, dtype=np.float64),
            "timestamps_action": np.asarray(self._timestamps_action, dtype=np.float64),
            "hand_frames": [frame.copy() for frame in self._hand_frames],
            "external_frames": [frame.copy() for frame in self._external_frames],
            "joint_state": np.asarray(self._joint_state, dtype=np.float64),
            "eef_pose": np.asarray(self._eef_pose, dtype=np.float64),
            "tcp_wrench": np.asarray(self._tcp_wrench, dtype=np.float64),
            "joint_torque": np.asarray(self._joint_torque, dtype=np.float64),
            "gripper_position": np.asarray(self._gripper_position, dtype=np.float64),
            "action": np.asarray(self._action, dtype=np.float64),
            "commanded_tcp_pose": np.asarray(self._commanded_tcp_pose, dtype=np.float64),
            "commanded_gripper_raw": np.asarray(self._commanded_gripper_raw, dtype=np.float64),
            "actual_tcp_pose_after_action": np.asarray(self._actual_tcp_pose_after_action, dtype=np.float64),
            "actual_gripper_raw_after_action": np.asarray(self._actual_gripper_raw_after_action, dtype=np.float64),
            "target_reached": np.asarray(self._target_reached, dtype=np.bool_),
            "subtask_timestamps": list(self._subtask_timestamps),
        }

    # from ..._record_mp4.py:1211-1236
    def finalize(self, *, success: bool = True, status: str = "stopped") -> pathlib.Path:
        with self._lock:
            if self._finalized:
                return self.root
            if success is not True:
                self._finalized = True
                self._hand_frames.clear()
                self._external_frames.clear()
                print(f"[Client] LeRobot episode discarded (status={status}); success was not requested.")
                return self.root
            self._success = True
            if self._success_timestamp is None:
                self._success_timestamp = time.time()
            self._finalized = True
            snapshot = self._snapshot_locked(status)

        self._writer_thread = threading.Thread(
            target=self._write_lerobot_episode,
            args=(snapshot,),
            name=f"lerobot-writer-{self.episode_time}",
            daemon=False,
        )
        self._writer_thread.start()
        print(f"[Client] LeRobot episode export started in background: {self.root}")
        return self.root

    # from ..._record_mp4.py:1238-1252 (discard writes nothing for LeRobot)
    def discard(self, *, status: str = "failure") -> pathlib.Path:
        with self._lock:
            if self._finalized:
                return self.root
            self._finalized = True
            self._hand_frames.clear()
            self._external_frames.clear()
            self._joint_state.clear()
            self._eef_pose.clear()
            self._tcp_wrench.clear()
            self._joint_torque.clear()
            self._gripper_position.clear()
            self._action.clear()
        print(f"[Client] LeRobot episode discarded (status={status}); no export will be written.")
        return self.root

    def save(self, success: bool) -> pathlib.Path:
        return self.finalize(success=bool(success))

    # from ..._record_mp4.py:1254-1265
    def _resample(self, timestamps: np.ndarray, values: np.ndarray, target_t: np.ndarray) -> np.ndarray:
        if len(values) == 0:
            raise RuntimeError("Cannot export LeRobot episode without recorded values.")
        values = np.asarray(values, dtype=np.float64)
        if len(values) == 1 or len(timestamps) != len(values):
            return np.repeat(values[:1], len(target_t), axis=0)
        rel_t = np.asarray(timestamps, dtype=np.float64) - float(timestamps[0])
        rel_t = np.maximum.accumulate(rel_t)
        cols = []
        for col_idx in range(values.shape[1]):
            cols.append(np.interp(target_t, rel_t, values[:, col_idx]))
        return np.stack(cols, axis=1)

    # from ..._record_mp4.py:1267-1294
    def _write_video(self, output_path: pathlib.Path, frames: list[np.ndarray], *, width: int, height: int) -> None:
        if not frames:
            return
        import cv2

        width = int(width)
        height = int(height)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = FFmpegRawVideoWriter(
            output_path=output_path,
            width=width,
            height=height,
            fps=self.video_fps,
            input_pixel_format="rgb24",
            codec="libx264",
            output_pixel_format="yuv420p",
            output_args=["-preset", "ultrafast", "-crf", "20"],
            ffmpeg_bin=self.ffmpeg_bin,
        )
        try:
            for frame in frames:
                arr = np.asarray(frame, dtype=np.uint8)
                if arr.shape[:2] != (height, width):
                    arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
                writer.write(arr)
            writer.close()
        except Exception:
            writer.abort()
            raise

    # from ..._record_mp4.py:1296-1305
    def _episode_index_and_offset(self, root: pathlib.Path) -> tuple[int, int, list[dict[str, Any]]]:
        episodes_path = root / "meta" / "episodes.jsonl"
        episodes: list[dict[str, Any]] = []
        if episodes_path.is_file():
            for line in episodes_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    episodes.append(json.loads(line))
        next_episode = max([int(ep.get("episode_index", -1)) for ep in episodes], default=-1) + 1
        index_offset = sum(int(ep.get("length", 0)) for ep in episodes)
        return next_episode, index_offset, episodes

    # from ..._record_mp4.py:1307-1438
    def _write_lerobot_episode(self, snapshot: dict[str, Any]) -> None:
        try:
            import pandas as pd

            root = self.root
            with _LEROBOT_WRITE_LOCK:
                episode_index, index_offset, episodes = self._episode_index_and_offset(root)
                chunk_dir = root / "data" / "chunk-000"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                (root / "meta").mkdir(parents=True, exist_ok=True)

                t_action = snapshot["timestamps_action"]
                t_robot = snapshot["timestamps_robot"]
                if len(t_action) == 0 or len(t_robot) == 0:
                    raise RuntimeError("Cannot export LeRobot episode without action and robot samples.")
                duration_s = max(float(t_action[-1] - t_action[0]), 1.0 / self.fps)
                timestamps = np.arange(0.0, duration_s + 1e-9, 1.0 / self.fps, dtype=np.float64)
                frame_count = int(len(timestamps))

                action = self._resample(t_action, snapshot["action"], timestamps)
                eef_pose = self._resample(t_robot, snapshot["eef_pose"], timestamps)
                tcp_wrench = self._resample(t_robot, snapshot["tcp_wrench"], timestamps)
                gripper_raw = self._resample(t_robot, snapshot["gripper_position"].reshape(-1, 1), timestamps)
                gripper_norm = np.clip(gripper_raw[:, 0] / 255.0, 0.0, 1.0)
                if not self.include_force:
                    # Honor include_force_in_state: keep the 13-D contract but zero the
                    # wrench dims (CONTRACTS §3/§8 -- state stays 13-D).
                    tcp_wrench = np.zeros_like(tcp_wrench)
                state = np.concatenate([eef_pose, gripper_norm[:, None], tcp_wrench], axis=1)
                action[:, 6] = np.clip(action[:, 6], 0.0, 1.0)

                df = pd.DataFrame(
                    {
                        "timestamp": timestamps.astype(np.float32),
                        "frame_index": np.arange(frame_count, dtype=np.int64),
                        "episode_index": np.full(frame_count, episode_index, dtype=np.int64),
                        "index": np.arange(index_offset, index_offset + frame_count, dtype=np.int64),
                        "task_index": np.zeros(frame_count, dtype=np.int64),
                        "action": [row.tolist() for row in action],
                        "observation.state": [row.tolist() for row in state],
                    }
                )
                parquet_path = chunk_dir / f"episode_{episode_index:06d}.parquet"
                df.to_parquet(parquet_path, index=False)

                video_root = root / "videos" / "chunk-000"
                hand_video = video_root / "observation.images.hand" / f"episode_{episode_index:06d}.mp4"
                view1_video = video_root / "observation.images.view1" / f"episode_{episode_index:06d}.mp4"
                view2_video = video_root / "observation.images.view2" / f"episode_{episode_index:06d}.mp4"
                self._write_video(
                    hand_video, snapshot["hand_frames"], width=self.hand_width, height=self.hand_height
                )
                # NOTE: view1 and view2 both use the external frames -- preserved verbatim
                # from source (the LeRobot recorder only captured hand + external streams).
                self._write_video(
                    view1_video, snapshot["external_frames"], width=self.external_width, height=self.external_height
                )
                self._write_video(
                    view2_video, snapshot["external_frames"], width=self.external_width, height=self.external_height
                )

                source_demo_id = f"live::{snapshot['episode_time']}"
                episode_record = {
                    "episode_index": int(episode_index),
                    "tasks": [self.task],
                    "length": int(frame_count),
                    "source_demo_id": source_demo_id,
                    "language_instruction": self.prompt,
                }
                episodes.append(episode_record)
                with (root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as f:
                    for ep in episodes:
                        f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                (root / "meta" / "tasks.jsonl").write_text(
                    json.dumps({"task_index": 0, "task": self.prompt}, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                total_frames = sum(int(ep.get("length", 0)) for ep in episodes)
                (root / "meta" / "info.json").write_text(
                    json.dumps(
                        _lerobot_info(
                            len(episodes),
                            total_frames,
                            self.fps,
                            video_fps=self.video_fps,
                            hand_width=self.hand_width,
                            hand_height=self.hand_height,
                            external_width=self.external_width,
                            external_height=self.external_height,
                            include_force=self.include_force,
                        ),
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                processed = [str(ep.get("source_demo_id", "")) for ep in episodes if ep.get("source_demo_id")]
                (root / "meta" / "processed_demos.json").write_text(
                    json.dumps(processed, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

                stats_record = {
                    "episode_index": int(episode_index),
                    "stats": {
                        "action": _array_stats(action),
                        "observation.state": _array_stats(state),
                        "timestamp": _scalar_stats(timestamps),
                        "frame_index": _scalar_stats(np.arange(frame_count)),
                        "episode_index": _scalar_stats(np.full(frame_count, episode_index)),
                        "index": _scalar_stats(np.arange(index_offset, index_offset + frame_count)),
                        "task_index": _scalar_stats(np.zeros(frame_count)),
                        "observation.images.hand": _image_stats_stub(frame_count),
                        "observation.images.view1": _image_stats_stub(frame_count),
                        "observation.images.view2": _image_stats_stub(frame_count),
                    },
                }
                stats_path = root / "meta" / "episodes_stats.jsonl"
                existing_stats = []
                if stats_path.is_file():
                    existing_stats = [line for line in stats_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                existing_stats.append(json.dumps(stats_record, ensure_ascii=False))
                stats_path.write_text("\n".join(existing_stats) + "\n", encoding="utf-8")

            print(
                "[Client] LeRobot episode saved: "
                f"episode_index={episode_index}, frames={frame_count}, path={parquet_path}"
            )
        except Exception:
            print("[Client] LeRobot episode export failed:")
            traceback.print_exc()


# --------------------------------------------------------------------------- #
# Raw policy-rollout recorder.                                                 #
# --------------------------------------------------------------------------- #
class RawPolicyEpisodeRecorder:
    """One directory per episode: steps.jsonl + *.npy + 3 mp4 + metadata.json.

    Extracted from ``deploy_pi05_haoyuan_spacemouse_record_mp4_0619_async.py:321-756``.
    The combined ``append_step`` is split into ``append_observation`` (buffers the
    frame + state, writes the per-step mp4 frames) and ``append_action`` (commits the
    jsonl row + arrays), per the CONTRACTS §8 protocol. High-rate action logging and
    the spacemouse-trace ``context`` plumbing are dropped (CONTRACTS §11).

    ``discard()`` now truly removes the episode directory (CONTRACTS §8, bug #1).
    """

    def __init__(self, config: HostConfig, *, root: pathlib.Path | str | None = None):
        rec = config.recording
        self.config = config
        self.root = pathlib.Path(root or rec.raw_output_dir).expanduser().resolve()
        self.prompt = str(config.task.prompt)
        self.instruction = _sanitize_instruction(self.prompt)
        self.task = str(config.task.preset or "ram")
        self.fps = max(1, int(rec.fps))
        self.ffmpeg_bin = str(rec.ffmpeg_bin)
        self.include_force = bool(rec.include_force_in_state)
        self.policy_image_hw = tuple(int(v) for v in config.cameras.policy_image_hw)  # (H, W)
        self.episode_time = time.strftime("%Y%m%d%H%M%S")
        self.started_at = time.time()
        # from ..._0619_async.py:346-349
        self.episode_dir = self.root / time.strftime("%Y%m%d") / self.instruction / f"episode_{self.episode_time}"
        self.video_dir = self.episode_dir / "videos"
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._writers: dict[str, FFmpegRawVideoWriter] = {}
        self._writer_shapes: dict[str, tuple[int, ...]] = {}
        self._steps_fp = (self.episode_dir / "steps.jsonl").open("a", encoding="utf-8", buffering=1)
        self._finalized = False
        self._success = False
        self._status = "running"
        self._success_timestamp: float | None = None
        # Pending observation buffered by append_observation, committed by append_action.
        self._pending: dict[str, Any] | None = None
        # from ..._0619_async.py:363-369
        self._timestamps: list[float] = []
        self._wall_timestamps: list[float] = []
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._actual_tcp_pose_after_action: list[np.ndarray] = []
        self._actual_gripper_raw_after_action: list[float] = []
        self._target_reached: list[bool] = []
        self._commanded_gripper_raw: list[float] = []
        print(f"[Client] Raw policy rollout recording enabled: {self.episode_dir}")

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def length(self) -> int:
        return len(self._actions)

    # from ..._0619_async.py:389-410
    def _writer(self, key: str, frame: np.ndarray) -> FFmpegRawVideoWriter:
        frame = np.asarray(frame, dtype=np.uint8)
        shape = tuple(int(dim) for dim in frame.shape)
        writer = self._writers.get(key)
        if writer is not None:
            if self._writer_shapes[key] != shape:
                raise ValueError(f"{key} frame shape changed from {self._writer_shapes[key]} to {shape}")
            return writer
        height, width = int(frame.shape[0]), int(frame.shape[1])
        writer = FFmpegRawVideoWriter(
            output_path=self.video_dir / f"{key}.mp4",
            width=width,
            height=height,
            fps=self.fps,
            input_pixel_format="rgb24",
            codec="libx264",
            output_pixel_format="yuv420p",
            output_args=["-preset", "ultrafast", "-crf", "20"],
            ffmpeg_bin=self.ffmpeg_bin,
        )
        self._writers[key] = writer
        self._writer_shapes[key] = shape
        return writer

    # from ..._0619_async.py:412-422
    def _write_video_frames(self, obs: dict[str, Any]) -> dict[str, str]:
        frames = {
            "observation.images.hand": _resize_rgb_for_policy(obs["hand_image"], self.policy_image_hw),
            "observation.images.view1": _resize_rgb_for_policy(obs["external_image"], self.policy_image_hw),
            "observation.images.view2": _resize_rgb_for_policy(obs["right_wrist_image"], self.policy_image_hw),
        }
        paths: dict[str, str] = {}
        for key, frame in frames.items():
            self._writer(key, frame).write(frame)
            paths[key] = str(self.video_dir / f"{key}.mp4")
        return paths

    def append_observation(self, obs: dict[str, Any], state: np.ndarray) -> None:
        """Buffer the frame + state; committed on the next append_action."""
        with self._lock:
            if self._finalized:
                return
            # from ..._0619_async.py:446-448 (state slice + dataset gripper binarization)
            state_arr = np.asarray(state, dtype=np.float32).reshape(-1)[: len(STATE_LABELS)].copy()
            if state_arr.size >= 7:
                state_arr[6] = _dataset_binary_gripper_open_value(state_arr[6])
            if not self.include_force and state_arr.size >= 13:
                state_arr[7:13] = 0.0  # honor include_force_in_state (keep 13-D)
            video_paths = self._write_video_frames(obs)
            self._pending = {
                "state": state_arr,
                "video_paths": video_paths,
                "hand_timestamp": obs.get("hand_timestamp"),
                "external_timestamp": obs.get("external_timestamp"),
                "right_wrist_timestamp": obs.get("right_wrist_timestamp"),
            }

    # from ..._0619_async.py:424-498 (append_step, minus context/high-rate)
    def append_action(self, action: np.ndarray, result: dict[str, Any]) -> None:
        with self._lock:
            if self._finalized:
                return
            pending = self._pending
            if pending is None:
                # No matching observation for this action; skip to keep rows aligned.
                return
            self._pending = None
            frame_index = len(self._actions)
            dataset_timestamp = float(frame_index) / float(self.fps)
            wall_timestamp = time.time()
            state_arr = np.asarray(pending["state"], dtype=np.float32).reshape(-1)
            action_arr = np.asarray(action, dtype=np.float32).reshape(-1)[: len(ACTION_LABELS)].copy()
            if action_arr.size >= 7:
                action_arr[6] = _dataset_binary_gripper_open_value(action_arr[6])
            actual_tcp = np.asarray(result.get("actual_tcp_pose", np.full((6,), np.nan)), dtype=np.float32)
            actual_gripper_raw = float(result.get("actual_gripper_raw", np.nan))
            commanded_gripper_raw = float(result.get("commanded_gripper_raw", np.nan))
            target_reached = bool(result.get("target_reached", True))

            self._timestamps.append(dataset_timestamp)
            self._wall_timestamps.append(wall_timestamp)
            self._states.append(state_arr.copy())
            self._actions.append(action_arr.copy())
            self._actual_tcp_pose_after_action.append(actual_tcp.reshape(-1).copy())
            self._actual_gripper_raw_after_action.append(actual_gripper_raw)
            self._commanded_gripper_raw.append(commanded_gripper_raw)
            self._target_reached.append(target_reached)

            row = {
                "timestamp": dataset_timestamp,
                "wall_timestamp_unix_s": round(float(wall_timestamp), 6),
                "frame_index": int(frame_index),
                "episode_index": 0,
                "index": int(frame_index),
                "task_index": 0,
                "task": self.task,
                "prompt": self.prompt,
                "observation.state": state_arr.tolist(),
                "action": action_arr.tolist(),
                "observation_image_paths": pending["video_paths"],
                "observation_timestamps_unix_s": {
                    "hand": pending["hand_timestamp"],
                    "view1": pending["external_timestamp"],
                    "view2": pending["right_wrist_timestamp"],
                },
                "action_result": {
                    "commanded_tcp_pose": _jsonable(result.get("commanded_tcp_pose", action_arr[:6])),
                    "commanded_gripper_raw": commanded_gripper_raw,
                    "actual_tcp_pose": actual_tcp.tolist(),
                    "actual_gripper_raw": actual_gripper_raw,
                    "target_reached": target_reached,
                    "target_check_skipped": bool(result.get("target_check_skipped", False)),
                    "wait_time_s": float(result.get("wait_time_s", 0.0)),
                    "pos_err_m": float(result.get("pos_err_m", float("nan"))),
                    "rot_err_rad": float(result.get("rot_err_rad", float("nan"))),
                },
            }
            self._steps_fp.write(json.dumps(_jsonable(row), ensure_ascii=True) + "\n")

    # from ..._0619_async.py:579-583
    def mark_success(self) -> None:
        with self._lock:
            self._success = True
            self._success_timestamp = time.time()
            self._status = "success"

    # from ..._0619_async.py:585-597
    def _close_writers(self, *, abort: bool = False) -> str:
        errors: list[str] = []
        writers = self._writers
        self._writers = {}
        for key in sorted(writers):
            try:
                if abort:
                    writers[key].abort()
                else:
                    writers[key].close()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{key}: {exc}")
        return "; ".join(errors)

    # from ..._0619_async.py:599-613
    def _save_array(
        self,
        filename: str,
        values: list[Any],
        *,
        dtype: Any | None = None,
        empty_row_shape: tuple[int, ...] | None = None,
    ) -> None:
        arr = np.asarray(values, dtype=dtype)
        if len(values) == 0 and empty_row_shape is not None:
            arr = np.zeros((0, *empty_row_shape), dtype=dtype)
        np.save(self.episode_dir / filename, arr)

    # from ..._0619_async.py:615-753 (minus high-rate action streams)
    def finalize(self, *, success: bool = True, status: str = "stopped") -> pathlib.Path:
        with self._lock:
            if self._finalized:
                return self.episode_dir
            if success is True:
                self._success = True
                if self._success_timestamp is None:
                    self._success_timestamp = time.time()
            elif success is False:
                self._success = False
            self._status = "success" if self._success else str(status or "stopped")
            self._finalized = True

        finalize_error = self._close_writers()
        try:
            self._steps_fp.close()
        except Exception as exc:  # noqa: BLE001
            finalize_error = f"{finalize_error}; steps close: {exc}" if finalize_error else f"steps close: {exc}"

        self._save_array("timestamp.npy", self._timestamps, dtype=np.float32)
        self._save_array("wall_timestamp_unix_s.npy", self._wall_timestamps, dtype=np.float64)
        self._save_array("observation.state.npy", self._states, dtype=np.float32, empty_row_shape=(len(STATE_LABELS),))
        self._save_array("action.npy", self._actions, dtype=np.float32, empty_row_shape=(len(ACTION_LABELS),))
        self._save_array("actual_tcp_pose_after_action.npy", self._actual_tcp_pose_after_action, dtype=np.float32)
        self._save_array("actual_gripper_raw_after_action.npy", self._actual_gripper_raw_after_action, dtype=np.float32)
        self._save_array("commanded_gripper_raw.npy", self._commanded_gripper_raw, dtype=np.float32)
        self._save_array("target_reached.npy", self._target_reached, dtype=np.bool_)

        length = int(len(self._actions))
        metadata = {
            "format": "openpi_policy_rollout_raw_v1",
            "reference_dataset": REFERENCE_DATASET_PATH,
            "status": self._status,
            "success": bool(self._success),
            "success_timestamp": float(self._success_timestamp or 0.0),
            "prompt": self.prompt,
            "task": self.task,
            "instruction": self.instruction,
            "episode_time": self.episode_time,
            "length": length,
            "fps": int(self.fps),
            "action_space": "commanded_absolute_tcp_pose_gripper",
            "gripper_semantics": {"open": 1.0, "closed": 0.0},
            "include_force": bool(self.include_force),
            "features": {
                "action": {"dtype": "float32", "shape": [7], "names": list(ACTION_LABELS)},
                "observation.state": {
                    "dtype": "float32",
                    "shape": [len(STATE_LABELS)],
                    "names": list(STATE_LABELS),
                },
                "timestamp": {"dtype": "float32", "shape": [1]},
                "frame_index": {"dtype": "int64", "shape": [1]},
                "episode_index": {"dtype": "int64", "shape": [1]},
                "index": {"dtype": "int64", "shape": [1]},
                "task_index": {"dtype": "int64", "shape": [1]},
                "observation.images.hand": {
                    "dtype": "video",
                    "shape": [*self.policy_image_hw, 3],
                    "path": "videos/observation.images.hand.mp4",
                },
                "observation.images.view1": {
                    "dtype": "video",
                    "shape": [*self.policy_image_hw, 3],
                    "path": "videos/observation.images.view1.mp4",
                },
                "observation.images.view2": {
                    "dtype": "video",
                    "shape": [*self.policy_image_hw, 3],
                    "path": "videos/observation.images.view2.mp4",
                },
            },
            "files": {
                "steps": "steps.jsonl",
                "timestamp": "timestamp.npy",
                "observation.state": "observation.state.npy",
                "action": "action.npy",
                "videos": {
                    "observation.images.hand": "videos/observation.images.hand.mp4",
                    "observation.images.view1": "videos/observation.images.view1.mp4",
                    "observation.images.view2": "videos/observation.images.view2.mp4",
                },
            },
            "recording_started_at_unix_s": round(float(self.started_at), 6),
            "recording_finished_at_unix_s": round(float(time.time()), 6),
            "finalize_error": finalize_error,
        }
        (self.episode_dir / "metadata.json").write_text(
            json.dumps(_jsonable(metadata), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        print(f"[Client] Raw policy rollout saved ({self._status}): {self.episode_dir}")
        return self.episode_dir

    def discard(self, *, status: str = "failure") -> pathlib.Path:
        """Truly delete the episode directory (CONTRACTS §8 fix, unlike the old
        ``finalize(success=False)`` which kept the partial files)."""
        with self._lock:
            already = self._finalized
            self._finalized = True
            # Kill in-flight ffmpeg processes so nothing holds the files open.
            self._close_writers(abort=True)
            try:
                if not self._steps_fp.closed:
                    self._steps_fp.close()
            except Exception:  # noqa: BLE001
                pass
        if not already:
            shutil.rmtree(self.episode_dir, ignore_errors=True)
            print(f"[Client] Raw policy rollout discarded (status={status}); deleted {self.episode_dir}")
        return self.episode_dir

    def save(self, success: bool) -> pathlib.Path:
        return self.finalize(success=bool(success))


# --------------------------------------------------------------------------- #
# Tee recorder (fan-out over multiple formats).                                #
# --------------------------------------------------------------------------- #
class _TeeEpisodeRecorder:
    """Fan every recorder call out to each underlying recorder.

    ``finalize``/``discard`` return the first child's path. ``discard`` removes
    files for every format (LeRobot writes nothing; Raw rmtrees its dir).
    """

    def __init__(self, recorders: list[EpisodeRecorder]):
        if not recorders:
            raise ValueError("_TeeEpisodeRecorder requires at least one recorder")
        self._recorders = recorders

    def append_observation(self, obs: dict[str, Any], state: np.ndarray) -> None:
        for rec in self._recorders:
            rec.append_observation(obs, state)

    def append_action(self, action: np.ndarray, result: dict[str, Any]) -> None:
        for rec in self._recorders:
            rec.append_action(action, result)

    def mark_success(self) -> None:
        for rec in self._recorders:
            rec.mark_success()

    def finalize(self, *, success: bool = True, status: str = "stopped") -> pathlib.Path:
        paths = [rec.finalize(success=success, status=status) for rec in self._recorders]
        return paths[0]

    def discard(self, *, status: str = "failure") -> pathlib.Path:
        paths = [rec.discard(status=status) for rec in self._recorders]
        return paths[0]

    def save(self, success: bool) -> pathlib.Path:
        return self.finalize(success=bool(success))


# --------------------------------------------------------------------------- #
# Factory.                                                                     #
# --------------------------------------------------------------------------- #
_RECORDER_TYPES: dict[str, Callable[[HostConfig], EpisodeRecorder]] = {
    "lerobot": LeRobotEpisodeRecorder,
    "raw": RawPolicyEpisodeRecorder,
}


def make_recorder(config: HostConfig) -> EpisodeRecorder:
    """Mint one fresh recorder for a single episode (Tee if >1 format requested)."""
    formats = tuple(config.recording.formats)
    if not formats:
        raise ValueError("config.recording.formats is empty; nothing to record.")
    recorders: list[EpisodeRecorder] = []
    for fmt in formats:
        try:
            factory = _RECORDER_TYPES[fmt]
        except KeyError as exc:
            raise ValueError(f"Unknown recording format {fmt!r}; expected one of {sorted(_RECORDER_TYPES)}") from exc
        recorders.append(factory(config))
    if len(recorders) == 1:
        return recorders[0]
    return _TeeEpisodeRecorder(recorders)


def make_recorder_factory(config: HostConfig) -> Callable[[], EpisodeRecorder]:
    """Return a zero-arg callable that mints a fresh recorder per episode."""

    def factory() -> EpisodeRecorder:
        return make_recorder(config)

    return factory
