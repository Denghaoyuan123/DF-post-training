"""Unified multi-RealSense capture for the clean pi0.5 rollout stack.

One :class:`MultiCameraManager` drives ``N`` identical per-camera pipelines
(one per :class:`~openpi_rollout.config.CameraSpec`), a background sampler thread
that publishes into a timestamped ring, and the freshness / policy-resize
helpers the runtime needs.

This unifies the two capture paths that existed in the legacy framework:
  * the webapp ``CameraRecorder`` (hand + external via product-id auto-detect),
  * the ``_RightWristRealSense`` helper (view2 by explicit serial),
into a single ``_RealSensePipeline`` class. The RealSense profile negotiation,
BGR->RGB conversion, busy-device hardware-reset recovery, timestamped sampler
ring, and freshness guard are faithfully extracted from:
  * vendor/record_multi_camera_npy_web.py  CameraRecorder
      (profile negotiation 1026-1163; hardware reset 1165-1196;
       nonblocking read + bgr->rgb 1590-1650; runtime reconnect 1652-1817)
  * deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py
      (_RightWristRealSense 655-856; _resize_rgb_for_policy 206-224;
       POLICY_IMAGE_SHAPE 63-65; _load_static_rgb_image 167-176)
  * deploy_pi05_haoyuan.py  HardwareRuntime recovery 1896-1990
  * deploy_pi05_haoyuan_spacemouse_record_mp4_0708_velocity_continuous.py
      (sampler ring + nearest-by-timestamp lookup 778-905, 969-984)
  * deploy_pi05_camera_freshness.py  (fresh-frame enforcement 1-136)
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any

import numpy as np

from openpi_rollout.config import CamerasConfig, CameraSpec

# pyrealsense2 is the only heavy hardware SDK here; guard it so the module still
# imports on machines without the RealSense runtime (e.g. the GPU/policy box).
try:  # pragma: no cover - depends on host
    import pyrealsense2 as rs  # type: ignore
except Exception:  # pragma: no cover
    rs = None  # type: ignore


# from record_multi_camera_npy_web.py:54 / 0608:68-76 (RGB profile fallback ladder)
FRAME_WAIT_TIMEOUT_MS = 100
RGB_PROFILE_CANDIDATES: list[tuple[int, int, int]] = [
    (640, 480, 15),
    (640, 480, 30),
    (480, 270, 15),
    (480, 270, 5),
    (640, 480, 5),
    (424, 240, 15),
    (424, 240, 5),
]

# from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:63-65
POLICY_IMAGE_HEIGHT = 480
POLICY_IMAGE_WIDTH = 640
POLICY_IMAGE_SHAPE = (POLICY_IMAGE_HEIGHT, POLICY_IMAGE_WIDTH, 3)


# --------------------------------------------------------------------------- #
# Public value types                                                          #
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class CameraFrame:
    """One captured RGB(-D) frame for a role.

    ``timestamp`` is the wall-clock (``time.time()``) capture stamp; ``age_s`` is
    filled in at read time as ``now - timestamp``.
    """

    rgb: np.ndarray  # uint8[H, W, 3], already BGR->RGB converted
    depth: np.ndarray | None
    timestamp: float
    age_s: float = 0.0


# --------------------------------------------------------------------------- #
# Module helper: policy resize                                                #
# --------------------------------------------------------------------------- #
def resize_rgb_for_policy(
    rgb: np.ndarray,
    width: int = POLICY_IMAGE_WIDTH,
    height: int = POLICY_IMAGE_HEIGHT,
) -> np.ndarray:
    """Resize an RGB image to the trained-model image shape (default 480x640).

    Extracted from deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:206-224.
    """
    import cv2  # lazy: cv2 is not needed to import this module

    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"RGB image must have shape [H, W, 3], got {image.shape}")
    if image.shape[0] == int(height) and image.shape[1] == int(width):
        return image
    interpolation = (
        cv2.INTER_AREA
        if image.shape[0] >= int(height) and image.shape[1] >= int(width)
        else cv2.INTER_LINEAR
    )
    return cv2.resize(
        image,
        (int(width), int(height)),
        interpolation=interpolation,
    ).astype(np.uint8, copy=False)


def _load_static_rgb_image(path: str, *, width: int, height: int) -> np.ndarray:
    """Load a fixed image as an RGB uint8 frame (from 0608:167-176)."""
    import cv2

    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Static camera image not found or unreadable: {path}")
    if image_bgr.shape[1] != int(width) or image_bgr.shape[0] != int(height):
        image_bgr = cv2.resize(image_bgr, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.uint8, copy=False)


# --------------------------------------------------------------------------- #
# One RealSense pipeline (unifies CameraRecorder + _RightWristRealSense)       #
# --------------------------------------------------------------------------- #
class _RealSensePipeline:
    """A single RealSense color+depth pipeline for one :class:`CameraSpec`.

    Profile negotiation / retry / hardware-reset extracted verbatim from
    record_multi_camera_npy_web.py CameraRecorder._start_pipeline_with_retry
    (1051-1196) and _RightWristRealSense._start (0608:763-827); the two legacy
    paths are identical apart from serial resolution, so they collapse here.
    """

    def __init__(
        self,
        spec: CameraSpec,
        *,
        capture_fps: int,
        start_retries: int,
        retry_delay_s: float,
        busy_hardware_reset: bool,
        post_reset_wait_s: float,
        exclude_serials: set[str],
    ):
        if rs is None:
            raise RuntimeError(
                "pyrealsense2 is not available; cannot open RealSense camera "
                f"for role {spec.role!r}."
            )
        self.spec = spec
        self.role = spec.role
        self.capture_fps = max(1, int(capture_fps))
        self.color_width = max(160, int(spec.width))
        self.color_height = max(120, int(spec.height))
        self.depth_width = self.color_width
        self.depth_height = self.color_height
        self.fps = self.capture_fps
        self._start_retries = max(0, int(start_retries))
        self._retry_delay_s = max(0.0, float(retry_delay_s))
        self._busy_hardware_reset = bool(busy_hardware_reset)
        self._post_reset_wait_s = max(0.0, float(post_reset_wait_s))
        self._exclude_serials = set(exclude_serials)
        self.serial: str | None = None
        self._pipeline: Any = None
        self._reset_attempted = False

    # -- device enumeration (record_multi_camera_npy_web.py:1480-1524) --------
    @staticmethod
    def _find_device_by_serial(serial_query: str) -> dict[str, str] | None:
        context = rs.context()
        for device in context.query_devices():
            try:
                serial = device.get_info(rs.camera_info.serial_number)
                if serial != serial_query:
                    continue
                return {
                    "serial": serial,
                    "pid": device.get_info(rs.camera_info.product_id).upper(),
                    "name": device.get_info(rs.camera_info.name),
                }
            except Exception:
                continue
        return None

    def _auto_select_serial(self) -> str | None:
        """Pick the first connected RealSense not already claimed by another role.

        Merges CameraRecorder._find_device_by_product_ids (1480-1493) and
        _RightWristRealSense._auto_select_serial (0608:685-695): CameraSpec
        carries no product-id filter, so we auto-enumerate the first unused unit.
        """
        context = rs.context()
        for device in context.query_devices():
            try:
                serial = device.get_info(rs.camera_info.serial_number)
            except Exception:
                continue
            if serial in self._exclude_serials:
                continue
            return serial
        return None

    @staticmethod
    def _describe_devices() -> str:
        context = rs.context()
        desc = []
        for device in context.query_devices():
            try:
                name = device.get_info(rs.camera_info.name)
                pid = device.get_info(rs.camera_info.product_id)
                serial = device.get_info(rs.camera_info.serial_number)
                desc.append(f"{name}(pid={pid},serial={serial})")
            except Exception:
                continue
        return ", ".join(desc) if desc else "none"

    # -- profile negotiation (record_multi_camera_npy_web.py:986-1049) --------
    def _supported_rgb_modes(self, serial: str) -> set[tuple[int, int, int]]:
        modes: set[tuple[int, int, int]] = set()
        context = rs.context()
        target = None
        for device in context.query_devices():
            try:
                if device.get_info(rs.camera_info.serial_number) == serial:
                    target = device
                    break
            except Exception:
                continue
        if target is None:
            return modes
        for sensor in target.query_sensors():
            for profile in sensor.get_stream_profiles():
                try:
                    if str(profile.stream_type()) != "stream.color":
                        continue
                    video = profile.as_video_stream_profile()
                    modes.add((int(video.width()), int(video.height()), int(profile.fps())))
                except Exception:
                    continue
        return modes

    def _profile_candidates(self) -> list[tuple[int, int, int]]:
        requested = (self.color_width, self.color_height, self.fps)
        candidates = [requested, *RGB_PROFILE_CANDIDATES]
        unique: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for item in candidates:
            if item[0] <= 0 or item[1] <= 0 or item[2] <= 0 or item in seen:
                continue
            seen.add(item)
            unique.append(item)
        return unique

    @staticmethod
    def _preferred_depth_resolution(
        device_info: dict[str, str] | None,
        color_width: int,
        color_height: int,
    ) -> tuple[int, int]:
        # record_multi_camera_npy_web.py:1003-1009 — D435 (pid 0B07) caps depth.
        pid = str((device_info or {}).get("pid") or "").upper()
        if pid == "0B07" and (color_width > 848 or color_height > 480):
            return 848, 480
        return color_width, color_height

    def _build_pipeline_config(
        self,
        serial: str,
        color_width: int,
        color_height: int,
        depth_width: int,
        depth_height: int,
        fps: int,
    ):
        # record_multi_camera_npy_web.py:986-1001
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, color_width, color_height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, depth_width, depth_height, rs.format.z16, fps)
        return pipeline, config

    def _hardware_reset(self, serial: str) -> bool:
        # record_multi_camera_npy_web.py:1165-1196
        context = rs.context()
        for device in context.query_devices():
            try:
                if device.get_info(rs.camera_info.serial_number) != serial:
                    continue
                print(
                    f"[Cameras] attempting hardware reset for {self.role} camera ({serial}); "
                    f"waiting {self._post_reset_wait_s:.2f}s for reconnect..."
                )
                device.hardware_reset()
                self._wait_for_device(serial, self._post_reset_wait_s)
                return True
            except Exception as exc:
                print(f"[Cameras] WARNING: hardware reset failed for {self.role} ({serial}): {exc}")
                return False
        print(f"[Cameras] WARNING: could not find {self.role} camera ({serial}) for hardware reset.")
        return False

    def _wait_for_device(self, serial: str, timeout: float) -> bool:
        deadline = time.time() + max(0.0, float(timeout))
        while time.time() <= deadline:
            if self._find_device_by_serial(serial) is not None:
                return True
            time.sleep(0.2)
        return self._find_device_by_serial(serial) is not None

    def _open_pipeline(self, serial: str, device_info: dict[str, str] | None) -> bool:
        """Start the pipeline, negotiating profiles with retry + busy reset.

        Extracted from CameraRecorder._start_pipeline_with_retry (1051-1163).
        Returns True on success (sets ``self._pipeline``).
        """
        supported = self._supported_rgb_modes(serial)
        candidates = self._profile_candidates()
        if supported:
            candidates = [item for item in candidates if item in supported]
        if not candidates:
            raise RuntimeError(
                f"No supported RGB profile found for {self.role} camera ({serial}). "
                f"Requested {self.color_width}x{self.color_height}@{self.fps}."
            )

        failures: list[str] = []
        total_attempts = self._start_retries + 1
        self._reset_attempted = False

        for profile_width, profile_height, profile_fps in candidates:
            profile_name = f"{profile_width}x{profile_height}@{profile_fps}"
            depth_width, depth_height = self._preferred_depth_resolution(
                device_info, profile_width, profile_height
            )
            for attempt in range(1, total_attempts + 1):
                pipeline, config = self._build_pipeline_config(
                    serial, profile_width, profile_height, depth_width, depth_height, profile_fps
                )
                try:
                    pipeline.start(config)
                    self._pipeline = pipeline
                    self.color_width, self.color_height = profile_width, profile_height
                    self.depth_width, self.depth_height = depth_width, depth_height
                    self.fps = profile_fps
                    print(
                        f"[Cameras] {self.role} connected: serial={serial}, "
                        f"rgb={profile_width}x{profile_height}@{profile_fps}, "
                        f"depth={depth_width}x{depth_height}@{profile_fps}."
                    )
                    return True
                except RuntimeError as exc:
                    err_str = str(exc)
                    busy = ("Device or resource busy" in err_str) or ("errno=16" in err_str)
                    missing_video_node = (
                        "map_device_descriptor Cannot open '/dev/video" in err_str
                        and "No such file or directory" in err_str
                    )
                    should_retry = (busy or missing_video_node) and attempt < total_attempts
                    if should_retry:
                        print(
                            f"[Cameras] WARNING: {self.role} ({serial}) profile {profile_name} "
                            f"not ready, retry {attempt}/{self._start_retries} in "
                            f"{self._retry_delay_s:.2f}s..."
                        )
                        if self._busy_hardware_reset and not self._reset_attempted:
                            self._reset_attempted = self._hardware_reset(serial)
                        time.sleep(self._retry_delay_s)
                        continue
                    failures.append(f"{profile_name}: {exc}")
                    if busy:
                        # Busy is not profile-specific; more profiles will not help.
                        detail = "\n  - " + "\n  - ".join(failures[-5:])
                        raise RuntimeError(
                            f"Failed to start {self.role} camera ({serial}) because device is "
                            f"busy. Close realsense-viewer / other recorders and retry.{detail}"
                        )
                    break

        detail = "\n  - " + "\n  - ".join(failures[-5:])
        raise RuntimeError(
            f"Failed to start {self.role} camera ({serial}) after profile fallbacks.{detail}"
        )

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> str:
        serial = str(self.spec.serial or "").strip() or self._auto_select_serial()
        if not serial:
            raise RuntimeError(
                f"{self.role} camera serial not provided and no unused RealSense found. "
                f"Connected devices: {self._describe_devices()}"
            )
        info = self._find_device_by_serial(serial)
        if info is None and self.spec.serial:
            raise RuntimeError(
                f"{self.role} camera serial {serial!r} not found. "
                f"Connected devices: {self._describe_devices()}"
            )
        self.serial = serial
        self._open_pipeline(serial, info)
        return serial

    def recover(self) -> bool:
        """Stop and restart this pipeline (record_multi_camera_npy_web.py:1665-1760)."""
        if self.serial is None:
            return False
        try:
            if self._pipeline is not None:
                self._pipeline.stop()
        except Exception:
            pass
        self._pipeline = None
        try:
            info = self._find_device_by_serial(self.serial)
            self._open_pipeline(self.serial, info)
            return self._pipeline is not None
        except Exception as exc:
            print(f"[Cameras] WARNING: {self.role} reconnect exception: {exc}")
            self._pipeline = None
            return False

    @staticmethod
    def _is_transient_frame_error(exc: Exception) -> bool:
        err = str(exc)
        return "frame_ref" in err or "null pointer passed for argument" in err

    def read(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Nonblocking RGB(-D) read, BGR->RGB converted.

        Extracted from CameraRecorder._get_frames_nonblocking / _extract_rgbd_images
        (1590-1650) and _RightWristRealSense.read (0608:829-847).
        """
        if self._pipeline is None:
            return None, None
        import cv2

        capture = self._pipeline.poll_for_frames()
        if not capture:
            try:
                capture = self._pipeline.wait_for_frames(timeout_ms=FRAME_WAIT_TIMEOUT_MS)
            except RuntimeError as exc:
                if self._is_transient_frame_error(exc) or "Frame didn't arrive within" in str(exc):
                    return None, None
                raise
        if not capture:
            return None, None
        try:
            color_frame = capture.get_color_frame()
            depth_frame = capture.get_depth_frame()
            if color_frame is None:
                return None, None
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = (
                np.asanyarray(depth_frame.get_data()).copy() if depth_frame is not None else None
            )
        except RuntimeError as exc:
            if self._is_transient_frame_error(exc):
                return None, None
            raise
        if color_image.size == 0:
            return None, None
        if depth_image is not None and depth_image.size == 0:
            depth_image = None
        return cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB), depth_image

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None


# --------------------------------------------------------------------------- #
# The manager                                                                 #
# --------------------------------------------------------------------------- #
class MultiCameraManager:
    """Drive N RealSense pipelines, sample into a timestamped ring, resize for policy."""

    def __init__(self, specs: tuple[CameraSpec, ...], cameras_cfg: CamerasConfig):
        self._specs: tuple[CameraSpec, ...] = tuple(specs)
        self._cfg = cameras_cfg
        self._role_to_key: dict[str, str] = {s.role: s.policy_key for s in self._specs}

        self._pipelines: dict[str, _RealSensePipeline] = {}
        self._static_frames: dict[str, np.ndarray] = {}
        self._latest: dict[str, CameraFrame] = {}
        self._lock = threading.Lock()
        # Timestamped ring of full multi-camera snapshots for nearest lookup.
        self._ring: list[dict[str, Any]] = []
        self._ring_size = max(1, int(cameras_cfg.ring_size))

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False

    # -- role helpers ---------------------------------------------------------
    def _spec(self, role: str) -> CameraSpec:
        for s in self._specs:
            if s.role == role:
                return s
        raise KeyError(role)

    def _zero_frame(self, spec: CameraSpec) -> np.ndarray:
        return np.zeros((spec.height, spec.width, 3), dtype=np.uint8)

    # -- lifecycle ------------------------------------------------------------
    def start(
        self,
        *,
        start_retries: int | None = None,
        retry_delay_s: float | None = None,
        busy_hardware_reset: bool | None = None,
    ) -> None:
        """Open every live pipeline, prime frames, and launch the sampler thread."""
        if self._started:
            return
        start_retries = self._cfg.start_retries if start_retries is None else start_retries
        retry_delay_s = self._cfg.start_retry_delay_s if retry_delay_s is None else retry_delay_s
        busy_hardware_reset = (
            self._cfg.busy_hardware_reset if busy_hardware_reset is None else busy_hardware_reset
        )
        post_reset_wait_s = max(2.0, float(retry_delay_s) * 4.0)

        # Resolve live pipelines in spec order, excluding serials already claimed
        # so N cameras stay on deterministic roles (record_multi_camera:457-461).
        claimed: set[str] = set()
        for spec in self._specs:
            if spec.static_image_path:
                self._static_frames[spec.role] = _load_static_rgb_image(
                    spec.static_image_path, width=spec.width, height=spec.height
                )
                print(f"[Cameras] {spec.role}: static image {spec.static_image_path}")
                continue
            pipe = _RealSensePipeline(
                spec,
                capture_fps=self._cfg.capture_fps,
                start_retries=start_retries,
                retry_delay_s=retry_delay_s,
                busy_hardware_reset=busy_hardware_reset,
                post_reset_wait_s=post_reset_wait_s,
                exclude_serials=claimed,
            )
            try:
                serial = pipe.start()
                claimed.add(serial)
                self._pipelines[spec.role] = pipe
            except Exception as exc:
                if spec.allow_missing:
                    print(f"[Cameras] WARNING: {spec.role} unavailable ({exc}); using zero frames.")
                else:
                    raise

        # Warm up: prime frames a few times before the sampler owns the pipelines.
        for _ in range(10):
            self._sample_once()
        self._started = True

        self._thread = threading.Thread(
            target=self._sampler_loop, name="pi-rollout-cameras", daemon=True
        )
        self._thread.start()
        print(
            f"[Cameras] sampler started: fps={self._cfg.capture_fps}, ring={self._ring_size}, "
            f"roles={[s.role for s in self._specs]}."
        )

    def _sampler_loop(self) -> None:
        # 0708 velocity_continuous _camera_sampler_loop (829-846): fixed-rate sampling.
        period_s = 1.0 / max(1.0, float(self._cfg.capture_fps))
        deadline = time.monotonic()
        while not self._stop.is_set():
            try:
                self._sample_once()
            except Exception as exc:
                print(f"[Cameras] sampler warning: {exc}")
            deadline += period_s
            wait_s = max(0.0, deadline - time.monotonic())
            self._stop.wait(wait_s)
            if deadline < time.monotonic() - period_s:
                deadline = time.monotonic()

    def _sample_once(self) -> None:
        """Read every source once, refresh ``_latest`` and append a ring snapshot."""
        now = time.time()
        frames: dict[str, CameraFrame] = {}
        for spec in self._specs:
            role = spec.role
            if role in self._static_frames:
                frames[role] = CameraFrame(
                    rgb=self._static_frames[role].copy(), depth=None, timestamp=now
                )
                continue
            pipe = self._pipelines.get(role)
            if pipe is None:
                continue
            try:
                rgb, depth = pipe.read()
            except Exception as exc:
                print(f"[Cameras] {role} read failed: {exc}")
                rgb, depth = None, None
            if rgb is not None:
                frames[role] = CameraFrame(
                    rgb=np.asarray(rgb, dtype=np.uint8),
                    depth=(np.asarray(depth) if depth is not None else None),
                    timestamp=now,
                )
        if not frames:
            return
        with self._lock:
            for role, frame in frames.items():
                self._latest[role] = frame
            snapshot: dict[str, Any] = {"capture_wall_timestamp_unix_s": now}
            for role, frame in self._latest.items():
                snapshot[role] = frame
            self._ring.append(snapshot)
            if len(self._ring) > self._ring_size:
                del self._ring[: len(self._ring) - self._ring_size]

    # -- reads ----------------------------------------------------------------
    def read_latest(self) -> dict[str, CameraFrame]:
        """Latest frame per role, with ``age_s`` computed against wall-clock now.

        Missing (allow_missing) roles are filled with a zero frame so the policy
        keys are always present (0708 _fill_optional_missing_frames analog).
        """
        now = time.time()
        out: dict[str, CameraFrame] = {}
        with self._lock:
            latest = dict(self._latest)
        for spec in self._specs:
            role = spec.role
            frame = latest.get(role)
            if frame is not None:
                out[role] = CameraFrame(
                    rgb=frame.rgb.copy(),
                    depth=(frame.depth.copy() if frame.depth is not None else None),
                    timestamp=frame.timestamp,
                    age_s=max(0.0, now - frame.timestamp),
                )
            elif spec.allow_missing:
                out[role] = CameraFrame(rgb=self._zero_frame(spec), depth=None, timestamp=now)
            else:
                raise RuntimeError(f"{role} camera frame is unavailable.")
        return out

    def nearest_snapshot(self, wall_timestamp_unix_s: float) -> dict[str, CameraFrame] | None:
        """Nearest-by-timestamp ring lookup (0708 _nearest_camera_snapshot 847-865)."""
        with self._lock:
            snapshots = list(self._ring)
        if not snapshots:
            return None
        selected = min(
            snapshots,
            key=lambda item: abs(
                float(item["capture_wall_timestamp_unix_s"]) - wall_timestamp_unix_s
            ),
        )
        return {
            role: CameraFrame(
                rgb=frame.rgb.copy(),
                depth=(frame.depth.copy() if frame.depth is not None else None),
                timestamp=frame.timestamp,
                age_s=max(0.0, wall_timestamp_unix_s - frame.timestamp),
            )
            for role, frame in selected.items()
            if isinstance(frame, CameraFrame)
        }

    def match_step_snapshots(
        self, wall_timestamps: list[float]
    ) -> list[dict[str, CameraFrame] | None]:
        """Match each executed-step wall timestamp to a unique nearest ring snapshot.

        Mirrors the original ``_unique_camera_snapshots_for_timestamps`` (0708:867+):
        each step gets the closest not-yet-assigned ring frame so recorded episodes are
        not desynced by re-using one frame across steps. Returns one entry per input
        timestamp (``None`` if the ring is empty).
        """
        with self._lock:
            ring = list(self._ring)
        if not ring:
            return [None for _ in wall_timestamps]
        used: set[int] = set()
        out: list[dict[str, CameraFrame] | None] = []
        for wall in wall_timestamps:
            best_i = None
            best_dt = None
            for i, item in enumerate(ring):
                if i in used:
                    continue
                dt = abs(float(item["capture_wall_timestamp_unix_s"]) - float(wall))
                if best_dt is None or dt < best_dt:
                    best_dt, best_i = dt, i
            if best_i is None:  # all ring frames already used -> fall back to global nearest
                best_i = min(
                    range(len(ring)),
                    key=lambda i: abs(
                        float(ring[i]["capture_wall_timestamp_unix_s"]) - float(wall)
                    ),
                )
            else:
                used.add(best_i)
            selected = ring[best_i]
            out.append(
                {
                    role: CameraFrame(
                        rgb=frame.rgb.copy(),
                        depth=(frame.depth.copy() if frame.depth is not None else None),
                        timestamp=frame.timestamp,
                        age_s=max(0.0, float(wall) - frame.timestamp),
                    )
                    for role, frame in selected.items()
                    if isinstance(frame, CameraFrame)
                }
            )
        return out

    def to_policy_observation(self, frames: dict[str, CameraFrame]) -> dict[str, np.ndarray]:
        """Map role frames to ``{policy_key: rgb 480x640}`` (0608 _build_infer_input)."""
        height, width = self._cfg.policy_image_hw
        out: dict[str, np.ndarray] = {}
        for role, key in self._role_to_key.items():
            frame = frames.get(role)
            if frame is None:
                raise RuntimeError(f"Missing {role} frame for policy key {key!r}.")
            out[key] = resize_rgb_for_policy(frame.rgb, width=width, height=height)
        return out

    # -- freshness (deploy_pi05_camera_freshness.py:1-136) --------------------
    def _role_is_fresh(
        self, role: str, baseline: float | None, max_age_s: float | None, now: float
    ) -> bool:
        with self._lock:
            frame = self._latest.get(role)
        if frame is None:
            return role in self._static_frames  # static roles are always "fresh"
        advanced = baseline is None or float(frame.timestamp) > float(baseline) + 1e-6
        if not advanced:
            return False
        if max_age_s is not None and (now - float(frame.timestamp)) > float(max_age_s):
            return False
        return True

    def _poll_fresh(
        self,
        roles: list[str],
        baselines: dict[str, float | None],
        max_age_s: float | None,
        attempts: int,
        retry_delay_s: float,
    ) -> list[str]:
        stale = list(roles)
        for _ in range(max(1, int(attempts))):
            now = time.time()
            stale = [r for r in roles if not self._role_is_fresh(r, baselines.get(r), max_age_s, now)]
            if not stale:
                return []
            time.sleep(retry_delay_s)
        return stale

    def assert_fresh(
        self,
        baselines: dict[str, float | None],
        *,
        max_age_s: float | None = None,
        attempts: int = 8,
        recover: bool = True,
    ) -> list[str]:
        """Ensure every required role advanced past its baseline (and is < max_age_s).

        Returns the roles that had to be recovered (empty == all fresh first try).
        Raises ``RuntimeError`` if a required role stays stale after recovery.
        Faithful port of FreshFrameThreeCameraHardwareRuntime._capture_fresh_primary_frames
        (deploy_pi05_camera_freshness.py:59-94).
        """
        retry_delay_s = max(0.05, float(self._cfg.start_retry_delay_s))
        required = [
            s.role
            for s in self._specs
            if not s.allow_missing and s.static_image_path is None
        ]
        stale = self._poll_fresh(required, baselines, max_age_s, attempts, retry_delay_s)
        if not stale:
            return []
        if not recover:
            raise RuntimeError("Stale camera frame(s) for role(s): " + ", ".join(stale))

        print(
            "[Cameras] No fresh frame from "
            f"{', '.join(stale)}; restarting the stale camera pipeline(s)."
        )
        with self._lock:
            for role in stale:
                self._latest.pop(role, None)
        recovered_ok = True
        for role in stale:
            pipe = self._pipelines.get(role)
            recovered_ok = (pipe is not None and pipe.recover()) and recovered_ok
        if not recovered_ok:
            raise RuntimeError("Camera recovery failed for stale role(s): " + ", ".join(stale))

        recovery_attempts = max(self._cfg.start_retries, 20)
        still = self._poll_fresh(
            stale, dict.fromkeys(stale, None), max_age_s, recovery_attempts, retry_delay_s
        )
        if still:
            raise RuntimeError(
                "Camera pipeline restarted but produced no fresh frame for: " + ", ".join(still)
            )
        print(f"[Cameras] Recovery succeeded for: {', '.join(stale)}")
        return stale

    # -- teardown -------------------------------------------------------------
    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        for pipe in self._pipelines.values():
            pipe.close()
        self._pipelines.clear()
        self._started = False
