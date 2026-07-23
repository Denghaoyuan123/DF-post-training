"""Raw-frame -> mp4 writer that pipes into an ``ffmpeg`` subprocess.

Faithfully extracted from
``deploy_pi05_haoyuan_spacemouse_record_mp4.py:486-581`` (``_FFmpegRawVideoWriter``).
Only change vs. the source: the ffmpeg binary is a constructor parameter
(``ffmpeg_bin``) instead of being hard-read from ``FFMPEG_BIN``/``ffmpeg``, and the
error message is generalized (no DataFoundry reference).
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess

import numpy as np


class FFmpegRawVideoWriter:
    """Stream raw frames to an mp4 via a long-lived ``ffmpeg`` process.

    ``write(frame)`` pushes one frame; ``close()`` flushes and waits (raising on a
    non-zero exit); ``abort()`` kills the process and discards the partial file.
    """

    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:486-536
    def __init__(
        self,
        *,
        output_path: pathlib.Path,
        width: int,
        height: int,
        fps: int,
        input_pixel_format: str,
        codec: str,
        output_pixel_format: str,
        output_args: list[str] | None = None,
        ffmpeg_bin: str = "ffmpeg",
    ):
        # Resolve the binary: honor an explicit path, else look it up on PATH.
        # FFMPEG_BIN stays supported as an env override for quick host migration.
        candidate = os.getenv("FFMPEG_BIN", ffmpeg_bin)
        resolved = shutil.which(candidate) or (candidate if os.path.isfile(candidate) else None)
        if resolved is None:
            raise RuntimeError(f"ffmpeg is required for episode video recording (not found: {candidate!r}).")
        self.output_path = pathlib.Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.input_pixel_format = input_pixel_format
        self.frame_count = 0
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            resolved,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            input_pixel_format,
            "-s:v",
            f"{self.width}x{self.height}",
            "-r",
            str(int(fps)),
            "-i",
            "-",
            "-an",
            "-c:v",
            codec,
            "-pix_fmt",
            output_pixel_format,
            *(output_args or []),
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:538-553
    def write(self, frame: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"ffmpeg writer is closed: {self.output_path}")
        arr = np.ascontiguousarray(frame)
        expected_shape = (
            (self.height, self.width, 3) if self.input_pixel_format == "rgb24" else (self.height, self.width)
        )
        if arr.shape != expected_shape:
            raise ValueError(f"Expected frame shape {expected_shape}, got {arr.shape} for {self.output_path}")
        if self.input_pixel_format == "rgb24" and arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        if self.input_pixel_format == "gray16le" and arr.dtype != np.uint16:
            arr = arr.astype(np.uint16)
        try:
            self._proc.stdin.write(arr.tobytes())
            self.frame_count += 1
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"ffmpeg write failed for {self.output_path}: {exc}") from exc

    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:555-569
    def close(self) -> None:
        if self._proc is None:
            return
        stderr_text = ""
        return_code = 0
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.close()
            if self._proc.stderr is not None:
                stderr_text = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            return_code = self._proc.wait()
        finally:
            self._proc = None
        if return_code != 0:
            raise RuntimeError(f"ffmpeg failed for {self.output_path}: {stderr_text or return_code}")

    # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:571-580
    def abort(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.kill()
            self._proc.wait(timeout=2)
        except Exception:
            pass
        finally:
            self._proc = None
