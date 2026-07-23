"""Thin SpaceMouse reader thread for full-takeover teleop intervention.

Faithfully extracted from
``deploy_pi05_haoyuan_spacemouse_record_mp4.py`` (``SpaceMouseInput`` +
``SpaceMouseRuntimeConfig`` + ``_tx_zup_spnav``), lines 1442-1602, with the
following contract-mandated changes:

* Config comes from :class:`openpi_rollout.config.TeleopConfig` instead of the
  argparse-derived ``SpaceMouseRuntimeConfig`` (§2a of CONTRACTS).
* The hard-coded ``_tx_zup_spnav`` matrix is replaced by ``cfg.axis_transform``.
* A backend seam is introduced (``spnav`` default, ``pyspacemouse`` reserved) so
  the polling primitive can be swapped without touching the reader.
* ``has_output()`` DEBOUNCES held gripper buttons: a button that stays pressed
  past a hold-timeout stops asserting output, so a physically stuck button can
  no longer force a permanent takeover (CONTRACTS risk note in §7 / teleop task).

The reader owns a daemon thread; it never touches the robot. All robot control
lives in :mod:`openpi_rollout.teleop.intervention`.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from openpi_rollout.config import TeleopConfig

# A held gripper button only asserts has_output() for this long after its most
# recent press edge; beyond it the button is treated as "stuck" and ignored for
# takeover-arming purposes (buttons() still reports the raw state, so the
# intervention loop can keep driving the gripper while it is genuinely held).
DEFAULT_BUTTON_HOLD_TIMEOUT_S = 1.0


# --------------------------------------------------------------------------- #
# Backend seam                                                                 #
# --------------------------------------------------------------------------- #
class _SpnavBackend:
    """spnav polling backend.

    ``poll()`` returns a normalized event so the reader is backend-agnostic:
      ``("motion", translation3, rotation3)`` | ``("button", bnum, press)`` | ``None``.
    Heavy SDK import is lazy (inside :meth:`open`) so importing this module never
    requires ``spnav`` to be installed.
    """

    name = "spnav"

    def __init__(self) -> None:
        self._SpnavButtonEvent = None
        self._SpnavMotionEvent = None
        self._spnav_close = None
        self._spnav_poll_event = None
        self._spnav_open = None

    def open(self) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1523-1535
        try:
            from spnav import (
                SpnavButtonEvent,
                SpnavMotionEvent,
                spnav_close,
                spnav_open,
                spnav_poll_event,
            )
        except ImportError as exc:  # pragma: no cover - hardware dependency
            raise RuntimeError(
                "Cannot import spnav for SpaceMouse intervention. "
                "Install python-spnav in the hardware environment or disable teleop."
            ) from exc
        self._SpnavButtonEvent = SpnavButtonEvent
        self._SpnavMotionEvent = SpnavMotionEvent
        self._spnav_close = spnav_close
        self._spnav_poll_event = spnav_poll_event
        self._spnav_open = spnav_open
        self._spnav_open()

    def poll(self):
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1584-1592
        event = self._spnav_poll_event()
        if isinstance(event, self._SpnavMotionEvent):
            return ("motion", event.translation, event.rotation)
        if isinstance(event, self._SpnavButtonEvent):
            return ("button", int(event.bnum), bool(event.press))
        return None

    def close(self) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1598-1602
        if self._spnav_close is not None:
            try:
                self._spnav_close()
            except Exception:
                pass


def _make_backend(backend: str):
    backend = (backend or "spnav").lower()
    if backend == "spnav":
        return _SpnavBackend()
    if backend == "pyspacemouse":  # reserved seam; not yet implemented
        raise NotImplementedError(
            "teleop.backend='pyspacemouse' is a reserved seam; only 'spnav' is "
            "implemented. Add a _PySpaceMouseBackend with the same open/poll/close "
            "contract to enable it."
        )
    raise ValueError(f"Unknown teleop backend {backend!r} (expected 'spnav' or 'pyspacemouse').")


# --------------------------------------------------------------------------- #
# Reader                                                                        #
# --------------------------------------------------------------------------- #
class SpaceMouseReader:
    """Background thread that maintains the latest SpaceMouse motion/buttons.

    Public API (polled by :class:`openpi_rollout.teleop.intervention.InterventionController`):

    * :meth:`start` / :meth:`stop`
    * :meth:`motion` -> ``np.float32[6]`` (xyz m/s, rpy rad/s, robot base frame)
    * :meth:`buttons` -> ``dict[int, bool]``
    * :meth:`has_output` -> ``bool`` (motion or a *fresh* gripper-button press)
    """

    def __init__(self, cfg: TeleopConfig, *, button_hold_timeout_s: float = DEFAULT_BUTTON_HOLD_TIMEOUT_S):
        self._cfg = cfg
        # cfg.axis_transform replaces the hard-coded _tx_zup_spnav (out = [-z, x, y]).
        self._axis_transform = np.asarray(cfg.axis_transform, dtype=np.float32)
        if self._axis_transform.shape != (3, 3):
            raise ValueError(f"teleop.axis_transform must be 3x3, got {self._axis_transform.shape}.")
        self._max_value = float(max(1.0, cfg.max_value))
        self._deadzone = float(max(0.0, cfg.deadzone))
        self._stale_timeout_s = float(max(0.01, cfg.stale_timeout_s))
        self._poll_hz = float(max(20.0, cfg.poll_hz))
        self._button_hold_timeout_s = float(max(0.0, button_hold_timeout_s))

        self._backend = _make_backend(cfg.backend)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._startup_error: BaseException | None = None

        self._lock = threading.Lock()
        self._translation = np.zeros(3, dtype=np.float32)
        self._rotation = np.zeros(3, dtype=np.float32)
        self._button_state: dict[int, bool] = {}
        self._button_press_monotonic: dict[int, float] = {}
        self._last_motion_event_monotonic = 0.0

    # -- lifecycle -------------------------------------------------------- #
    def start(self, timeout_s: float = 2.0) -> None:
        """Open the device and start polling; block until ready or fail loudly."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="spacemouse-reader", daemon=True)
        self._thread.start()
        if not self._ready_event.wait(timeout=timeout_s):
            raise RuntimeError("Timed out while opening SpaceMouse.")
        if self._startup_error is not None:
            raise RuntimeError(f"Failed to open SpaceMouse: {self._startup_error}") from self._startup_error

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    # -- polling accessors ------------------------------------------------ #
    def _raw_state(self) -> np.ndarray:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1549-1555
        with self._lock:
            state = np.concatenate([self._translation, self._rotation]).astype(np.float32, copy=True)
            last_motion = float(self._last_motion_event_monotonic)
        if time.monotonic() - last_motion > self._stale_timeout_s:
            return np.zeros(6, dtype=np.float32)
        return state / np.float32(self._max_value)

    def motion(self) -> np.ndarray:
        """Deadzoned, axis-remapped, scaled 6-DoF command (xyz m/s + rpy rad/s)."""
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1557-1566
        state = self._raw_state()
        transformed = np.zeros_like(state)
        transformed[:3] = self._axis_transform @ state[:3]
        transformed[3:] = self._axis_transform @ state[3:]
        transformed[np.abs(transformed) < self._deadzone] = 0.0
        transformed[:3] *= np.float32(self._cfg.translation_scale)
        transformed[3:] *= np.float32(self._cfg.rotation_scale)
        return transformed

    def buttons(self) -> dict[int, bool]:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1568-1570
        with self._lock:
            return dict(self._button_state)

    def _fresh_gripper_button_pressed(self) -> bool:
        """True iff a gripper button (0/1) is pressed AND its press is not stale.

        Debounces a stuck button: after ``button_hold_timeout_s`` past the last
        press edge a still-pressed button no longer asserts output, so it cannot
        latch a permanent takeover.
        """
        now = time.monotonic()
        with self._lock:
            for bnum in (0, 1):
                if not self._button_state.get(bnum, False):
                    continue
                if self._button_hold_timeout_s <= 0.0:
                    return True
                pressed_at = self._button_press_monotonic.get(bnum, 0.0)
                if now - pressed_at < self._button_hold_timeout_s:
                    return True
        return False

    def has_output(self) -> bool:
        """Motion active, or a fresh gripper-button press (debounced)."""
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1572-1577 (debounce added)
        motion_active = bool(np.any(np.abs(self.motion()) > 0.0))
        if motion_active:
            return True
        if not self._cfg.gripper_buttons:
            return False
        return self._fresh_gripper_button_pressed()

    # -- thread body ------------------------------------------------------ #
    def _run(self) -> None:
        # from deploy_pi05_haoyuan_spacemouse_record_mp4.py:1579-1602
        try:
            self._backend.open()
            self._ready_event.set()
            poll_period = 1.0 / self._poll_hz
            while not self._stop_event.is_set():
                event = self._backend.poll()
                if event is None:
                    time.sleep(poll_period)
                    continue
                kind = event[0]
                if kind == "motion":
                    _, translation, rotation = event
                    with self._lock:
                        self._translation = np.asarray(translation, dtype=np.float32)
                        self._rotation = np.asarray(rotation, dtype=np.float32)
                        self._last_motion_event_monotonic = time.monotonic()
                elif kind == "button":
                    _, bnum, press = event
                    with self._lock:
                        prev = self._button_state.get(bnum, False)
                        self._button_state[bnum] = press
                        if press and not prev:
                            self._button_press_monotonic[bnum] = time.monotonic()
        except BaseException as exc:  # surfaced by start()
            self._startup_error = exc
            self._ready_event.set()
        finally:
            self._backend.close()
