"""Keyboard-driven episode lifecycle controller (SSH/no-X safe).

Faithfully extracted from ``SuccessKeyMonitor`` +  episode-lifecycle exceptions in
``deploy_pi05_haoyuan_spacemouse_record_mp4.py`` (lines 186-483) and the optional
``/tmp`` control-file feed from ``..._0619_async.py`` (lines 1055-1082).

Changes from source:
  * takes a :class:`openpi_rollout.config.ControlConfig` instead of loose kwargs;
  * the raw-terminal (termios/tty/select) listener is the PRIMARY path; the pynput
    backend is optional, behind ``control.enable_pynput``;
  * the control-file feed is owned by this class (its own poller thread), behind
    ``control.control_file``, instead of being polled from the rollout loop;
  * renamed ``SuccessKeyMonitor`` -> ``KeyboardEpisodeController``.

The controller ONLY latches success/failure Events and a mode-request string; it
never touches the robot. The control loop calls :meth:`check` to convert latches
into episode-lifecycle exceptions and :meth:`consume_mode_request` to pop teleop/
policy switches.
"""

from __future__ import annotations

import os
import pathlib
import select
import signal
import sys
import termios
import threading
import time
import tty
from typing import Any, Callable

from openpi_rollout.config import ControlConfig


# --------------------------------------------------------------------------- #
# Episode-lifecycle exceptions
# from deploy_pi05_haoyuan_spacemouse_record_mp4.py:186-199
# --------------------------------------------------------------------------- #
class EpisodeSuccessRequested(Exception):
    pass


class EpisodeFailureRequested(Exception):
    pass


class EpisodeSuccessHandled(Exception):
    pass


class TeleopModeRequested(Exception):
    pass


# --------------------------------------------------------------------------- #
# Keyboard episode controller
# from deploy_pi05_haoyuan_spacemouse_record_mp4.py:202-483 (SuccessKeyMonitor)
# + ..._0619_async.py:1055-1082 (_check_control_file)
# --------------------------------------------------------------------------- #
class KeyboardEpisodeController:
    """Non-blocking key listener that latches episode-lifecycle requests.

    Primary path is a raw-terminal (termios/tty/select) reader that works over
    SSH with no X server. An optional pynput global-hotkey backend and an optional
    ``/tmp`` control-file feed can be enabled via :class:`ControlConfig`.
    """

    def __init__(self, control_cfg: ControlConfig):
        self._cfg = control_cfg
        # Default keys from ControlConfig (success='r' failure='f' teleop='a' policy='s').
        self._key = (control_cfg.success_key or "r")[:1].lower()
        self._failure_key = (control_cfg.failure_key or "f")[:1].lower()
        self._teleop_key = (control_cfg.teleop_key or "a")[:1].lower()
        self._policy_key = (control_cfg.policy_key or "s")[:1].lower()
        self._enable_pynput = bool(control_cfg.enable_pynput)
        self._control_file = (
            pathlib.Path(control_cfg.control_file).expanduser()
            if control_cfg.control_file
            else None
        )

        self._requested = threading.Event()
        self._failure_requested = threading.Event()
        self._stop_event = threading.Event()
        self._mode_lock = threading.Lock()
        self._mode_request: str | None = None
        self._thread: threading.Thread | None = None
        self._control_file_thread: threading.Thread | None = None
        self._listener = None
        self._old_termios = None
        self._terminal_fd: int | None = None
        self._terminal_fd_owned = False
        self._terminal_source = ""
        self._old_signal_handlers: dict[int, Any] = {}
        self._mode_callback_lock = threading.Lock()
        self._mode_callback: Callable[[str], None] | None = None
        self._extra_key_lock = threading.Lock()
        self._extra_key_callbacks: dict[str, Callable[[str], None]] = {}

    # ---- callbacks / extra keys ------------------------------------------ #
    def set_mode_callback(self, callback: Callable[[str], None] | None) -> None:
        with self._mode_callback_lock:
            self._mode_callback = callback

    def register_extra_key(self, key: str, callback: Callable[[str], None]) -> str:
        """Register an additional single-character key handled on both listener paths.

        The callback runs on a listener thread; it must only set flags/queues that the
        control loop polls. Reserved success/failure/teleop/policy keys cannot be
        re-registered. Used e.g. for the optional pause key.
        """
        char = (key or "")[:1].lower()
        if not char:
            raise ValueError("extra control key must be a non-empty character")
        if char in {self._key, self._failure_key, self._teleop_key, self._policy_key}:
            raise ValueError(
                f"extra control key {char!r} collides with reserved "
                f"success/failure/teleop/policy keys "
                f"({self._key}/{self._failure_key}/{self._teleop_key}/{self._policy_key})"
            )
        with self._extra_key_lock:
            if char in self._extra_key_callbacks:
                raise ValueError(f"extra control key {char!r} is already registered")
            self._extra_key_callbacks[char] = callback
        return char

    def _dispatch_extra_key(self, char: str, source: str) -> bool:
        with self._extra_key_lock:
            callback = self._extra_key_callbacks.get(char)
        if callback is None:
            return False
        try:
            callback(source)
        except Exception as exc:
            print(f"[Client] Extra control key {char!r} callback failed: {exc}")
        return True

    # ---- terminal listener (PRIMARY) ------------------------------------- #
    def _start_terminal_listener(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        fd: int | None = None
        fd_owned = False
        source = "stdin"
        if sys.stdin.isatty():
            fd = sys.stdin.fileno()
        else:
            try:
                fd = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK)
                fd_owned = True
                source = "/dev/tty"
            except Exception:
                return False
        try:
            self._old_termios = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception:
            if fd_owned:
                try:
                    os.close(fd)
                except Exception:
                    pass
            return False
        self._terminal_fd = fd
        self._terminal_fd_owned = bool(fd_owned)
        self._terminal_source = source
        self._thread = threading.Thread(
            target=self._terminal_loop, name="keyboard-episode-controller", daemon=True
        )
        self._thread.start()
        return True

    def _terminal_loop(self) -> None:
        fd = self._terminal_fd
        if fd is None:
            return
        while not self._stop_event.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                char = os.read(fd, 1).decode("utf-8", errors="ignore").lower()
                if char == self._key:
                    self.request_success("terminal")
                elif char == self._failure_key:
                    self.request_failure("terminal")
                elif char == self._teleop_key:
                    self.request_mode("teleop", "terminal")
                elif char == self._policy_key:
                    self.request_mode("policy", "terminal")
                else:
                    self._dispatch_extra_key(char, "terminal")
            except Exception:
                time.sleep(0.1)

    # ---- optional pynput backend ----------------------------------------- #
    def _start_pynput_listener(self) -> bool:
        try:
            from pynput import keyboard  # lazy import

            def _on_press(key):
                char = getattr(key, "char", None)
                if isinstance(char, str):
                    char = char.lower()
                    if char == self._key:
                        self.request_success("keyboard")
                        return None
                    if char == self._failure_key:
                        self.request_failure("keyboard")
                        return None
                    if char == self._teleop_key:
                        self.request_mode("teleop", "keyboard")
                    elif char == self._policy_key:
                        self.request_mode("policy", "keyboard")
                    else:
                        self._dispatch_extra_key(char, "keyboard")
                return None

            self._listener = keyboard.Listener(on_press=_on_press)
            self._listener.start()
            return True
        except Exception as exc:
            print(f"[Client] pynput key listener unavailable ({exc}); using terminal only.")
            return False

    # ---- optional control-file feed -------------------------------------- #
    def _start_control_file_listener(self) -> None:
        if self._control_file is None:
            return
        try:
            self._control_file.unlink(missing_ok=True)
        except Exception:
            pass
        self._control_file_thread = threading.Thread(
            target=self._control_file_loop, name="keyboard-control-file", daemon=True
        )
        self._control_file_thread.start()

    def _control_file_loop(self) -> None:
        while not self._stop_event.is_set():
            self._check_control_file()
            time.sleep(0.1)

    def _check_control_file(self) -> None:
        # from ..._0619_async.py:1055-1082
        if self._control_file is None:
            return
        try:
            if not self._control_file.exists():
                return
            command = self._control_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
            try:
                self._control_file.unlink(missing_ok=True)
            except Exception:
                self._control_file.write_text("", encoding="utf-8")
        except Exception as exc:
            print(f"[Client] Control file read failed: {exc}")
            return
        if not command:
            return
        token = command.split()[0]
        source = f"control_file:{self._control_file}"
        if token in {"f", "fail", "failure"}:
            self.request_failure(source)
        elif token in {"s", "success"}:
            self.request_success(source)
        elif token in {"a", "teleop"}:
            self.request_mode("teleop", source)
        elif token in {"p", "policy"}:
            self.request_mode("policy", source)
        else:
            print(f"[Client] Ignoring unknown control file command {command!r}; use s/f/a/p.")

    # ---- signal listener (SIGUSR1=failure, SIGUSR2=success) -------------- #
    def _start_signal_listener(self) -> None:
        try:
            if signal.SIGUSR1 not in self._old_signal_handlers:
                self._old_signal_handlers[signal.SIGUSR1] = signal.getsignal(signal.SIGUSR1)
                signal.signal(signal.SIGUSR1, lambda signum, frame: self.request_failure("SIGUSR1"))
            if signal.SIGUSR2 not in self._old_signal_handlers:
                self._old_signal_handlers[signal.SIGUSR2] = signal.getsignal(signal.SIGUSR2)
                signal.signal(signal.SIGUSR2, lambda signum, frame: self.request_success("SIGUSR2"))
        except Exception as exc:
            print(f"[Client] Signal control listener unavailable: {exc}")

    # ---- lifecycle ------------------------------------------------------- #
    def start(self) -> None:
        self._start_signal_listener()
        self._start_control_file_listener()

        pynput_started = False
        if self._enable_pynput:
            pynput_started = self._start_pynput_listener()

        terminal_started = self._start_terminal_listener()
        if not terminal_started and not pynput_started:
            print("[Client] Control key listener disabled: stdin is not a TTY and pynput is off.")
            return

        backend = []
        if pynput_started:
            backend.append("pynput")
        if terminal_started:
            backend.append(f"terminal via {self._terminal_source}")
        print(
            "[Client] Control keys enabled: "
            f"`{self._teleop_key}`=teleop, `{self._policy_key}`=policy, "
            f"`{self._key}`=save success and reset, "
            f"`{self._failure_key}`=fail/discard and reset "
            f"[{', '.join(backend)}]; SIGUSR1=failure reset, SIGUSR2=success reset."
        )

    def stop(self) -> None:
        # Restore the terminal even if teardown of a listener throws (try/finally).
        self._stop_event.set()
        try:
            if self._listener is not None:
                try:
                    self._listener.stop()
                except Exception:
                    pass
                self._listener = None
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=1.0)
            if self._control_file_thread is not None and self._control_file_thread.is_alive():
                self._control_file_thread.join(timeout=1.0)
        finally:
            if self._old_termios is not None:
                try:
                    if self._terminal_fd is not None:
                        termios.tcsetattr(self._terminal_fd, termios.TCSADRAIN, self._old_termios)
                except Exception:
                    pass
                self._old_termios = None
            if self._terminal_fd_owned and self._terminal_fd is not None:
                try:
                    os.close(self._terminal_fd)
                except Exception:
                    pass
            self._terminal_fd = None
            self._terminal_fd_owned = False
            self._terminal_source = ""
            for signum, old_handler in list(self._old_signal_handlers.items()):
                try:
                    signal.signal(signum, old_handler)
                except Exception:
                    pass
            self._old_signal_handlers.clear()

    # ---- request latches ------------------------------------------------- #
    def request_success(self, source: str) -> None:
        if not self._requested.is_set():
            print(f"\n[Client] Success key `{self._key}` received from {source}.")
        self._requested.set()
        with self._mode_callback_lock:
            callback = self._mode_callback
        if callback is not None:
            try:
                callback("success")
            except Exception as exc:
                print(f"[Client] Success callback failed: {exc}")

    def request_failure(self, source: str) -> None:
        if not self._failure_requested.is_set():
            print(f"\n[Client] Failure key `{self._failure_key}` received from {source}.")
        self._failure_requested.set()
        with self._mode_callback_lock:
            callback = self._mode_callback
        if callback is not None:
            try:
                callback("failure")
            except Exception as exc:
                print(f"[Client] Failure callback failed: {exc}")

    def request_mode(self, mode: str, source: str) -> None:
        if mode not in {"teleop", "policy"}:
            return
        with self._mode_lock:
            self._mode_request = mode
        with self._mode_callback_lock:
            callback = self._mode_callback
        if callback is not None:
            try:
                callback(mode)
            except Exception as exc:
                print(f"[Client] Control mode callback failed: {exc}")
        print(f"\n[Client] Control mode `{mode}` requested from {source}.")

    def consume_mode_request(self) -> str | None:
        with self._mode_lock:
            mode = self._mode_request
            self._mode_request = None
        return mode

    # ---- polled by the control loop -------------------------------------- #
    def check(self) -> None:
        """Raise the pending lifecycle request, failure taking priority over success."""
        if self._failure_requested.is_set():
            raise EpisodeFailureRequested()
        if self._requested.is_set():
            raise EpisodeSuccessRequested()

    @property
    def requested(self) -> bool:
        return self._requested.is_set()

    @property
    def failure_requested(self) -> bool:
        return self._failure_requested.is_set()

    def clear_success_request(self) -> None:
        self._requested.clear()

    def clear_failure_request(self) -> None:
        self._failure_requested.clear()
