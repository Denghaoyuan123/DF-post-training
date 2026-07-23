#!/usr/bin/env python
"""Stepwise robot-host self-check for openpi_rollout.

READ-ONLY: never commands robot motion. Verifies each subsystem independently so a
migration/config problem can be pinpointed before a real rollout. Run:

    PYTHONPATH=. python scripts/selfcheck.py --config configs/host.yaml

Each step prints PASS/FAIL/SKIP; a FAIL explains what to fix. Exit code = number of failures.
"""

from __future__ import annotations

import argparse
import sys
import time

_OK, _FAIL, _SKIP = "PASS", "FAIL", "SKIP"


def _p(step: str, status: str, detail: str = "") -> bool:
    mark = {"PASS": "\033[32mPASS\033[0m", "FAIL": "\033[31mFAIL\033[0m", "SKIP": "\033[33mSKIP\033[0m"}.get(status, status)
    print(f"[{mark}] {step}" + (f" — {detail}" if detail else ""))
    return status == _FAIL


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="openpi_rollout robot-host self-check (read-only).")
    ap.add_argument("--config", default="configs/host.yaml")
    ap.add_argument("--skip-server", action="store_true", help="skip the policy-server inference probe")
    args = ap.parse_args(argv)

    failures = 0

    # 1) config -------------------------------------------------------------
    try:
        from openpi_rollout.config import apply_env_overrides, load_config, validate

        cfg = apply_env_overrides(load_config(args.config))
        warns = validate(cfg)
        failures += _p("config load", _OK, f"{args.config}")
        for w in warns:
            _p("config check", _FAIL, w)
            failures += 1
    except Exception as exc:  # noqa: BLE001
        return 1 + _p_and_count("config load", exc)

    # 2) system prereqs -----------------------------------------------------
    import shutil

    failures += _p("ffmpeg on PATH", _OK if shutil.which(cfg.recording.ffmpeg_bin) else _FAIL,
                   cfg.recording.ffmpeg_bin)
    failures += 0 if shutil.which(cfg.recording.ffmpeg_bin) else 1
    failures += _p("interactive TTY (keyboard control)", _OK if sys.stdin.isatty() else _FAIL,
                   "keyboard save/success/fail needs a real TTY" if not sys.stdin.isatty() else "")
    failures += 0 if sys.stdin.isatty() else 1

    # 3) cameras ------------------------------------------------------------
    try:
        from openpi_rollout.hardware.cameras import MultiCameraManager

        cams = MultiCameraManager(cfg.cameras.specs, cfg.cameras)
        cams.start(start_retries=cfg.cameras.start_retries,
                   retry_delay_s=cfg.cameras.start_retry_delay_s,
                   busy_hardware_reset=cfg.cameras.busy_hardware_reset)
        time.sleep(0.5)
        frames = cams.read_latest()
        for spec in cfg.cameras.specs:
            f = frames.get(spec.role)
            ok = f is not None and getattr(f, "rgb", None) is not None
            failures += _p(f"camera[{spec.role}] serial={spec.serial}", _OK if ok else _FAIL,
                           f"shape={getattr(getattr(f,'rgb',None),'shape',None)} age={getattr(f,'age_s',None):.3f}s" if ok else "no frame")
            failures += 0 if ok else 1
        cams.close()
    except Exception as exc:  # noqa: BLE001
        failures += _p_and_count("cameras", exc)

    # 4) robot (RTDE read-only: pose/wrench/gripper) ------------------------
    arm = None
    try:
        from openpi_rollout.hardware.arm import URArm

        arm = URArm(cfg.robot)
        pose = arm.get_actual_tcp_pose()
        wrench = arm.get_tcp_wrench()
        grip = arm.get_gripper_position_raw()
        state = arm.build_state()
        failures += _p(f"robot RTDE @ {cfg.robot.ip}", _OK, f"tcp={pose.round(3).tolist()}")
        failures += _p("TCP wrench read (13-D state dims 7..12)", _OK if wrench.shape == (6,) else _FAIL,
                       f"wrench={wrench.round(2).tolist()}")
        failures += _p("gripper read", _OK, f"raw={grip} max={arm.gripper.max_position}")
        failures += _p("13-D state build", _OK if state.shape == (13,) else _FAIL, f"state={state.round(3).tolist()}")
    except Exception as exc:  # noqa: BLE001
        failures += _p_and_count("robot RTDE", exc)

    # 5) spacemouse ---------------------------------------------------------
    if cfg.teleop.enabled:
        try:
            from openpi_rollout.teleop.spacemouse import SpaceMouseReader

            reader = SpaceMouseReader(cfg.teleop)
            reader.start(timeout_s=2.0)
            time.sleep(0.3)
            _p("SpaceMouse reader (spnav)", _OK, "move the device now to confirm axes ...")
            t0 = time.time()
            saw = False
            while time.time() - t0 < 3.0:
                import numpy as np

                if bool(np.any(np.abs(reader.motion()) > 0)) or reader.has_output():
                    saw = True
                    print("   motion:", reader.motion().round(3).tolist())
                    break
                time.sleep(0.05)
            _p("SpaceMouse motion seen", _OK if saw else _SKIP,
               "verify axis_transform signs vs robot base frame" if saw else "no motion in 3s (ok if untouched)")
            reader.stop()
        except Exception as exc:  # noqa: BLE001
            failures += _p_and_count("SpaceMouse", exc)
    else:
        _p("SpaceMouse", _SKIP, "teleop.enabled=false")

    # 6) policy server (one inference, no motion) ---------------------------
    if not args.skip_server:
        try:
            import numpy as np

            from openpi_rollout.client.inference import PolicyClient
            from openpi_rollout.hardware import state as state_mod

            client = PolicyClient(cfg.server)
            # minimal synthetic observation matching the request schema
            img = np.zeros((cfg.cameras.policy_image_hw[0], cfg.cameras.policy_image_hw[1], 3), np.uint8)
            st = np.zeros(13, np.float32)
            infer_input = {
                "observation/image": img,
                "observation/wrist_image": img,
                "observation/right_wrist_image": img,
                "observation/state": state_mod.state_for_policy(
                    st, gripper_open_is_one=cfg.robot.gripper_open_is_one,
                    gripper_open_norm=cfg.robot.gripper_open_norm),
                "prompt": cfg.task.prompt,
            }
            actions = client.infer(infer_input)
            n = np.asarray(actions).shape
            ok = len(n) == 2 and n[1] >= 7
            failures += _p(f"policy server {cfg.server.client_host}:{cfg.server.port}", _OK if ok else _FAIL,
                           f"action chunk shape={n} (expect [>={cfg.async_.chunk_size},>=7])")
            failures += 0 if ok else 1
        except Exception as exc:  # noqa: BLE001
            failures += _p_and_count("policy server", exc,
                                     hint="is serve.sh running and client_host/port correct?")
    else:
        _p("policy server", _SKIP, "--skip-server")

    if arm is not None:
        try:
            arm.close()
        except Exception:
            pass

    print(f"\n{'='*48}\nself-check complete: {failures} failure(s).")
    return failures


def _p_and_count(step: str, exc: Exception, hint: str = "") -> int:
    detail = f"{type(exc).__name__}: {exc}" + (f" ({hint})" if hint else "")
    _p(step, _FAIL, detail)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
