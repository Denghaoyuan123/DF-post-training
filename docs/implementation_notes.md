# openpi_rollout — Implementation & Validation Record

Status as built (2026-07-23). This package is the clean, RL-free / force-control-free
reduction of the `deploy_pt_adapt.py` framework. Design: [`../ROLLOUT_CLEAN_DESIGN.md`](../ROLLOUT_CLEAN_DESIGN.md).
Module contracts: [`CONTRACTS.md`](CONTRACTS.md).

## What was built
~6.8k lines of new code across ~20 modules (+ 2 vendored drivers copied into `vendor/`).
Two processes: GPU policy server (`server/serve.py`) + single robot-client
(`client/rollout.py`, py3.10, hardware + inference + teleop + recording in one process).

## Validation performed (in `~/pine_data/data_record_env`, py3.10)
- **Compiles**: whole package `py_compile` clean.
- **Imports**: all 15 client-side modules import in the target env (numpy/opencv/
  pyrealsense2/ur_rtde/spnav present); every symbol `rollout.py` wires against resolves.
- **Functional (synthetic data)**: state math (13-D build, rotvec round-trip, canonicalize,
  gripper binarize), action-buffer window selection `[2..9]`, safety-filter clamping,
  recorder factory.
- **Runtime wiring (stubbed arm/cameras/teleop)**: `get_observation()` emits §1 keys,
  `mark_policy_active` gate `[True,False]`, per-step `rollout_observation` attached,
  interrupt→takeover fires, background-drain guard prevents any `speedL`/`servoL` overlap.

## Adversarial review (7 invariant verifiers vs original source) — outcome
| Invariant | Result |
|---|---|
| Velocity-continuous Hermite boundary-velocity carry | ✅ faithful (constants/formulas byte-identical) |
| Wrench-in-state + `zeroFtSensor` preserved; no forceMode leaked | ✅ faithful |
| `discard()` truly deletes (RawPolicy `rmtree`); 13-D state kept | ✅ fixed vs original bug |
| CFG positive-conditional serve, no RL_Token | ✅ faithful |
| SpaceMouse takeover handshake (double-drive race) | ⚠️ **found + fixed** → re-verified YES |
| Gripper threshold/polarity for a1_0708 | ⚠️ **found + fixed** → re-verified YES |
| Cameras↔runtime interface (obs keys / ctor / matching) | ⚠️ **found + fixed** → re-verified YES |

### Fixes applied (all independently re-verified RESOLVED)
1. **Gripper**: `gripper_open_norm` 0.40→**0.60** (open *position* norm = 1−aperture); ram
   threshold 0.80, executed clamp ≥0.60 (matches `_task_gripper_policy`). **cpu task needs 0.40.**
2. **Intervention double-drive race**: runtime asserts `mark_policy_active(True)…finally(False)`
   around the arm call so the monitor only *latches* during servoing; drains any live
   background takeover *before* servoing; fixed the `InterventionController(reader, arm, cfg)`
   constructor + `stop()`; reader started/stopped with the controller.
3. **Cameras**: `MultiCameraManager(specs, cfg)`; obs mapped to `{role}_image`/`{role}_timestamp`;
   added `match_step_snapshots` (per-step recording + real camera ages).

## NEEDS REAL-HARDWARE VALIDATION (cannot be tested off-robot)
Do these on the robot before trusting a run — start with `--dry-run`:
1. **RTDE / servoL timing** — confirm 100 Hz servo streaming + velocity continuity is smooth
   on the real arm+network (tune `control_batch_size` / `inference_trigger_remaining` to
   measured inference latency so the buffer never underruns).
2. **SpaceMouse axis signs** — verify `teleop.axis_transform` maps device→base frame correctly
   (wrong signs invert motion). Test teleop takeover before any policy run.
3. **Camera serials → roles** — pin `cameras.specs[*].serial` per role; a swap feeds the wrong
   image to the wrong policy key. Confirm freshness (`max_frame_age_s`) with the real USB setup.
4. **Gripper polarity on hardware** — confirm high=closed grasps correctly with `gripper_open_norm=0.60`.
5. **Reset motion** — `move_home` does speedStop→blind lift +0.17 m→moveJ home; re-tune
   lift/home for this cell's clearance (collision risk if ported verbatim).
6. **LeRobot append across episodes** — save 2–3 episodes and confirm the dataset indexes
   correctly; confirm `discard()` removes the raw episode dir.
7. **spacenavd + RealSense udev + a real TTY** must be present (keyboard save needs a TTY).

## Known limitations / deferred (by design)
- No automatic per-preset gripper derivation: switching `task.preset` to `cpu` needs a manual
  `gripper_open_norm: 0.40` edit (documented in config).
- `pyproject.toml` pins are indicative; install hardware SDK wheels matching your librealsense /
  UR PolyScope versions (see `~/pine_data/data_record_env` for a known-good combo).
- Server env (`jax[cuda12]`, `openpi`) is the existing openpi uv workspace; `serve.sh` runs it there.
