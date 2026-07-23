# openpi_rollout — Build Contracts (single source of truth for implementation)

Every module is built against these fixed contracts. **Faithfully extract** the
working logic from the source files/line-ranges below — copy the real math/control,
only change (a) config passed via `openpi_rollout.config.HostConfig` instead of argparse
Namespace / `_Runtime.args` globals, (b) drop RL_Token / online-RL / forceMode
branches, (c) rename classes. **Do not invent robot control from scratch.**

Package root: `/home/pine/openpi/openpi_rollout/` ; import root: `openpi_rollout` ; py3.10 ;
single robot-client process (no pickle-stdio helper, no `--hardware-helper`).

## 1. Observation dict (what `HardwareRuntime.get_observation()` returns, in-process)
```python
{
  "hand_image":        np.uint8[H,W,3],   # RGB (already bgr->rgb converted)
  "external_image":    np.uint8[H,W,3],   # RGB
  "right_wrist_image": np.uint8[H,W,3],   # RGB (may be a static image)
  "state":             np.float32[13],    # see §3
  "hand_timestamp": float, "external_timestamp": float, "right_wrist_timestamp": float,
  "observation_camera_age_s": {role: float},
  "robot_sample": {...},                  # raw tcp_pose/gripper_raw/wrench used to build state
}
```

## 2. Policy request / response (`inference.py` <-> server over websocket)
Request dict sent to `openpi_client.websocket_client_policy.WebsocketClientPolicy.infer`:
```python
{
  "observation/image":            resize_rgb_for_policy(external)  -> uint8[480,640,3],
  "observation/wrist_image":      resize_rgb_for_policy(hand)      -> uint8[480,640,3],
  "observation/right_wrist_image":resize_rgb_for_policy(right_wrist)-> uint8[480,640,3],
  "observation/state":            state13 (rotvec canonicalized, gripper binarized for policy),
  "prompt":                       task.prompt,
}
```
Response: `actions` -> `np.ndarray[N, >=7]`, `N == chunk_size (>=50)`.
Action decode per step: `a[:6]` = absolute TCP base-frame pose (xyz + **rotvec**),
`a[6]` = gripper norm. Two websocket connections (sync + prefetch) so async prefetch
never serializes behind a sync call.

## 3. 13-D proprio state (`hardware/state.py`)
`STATE_LABELS = [x,y,z, rx,ry,rz, gripper, fx,fy,fz, tx,ty,tz]`
Build: `getActualTCPPose()[6]` ++ `gripper_raw/max_position` ++ `getActualTCPForce()[6]`.
For the **policy input** only: canonicalize rotvec (`state[3:6]`) against
`REFERENCE_POLICY_ROTVEC` (branch-cut) and **binarize** gripper (`state[6]`) at threshold.
Recorded state keeps the raw continuous values. **Wrench dims 7..12 must stay** (model
input contract) — dropping force *control* must NOT drop the wrench *read*; keep
`zeroFtSensor` at startup (config `robot.zero_ft_sensor`).

## 4. Gripper convention
a1_0708 uses **high == closed** (`gripper_open_is_one=False`). Executed gripper is
clamped `>= robot.gripper_open_norm (0.40)`. Robotiq raw is 0..255; command with capped
speed/force (`gripper_speed_percent`, `gripper_force_percent`).

## 5. Action buffer window (`client/action_buffer.py`)
From a chunk pick executable window `[start_index .. exec_end_index]`,
`horizon = min(n, async.max_action_execute_horizon)`, apply rotvec continuization +
smoothing + latency-skip pose-rebase, emit per-policy-step `_BufferedAction`
(merge_step=1). Startup fast-forward (skip stationary near-reset chunks) behind
`async.startup_fast_forward`.

## 6. Velocity-continuous execution (`hardware/arm.py`)
`execute_action_trajectory(tcp_poses, gripper_norms, step_indices, *, step_interval_s,
preview_tcp_poses)` builds a Hermite spline through `start_pose + targets + preview`,
carries boundary velocity across RPCs (discard if age > 0.25 s or pose/rot gaps exceed
thresholds), servoLs at `robot.rtde_control_frequency_hz`, commands gripper per waypoint.
KEEP; drop all `forceMode`/`_send_force_mode_target`/hybrid-switch code.

## 7. Intervention contract (`teleop/intervention.py`)
Full **takeover** (not residual): `wants_control()` polled every RTDE step by the servo
loop; on trigger halt policy motion, `speedL` teleop from SpaceMouse axes until idle
`release_grace_s`, then hand back. Return ONE `InterventionResult(interrupted, actual_tcp_pose,
actual_gripper_raw, teleop_trace, reason)` — replaces the 4 exceptions
(SpaceMouseTakeoverRequested / PolicyTeleopInterruptRequested / SpaceMouseInterventionComplete
/ FarXTransitionComplete). After takeover: cancel in-flight inference, clear policy tail,
wait `post_release_observation_delay_s`, re-observe.

## 8. Episode recorder protocol (`recording/recorder.py`)
```python
class EpisodeRecorder(Protocol):
    def append_observation(self, obs, state) -> None
    def append_action(self, action, result) -> None
    def mark_success(self) -> None
    def finalize(self, *, success: bool, status: str = "stopped") -> pathlib.Path
    def discard(self, *, status: str = "failure") -> pathlib.Path   # MUST truly delete files
```
`LeRobotEpisodeRecorder` (default, parquet+mp4, discard=write-nothing) and
`RawPolicyEpisodeRecorder` (steps.jsonl + npy + 3 mp4; **fix discard() to delete**, unlike
the current `finalize(success=False)` that keeps files). A `recorder_factory()` mints a
fresh recorder per episode.

## 9. Keyboard lifecycle (`control/keyboard.py`)
`KeyboardEpisodeController` — termios/tty/select terminal listener (primary; SSH/no-X safe).
Keys default `success='r' failure='f' teleop='a' policy='s'`. `check()` raises
`EpisodeFailureRequested` (priority) / `EpisodeSuccessRequested`; `consume_mode_request()`
pops teleop/policy. Optional pynput backend + control-file feed behind config flags.

## 10. Source extraction map (READ these; cite file:line in code comments)
| target module | extract from | lines |
|---|---|---|
| server/serve.py | (done by orchestrator) deploy_pt_adapt.py + cfg_policy.py | — |
| hardware/arm.py | deploy_pi05_haoyuan.py (URArmRuntime) + ..._0708_velocity_continuous.py (OptimizedNoTricksSpaceMouseURArmRuntime._stream_servo_trajectory, _boundary_velocity_from_memory, zeroFtSensor) | haoyuan 1374-1832; 0708 327-738 |
| hardware/gripper.py | deploy_pi05_haoyuan.py RobotiqSocketGripperClient | 1330-1372 |
| hardware/cameras.py | pine_data/webapp/record_multi_camera_npy_web.py CameraRecorder + _0608 NoTricksThreeCameraHardwareRuntime + _0708 sampler ring + deploy_pi05_camera_freshness.py | webapp 338-467,1240-1443,1590-1810; 0608 655-856,1112-1417; 0708 738-985; freshness 1-136 |
| hardware/state.py | _0608 _state_for_policy + STATE_LABELS + rotvec math in haoyuan | 0608 206-257; haoyuan 1374-1600 |
| hardware/runtime.py | _0708 OptimizedThreeCameraHardwareRuntime.get_observation/execute_action_trajectory (in-process, drop Bridge/helper) | 0708 738-1069 |
| teleop/spacemouse.py | ..._spacemouse_record_mp4.py SpaceMouseInput + SpaceMouseRuntimeConfig | 1442-1602 |
| teleop/intervention.py | same file SpaceMouseInterventionURArmRuntime background monitor + _run_spacemouse_takeover | 1605-1723, 2176-2290 |
| recording/ffmpeg_writer.py | same file _FFmpegRawVideoWriter | 486-581 |
| recording/recorder.py (LeRobot) | same file LeRobotEpisodeRecorder | 1064-1438 |
| recording/recorder.py (Raw) | ..._0619_async.py RawPolicyEpisodeRecorder | 321-756 |
| control/keyboard.py | same file SuccessKeyMonitor + episode exceptions | 186-483 |
| client/action_buffer.py | ..._0619_async.py dataclasses + _install_ready_inference | 759-828, 1782-2033 |
| client/inference.py | ..._0619_async.py _submit_inference/_collect_inference_result + haoyuan _infer_actions/_build_infer_input + _0608 _build_infer_input | async 1303-1429; haoyuan 765-856; 0608 2004-2048 |
| client/rollout.py | ..._0619_async.py _run_online_control + _0708 _execute_action_buffer_slice + lifecycle glue (drop RL) | async 2439-2817; 0708 1206-1906; mp4 3627-3879 |
| client/safety_filter.py | deploy_pt_model_new.py _pt_filter_action_sequence (pure position) | 387-582 |

## 11. Excise everywhere (do NOT port)
RL_Token / `rlt_openpi` / `_RLTokenCFGPolicy` / `--rl-token-*`; online-RL residual actor /
TD3+BC / wandb / `--online-rl-*`; `forceMode`/`_send_force_mode_target`/hybrid motion↔force
switch / `deploy_pi05_haoyuan_spacemouse_record_mp4_0708_force_control.py` and `..._switch.py`;
`_install_pt_adapt` monkeypatching / `residual0619._Runtime.args` global / class reassignment;
DataFoundry recorder; high-rate action logging; pickle-over-stdio helper + `--hardware-helper`
+ file-based teleop-interrupt (single-process now).
