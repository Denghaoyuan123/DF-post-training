"""Rollout client — the outer state machine that ties everything together.

Orchestrates: async chunked inference (``client.inference`` / ``client.action_buffer``)
<-> velocity-continuous execution (``hardware.runtime``/``arm``) <-> SpaceMouse full
takeover (``teleop.intervention``, wired inside the runtime) <-> keyboard-labelled
episode save/success/fail (``control.keyboard`` + ``recording``).

Single robot-client process. The policy runs on a separate GPU server reached over the
websocket ``PolicyClient``.

Loop faithfully follows deploy_pi05_haoyuan_spacemouse_record_mp4_0619_async.py
:_run_online_control (2439-2817) and the 0708 micro-batch slice executor
(:_execute_action_buffer_slice 1626-1906), minus RL/force/monkeypatch.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from openpi_rollout.client.action_buffer import (
    StartupFastForward,
    _AsyncActionBuffer,
    _ReadyInference,
    install_ready_inference,
)
from openpi_rollout.client.inference import InferenceScheduler, PolicyClient, build_infer_input
from openpi_rollout.client.safety_filter import MotionSafetyFilter
from openpi_rollout.config import HostConfig, apply_env_overrides, load_config, validate
from openpi_rollout.control.keyboard import (
    EpisodeFailureRequested,
    EpisodeSuccessRequested,
    KeyboardEpisodeController,
)
from openpi_rollout.hardware import state as state_mod
from openpi_rollout.hardware.cameras import resize_rgb_for_policy
from openpi_rollout.hardware.runtime import HardwareRuntime
from openpi_rollout.recording.recorder import make_recorder_factory


class RolloutClient:
    """Async pi0.5 rollout with SpaceMouse takeover and keyboard-labelled recording."""

    def __init__(self, config: HostConfig, *, runtime: HardwareRuntime | None = None):
        self._config = config
        self._runtime = runtime if runtime is not None else HardwareRuntime(config)

        self._policy = PolicyClient(config.server)
        self._scheduler = InferenceScheduler(self._policy, config.async_)
        self._keyboard = KeyboardEpisodeController(config.control)
        self._recorder_factory = make_recorder_factory(config)
        self._safety_filter = MotionSafetyFilter(config.safety_filter)
        self._startup_ff = StartupFastForward(enabled=config.async_.startup_fast_forward)

        self._recorder: Any = None
        # rotvec continuity anchor (branch-cut reference for the next chunk).
        self._last_executed_rotvec: np.ndarray | None = None
        self._last_executed_policy_action: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def setup(self) -> None:
        problems = validate(self._config)
        for p in problems:
            print(f"[config] WARNING: {p}")
        self._runtime.start()
        self._keyboard.start()
        if self._config.control.reset_on_success or self._config.async_.startup_fast_forward:
            print("[Rollout] Moving to home before first inference ...")
            self._runtime.move_home(close_gripper=False)
            time.sleep(self._config.robot.reset_before_first_inference_wait_s)
        self._start_new_episode()

    def close(self) -> None:
        try:
            if self._recorder is not None and not getattr(self._recorder, "finalized", False):
                # Save whatever is open with the operator's last intent (default: stopped/failure).
                self._recorder.finalize(success=bool(self._keyboard.requested), status="shutdown")
        finally:
            self._keyboard.stop()
            self._scheduler.close()
            self._runtime.close()

    def _start_new_episode(self) -> None:
        self._recorder = self._recorder_factory()
        self._safety_filter.reset()
        self._startup_ff.reset()
        self._last_executed_rotvec = None
        self._last_executed_policy_action = None

    # ------------------------------------------------------------------ #
    # Observation / inference helpers
    # ------------------------------------------------------------------ #
    def _build_infer_input(self, obs: dict[str, Any]) -> dict[str, Any]:
        state13 = np.asarray(obs["state"], dtype=np.float32)
        policy_state = state_mod.state_for_policy(
            state13,
            gripper_open_is_one=self._config.robot.gripper_open_is_one,
            gripper_open_norm=self._config.robot.gripper_open_norm,
        )
        return build_infer_input(
            obs,
            state_for_policy=policy_state,
            prompt=self._config.task.prompt,
            resize_fn=resize_rgb_for_policy,
        )

    def _submit(self, *, inference_step: int, infer_mode: str, action_counter: int):
        obs = self._runtime.get_observation()
        infer_input = self._build_infer_input(obs)
        # record the observation half of the step
        if self._recorder is not None:
            self._recorder.append_observation(obs, np.asarray(obs["state"], dtype=np.float32))
        return self._scheduler.submit_inference(
            infer_input,
            np.asarray(obs["state"], dtype=np.float32),
            inference_step=inference_step,
            infer_mode=infer_mode,
            use_latency_skip=(infer_mode != "sync"),
            trigger_remaining=self._scheduler.trigger_remaining if infer_mode != "sync" else 0,
            action_counter=action_counter,
            observation_wall_timestamp_unix_s=obs.get("observation_wall_timestamp_unix_s"),
            observation_camera_age_s=obs.get("observation_camera_age_s"),
        )

    def _install(self, ready: _ReadyInference, *, chunk_seq: int) -> _AsyncActionBuffer:
        buffer = install_ready_inference(
            ready,
            chunk_seq=chunk_seq,
            cfg=self._config.async_,
            last_executed_rotvec=self._last_executed_rotvec,
            last_executed_policy_action=self._last_executed_policy_action,
        )
        self._startup_ff.apply(buffer, ready=ready, home_tcp_pose=self._config.robot.home_tcp_pose)
        return buffer

    # ------------------------------------------------------------------ #
    # Micro-batch slice execution — from _0708:1626-1906 (RL/force stripped)
    # ------------------------------------------------------------------ #
    def _batch_count(self, buffer: _AsyncActionBuffer, *, submitted_active: bool) -> int:
        cfg = self._config.async_
        remaining = buffer.remaining_substeps
        count = min(int(cfg.control_batch_size), remaining)
        if submitted_active:
            # keep a reserve so the in-flight prefetch has overlap to land on
            count = min(count, max(1, remaining - int(cfg.async_prefetch_safety_steps)))
        return max(1, count)

    def _execute_slice(self, buffer: _AsyncActionBuffer, *, submitted_active: bool) -> dict[str, Any]:
        start = int(buffer.index)
        count = self._batch_count(buffer, submitted_active=submitted_active)
        entries = buffer.entries[start : start + count]
        if not entries:
            return {"completed": 0, "intervention": False}

        actions = np.stack([np.asarray(e.action[:7], dtype=np.float64) for e in entries], axis=0)
        # gripper polarity contract: clamp executed gripper to >= open_norm (a1_0708 high=closed).
        actions[:, 6] = np.maximum(actions[:, 6], self._config.robot.gripper_open_norm)

        # optional pure-position safety clamp (default off)
        if self._config.safety_filter.enabled:
            anchor = (
                np.asarray(self._last_executed_policy_action[:6], dtype=np.float64)
                if self._last_executed_policy_action is not None
                else self._runtime.arm.get_actual_tcp_pose()
            )
            filtered, _ = self._safety_filter.filter_action_sequence(actions, anchor_pose=anchor)
            actions = filtered

        # preview horizon (planned, not executed) for velocity continuity
        preview = []
        for pe in buffer.entries[start + count : start + count + self._config.async_.trajectory_preview_actions]:
            preview.append(np.asarray(pe.action[:6], dtype=np.float64))
        preview_tcp_poses = np.stack(preview, axis=0) if preview else None

        step_indices = np.asarray([e.step_idx for e in entries], dtype=np.int64)
        payload = self._runtime.execute_action_trajectory(
            actions[:, :6],
            actions[:, 6],
            step_indices,
            step_interval_s=float(self._config.async_.action_interval_s),
            preview_tcp_poses=preview_tcp_poses,
            check_target_reached=False,
        )

        results = list(payload.get("step_results", []))
        completed = min(len(entries), len(results))
        for order in range(completed):
            entry = entries[order]
            step_result = results[order]
            executed = np.asarray(actions[order, :7], dtype=np.float32)
            if self._recorder is not None:
                obs_step = step_result.get("rollout_observation")
                if obs_step is not None and "state" in obs_step:
                    self._recorder.append_observation(obs_step, np.asarray(obs_step["state"], dtype=np.float32))
                self._recorder.append_action(executed, step_result)
            # advance rotvec continuity anchors from the executed policy action
            self._last_executed_policy_action = np.asarray(entry.policy_action[:7], dtype=np.float64)
            self._last_executed_rotvec = np.asarray(entry.policy_action[3:6], dtype=np.float64)

        buffer.index = start + completed
        intervention = bool(payload.get("spacemouse_interrupted") or payload.get("interrupted"))
        if intervention:
            # returning to policy from the actual robot pose after teleop
            actual = payload.get("actual_tcp_pose")
            if actual is not None:
                self._last_executed_rotvec = np.asarray(actual, dtype=np.float64)[3:6]
                self._last_executed_policy_action = None
        return {"completed": completed, "intervention": intervention}

    # ------------------------------------------------------------------ #
    # Episode lifecycle handlers
    # ------------------------------------------------------------------ #
    def _handle_success(self) -> None:
        print("[Rollout] SUCCESS -> saving episode.")
        self._recorder.mark_success()
        path = self._recorder.finalize(success=True, status="success")
        print(f"[Rollout] saved: {path}")
        self._keyboard.clear_success_request()
        if self._config.control.reset_on_success:
            self._runtime.move_home(close_gripper=False)
            time.sleep(self._config.robot.reset_before_first_inference_wait_s)
        self._start_new_episode()

    def _handle_failure(self) -> None:
        print("[Rollout] FAILURE -> discarding episode.")
        self._runtime.open_gripper()
        path = self._recorder.discard(status="failure")
        print(f"[Rollout] discarded: {path}")
        self._keyboard.clear_failure_request()
        if self._config.control.reset_on_failure:
            self._runtime.move_home(close_gripper=False)
            time.sleep(self._config.robot.reset_before_first_inference_wait_s)
        self._start_new_episode()

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run_online_control(self) -> None:
        cfg = self._config.async_
        n_iterations = int(self._config.task.n_iterations)
        action_counter = 0
        inference_step = 0
        chunk_seq = 0
        submitted = None
        ready: _ReadyInference | None = None
        buffer: _AsyncActionBuffer | None = None
        pending_reobserve = False

        intervention = getattr(self._runtime, "intervention", None)

        while action_counter < n_iterations:
            # --- keyboard: save / discard / mode ---
            try:
                self._keyboard.check()
            except EpisodeSuccessRequested:
                self._cancel(submitted)
                submitted = ready = buffer = None
                self._handle_success()
                pending_reobserve = True
                continue
            except EpisodeFailureRequested:
                self._cancel(submitted)
                submitted = ready = buffer = None
                self._handle_failure()
                pending_reobserve = True
                continue

            mode = self._keyboard.consume_mode_request()
            if mode == "teleop":
                self._cancel(submitted)
                submitted = ready = buffer = None
                self._switch_to_teleop()
                pending_reobserve = True
                continue

            # --- pre-observation background intervention (human nudged while idle) ---
            if buffer is None and intervention is not None:
                consume = getattr(intervention, "consume_background_intervention", None)
                if callable(consume):
                    result = consume()
                    if result is not None and getattr(result, "interrupted", False):
                        actual = getattr(result, "actual_tcp_pose", None)
                        if actual is not None:
                            self._last_executed_rotvec = np.asarray(actual, dtype=np.float64)[3:6]
                        self._last_executed_policy_action = None
                        pending_reobserve = True
                        continue

            # --- collect finished async inference ---
            if submitted is not None and submitted.future.done():
                try:
                    ready = self._scheduler.collect_inference_result(submitted, wait_for_result_s=0.0)
                except Exception as exc:  # noqa: BLE001
                    print(f"[Rollout] async inference failed ({exc}); will resync.")
                    ready = None
                finally:
                    submitted = None

            # --- install ready at a policy-step boundary (replace current buffer) ---
            if ready is not None and buffer is not None and buffer.at_policy_step_boundary:
                buffer = self._install(ready, chunk_seq=chunk_seq)
                ready = None
                chunk_seq += 1

            # --- need a fresh buffer: install ready or do a sync bootstrap ---
            if buffer is None or buffer.remaining <= 0:
                buffer = None
                if ready is not None:
                    buffer = self._install(ready, chunk_seq=chunk_seq)
                    ready = None
                    chunk_seq += 1
                else:
                    if pending_reobserve:
                        time.sleep(self._config.teleop.post_release_observation_delay_s)
                        pending_reobserve = False
                    print(f"\n--- Inference step {inference_step} (sync bootstrap) ---")
                    submitted = self._submit(
                        inference_step=inference_step, infer_mode="sync", action_counter=action_counter
                    )
                    inference_step += 1
                    ready = self._await(submitted)
                    submitted = None
                    if ready is None:
                        continue
                    buffer = self._install(ready, chunk_seq=chunk_seq)
                    ready = None
                    chunk_seq += 1

            # --- prefetch trigger: overlap next inference with current execution ---
            if (
                buffer is not None
                and buffer.remaining <= self._scheduler.trigger_remaining
                and buffer.at_policy_step_boundary
                and submitted is None
                and ready is None
                and action_counter < n_iterations - 1
            ):
                print(f"[Rollout] prefetch inference ({buffer.remaining} buffered remaining).")
                submitted = self._submit(
                    inference_step=inference_step, infer_mode="async", action_counter=action_counter
                )
                inference_step += 1

            # --- reserve wait: don't underrun the overlap reserve ---
            if (
                buffer is not None
                and submitted is not None
                and buffer.remaining <= cfg.async_prefetch_safety_steps
                and buffer.at_policy_step_boundary
            ):
                ready = self._await(submitted)
                submitted = None
                if ready is not None:
                    continue

            if buffer is None or buffer.remaining <= 0:
                continue

            # --- execute one micro-batch slice ---
            slice_result = self._execute_slice(buffer, submitted_active=submitted is not None)
            action_counter += int(slice_result["completed"])
            if slice_result["intervention"]:
                self._cancel(submitted)
                submitted = ready = buffer = None
                pending_reobserve = True

    # ------------------------------------------------------------------ #
    def _switch_to_teleop(self) -> None:
        """Explicit 'a'-key full teleop until the operator presses the policy key ('s')."""
        print("[Rollout] TELEOP mode: drive with the SpaceMouse; press the policy key to resume.")
        intervention = getattr(self._runtime, "intervention", None)
        if intervention is None:
            return
        run_takeover = getattr(intervention, "run_takeover", None)
        if callable(run_takeover):
            run_takeover("keyboard_teleop")

    def _await(self, submitted) -> _ReadyInference | None:
        if submitted is None:
            return None
        while not submitted.future.done():
            # allow save/discard/teleop keys to interrupt a blocking sync inference
            try:
                self._keyboard.check()
            except (EpisodeSuccessRequested, EpisodeFailureRequested):
                self._cancel(submitted)
                raise
            time.sleep(0.005)
        try:
            return self._scheduler.collect_inference_result(submitted, wait_for_result_s=0.0)
        except Exception as exc:  # noqa: BLE001
            print(f"[Rollout] sync inference failed ({exc}).")
            return None

    @staticmethod
    def _cancel(submitted) -> None:
        if submitted is not None:
            try:
                submitted.future.cancel()
            except Exception:  # noqa: BLE001
                pass

    def run(self) -> int:
        self.setup()
        try:
            self.run_online_control()
        except KeyboardInterrupt:
            print("\n[Rollout] interrupted by user.")
        except (EpisodeSuccessRequested, EpisodeFailureRequested):
            # a save/discard raised out of a blocking await during shutdown
            pass
        finally:
            self.close()
        return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openpi_rollout.client.rollout",
        description="Robot-client rollout: async inference + SpaceMouse intervention + keyboard recording.",
    )
    parser.add_argument("--config", default=None, help="host.yaml (defaults used if omitted)")
    parser.add_argument("--prompt", default=None, help="override task.prompt")
    parser.add_argument("--dry-run", action="store_true", help="reset + one observation + one inference, no rollout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    config = apply_env_overrides(load_config(args.config))
    if args.prompt:
        import dataclasses

        config = dataclasses.replace(config, task=dataclasses.replace(config.task, prompt=args.prompt))

    client = RolloutClient(config)
    if args.dry_run:
        client._runtime.start()
        try:
            obs = client._runtime.get_observation()
            print("[dry-run] observation keys:", sorted(obs))
            print("[dry-run] state (13-D):", np.asarray(obs["state"], dtype=np.float32))
            infer_input = client._build_infer_input(obs)
            actions = client._policy.infer(infer_input)
            print("[dry-run] action chunk shape:", np.asarray(actions).shape)
        finally:
            client._runtime.close()
            client._scheduler.close()
        return 0
    return client.run()


if __name__ == "__main__":
    raise SystemExit(main())
