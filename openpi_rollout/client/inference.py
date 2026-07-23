"""Observation-request build + two-connection websocket policy inference.

Faithfully extracted from:
  * three-camera ``_build_infer_input`` — ``deploy_pi05_haoyuan_spacemouse_record_mp4_0608.py:2004-2048``
  * two-websocket client + ``_infer_actions`` — ``deploy_pi05_haoyuan.py:765-856``
  * ``_submit_inference`` / ``_collect_inference_result`` / ``_latency_skip_steps`` /
    ``_recompute_adaptive_prefetch_trigger`` — ``..._0619_async.py:1303-1429, 1000-1049``

Changes vs. source (per CONTRACTS §2/§11):
  * config comes from :class:`openpi_rollout.config.ServerConfig` / :class:`AsyncConfig`
    instead of ``RuntimeConfig`` / ``_Runtime.args``;
  * ``build_infer_input`` takes the already-canonicalized ``state_for_policy`` and a
    ``resize_fn`` (both produced by the caller via ``hardware/state.py``) rather than
    resizing / canonicalizing / recording inline — DROPPED the recorder append, the
    input-alignment validation, and the pending-record bookkeeping;
  * ``submit_inference`` takes the pre-built ``infer_input``/``state`` instead of
    capturing the observation itself (observation ownership stays in ``rollout.py``);
  * DROPPED every RL ``rl_token`` branch, metrics/print side-effects, and the
    ``lock_yaw_pitch_to_initial`` bookkeeping.
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any, Callable

import numpy as np

from ..config import AsyncConfig, ServerConfig
from .action_buffer import (
    LATENCY_SKIP_SAFETY_STEPS,
    _ReadyInference,
    _SubmittedInference,
)

# Policy image keys are fixed by the a1_0708 three-camera contract (CONTRACTS §2).
POLICY_IMAGE_KEYS = {
    "external_image": "observation/image",
    "hand_image": "observation/wrist_image",
    "right_wrist_image": "observation/right_wrist_image",
}


def build_infer_input(
    obs: dict[str, Any],
    state_for_policy: np.ndarray,
    prompt: str,
    resize_fn: Callable[[np.ndarray], np.ndarray],
) -> dict[str, Any]:
    """Build the websocket request dict from an in-process observation.

    ``state_for_policy`` is the rotvec-canonicalized / gripper-binarized state produced
    by ``hardware/state.py``; ``resize_fn`` resizes an RGB frame to the policy image
    shape (480x640). Returns the exact request per CONTRACTS §2.
    """
    # from ..._0608.py:2004-2018 (recorder / validation side-effects dropped)
    return {
        "observation/image": resize_fn(obs["external_image"]),
        "observation/wrist_image": resize_fn(obs["hand_image"]),
        "observation/right_wrist_image": resize_fn(obs["right_wrist_image"]),
        "observation/state": np.asarray(state_for_policy, dtype=np.float32),
        "prompt": prompt,
    }


class PolicyClient:
    """Owns two websocket policy connections (main + prefetch).

    The prefetch connection lets an async prefetch ``infer`` overlap a sync ``infer``
    without serializing behind it on the same socket.
    """

    # from deploy_pi05_haoyuan.py:765-856
    def __init__(self, server_cfg: ServerConfig):
        self._server_cfg = server_cfg
        try:
            from openpi_client import websocket_client_policy
        except ImportError as exc:  # pragma: no cover - depends on the openpi env
            raise RuntimeError(
                "openpi_client is unavailable. Run this from /home/pine/openpi with `uv run`."
            ) from exc

        host = server_cfg.client_host
        port = int(server_cfg.port)
        self._client = websocket_client_policy.WebsocketClientPolicy(host, port)
        self._prefetch_client = websocket_client_policy.WebsocketClientPolicy(host, port)
        print(f"[Client] Connected to policy server at {host}:{port} (main + prefetch).")

    def infer(self, infer_input: dict[str, Any], use_prefetch: bool = False) -> np.ndarray:
        """Run one inference; returns ``actions`` as ``np.ndarray[N, >=7]``."""
        # from deploy_pi05_haoyuan.py:850-856
        client = self._prefetch_client if use_prefetch else self._client
        action = client.infer(infer_input)
        actions = np.asarray(action["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] < 7:
            raise RuntimeError(f"Unexpected action tensor shape from server: {actions.shape}")
        return actions


class InferenceScheduler:
    """Async submit/collect around a :class:`PolicyClient` with adaptive prefetch timing.

    Wraps a single-worker executor so a ``sync``/``async`` inference future can be kicked
    off and later collected without blocking the RTDE execution loop. Owns the inference
    duration EMA that adapts the prefetch trigger (``trigger_remaining``) and the
    latency-skip step count.
    """

    # from ..._0619_async.py:882-1049, 1303-1429
    def __init__(
        self,
        client: PolicyClient,
        cfg: AsyncConfig,
        *,
        executor: concurrent.futures.Executor | None = None,
        apply_latency_skip: bool = True,
    ):
        self._client = client
        self._cfg = cfg
        self._executor = executor or concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._owns_executor = executor is None
        self._apply_latency_skip = bool(apply_latency_skip)

        self._trigger_minimum_remaining = max(0, int(cfg.inference_trigger_remaining))
        self._trigger_remaining = int(self._trigger_minimum_remaining)
        self._adaptive_trigger = bool(cfg.adaptive_inference_trigger)
        self._prefetch_safety_steps = max(1, int(cfg.async_prefetch_safety_steps))
        self._prefetch_batch_granularity = max(1, int(cfg.control_batch_size))
        self._max_action_execute_horizon = max(1, int(cfg.max_action_execute_horizon))
        self._chunk_exec_start_index = max(0, int(cfg.chunk_exec_start_step_1based) - 1)
        self._inference_duration_ema_s = float(cfg.inference_duration_estimate_s)
        self._recompute_adaptive_prefetch_trigger(log_change=False)

    @property
    def trigger_remaining(self) -> int:
        return int(self._trigger_remaining)

    @property
    def inference_duration_ema_s(self) -> float:
        return float(self._inference_duration_ema_s)

    def close(self) -> None:
        if self._owns_executor:
            self._executor.shutdown(wait=False)

    def _recompute_adaptive_prefetch_trigger(
        self,
        *,
        inference_duration_s: float | None = None,
        log_change: bool,
    ) -> None:
        # from ..._0619_async.py:1000-1049 (metric/log emission dropped)
        if inference_duration_s is not None and np.isfinite(float(inference_duration_s)):
            duration = max(0.0, float(inference_duration_s))
            self._inference_duration_ema_s = 0.8 * float(self._inference_duration_ema_s) + 0.2 * duration
        previous = int(self._trigger_remaining)
        if self._adaptive_trigger:
            interval_s = max(float(self._cfg.action_interval_s), 1e-6)
            inference_steps = max(1, int(np.ceil(float(self._inference_duration_ema_s) / interval_s)))
            required = (
                max(inference_steps, int(self._prefetch_batch_granularity))
                + int(self._prefetch_safety_steps)
            )
            max_buffered_steps = max(
                1, int(self._max_action_execute_horizon) - int(self._chunk_exec_start_index)
            )
            max_trigger = max(1, max_buffered_steps - 1)
            self._trigger_remaining = min(
                max_trigger, max(int(self._trigger_minimum_remaining), int(required))
            )
        else:
            self._trigger_remaining = int(self._trigger_minimum_remaining)
        if log_change and previous != int(self._trigger_remaining):
            print(
                "[Client] Adaptive prefetch trigger:",
                f"{previous} -> {self._trigger_remaining} remaining,",
                f"inference_ema={self._inference_duration_ema_s:.4f}s.",
            )

    def _latency_skip_steps(self, total_latency_s: float, use_latency_skip: bool) -> int:
        # from ..._0619_async.py:1378-1382
        if not use_latency_skip or not self._apply_latency_skip:
            return 0
        interval_s = max(float(self._cfg.action_interval_s), 1e-6)
        return max(0, int(total_latency_s / interval_s) + LATENCY_SKIP_SAFETY_STEPS)

    def submit_inference(
        self,
        infer_input: dict[str, Any],
        state: np.ndarray,
        *,
        inference_step: int,
        infer_mode: str,
        use_latency_skip: bool,
        trigger_remaining: int,
        action_counter: int,
        observation_wall_timestamp_unix_s: float | None = None,
        observation_camera_age_s: dict[str, float] | None = None,
    ) -> _SubmittedInference:
        """Kick off one inference on the executor; returns the pending handle."""
        # from ..._0619_async.py:1303-1376 (observation capture moved to caller)
        started_at = time.monotonic()
        obs_wall_ts = (
            float(observation_wall_timestamp_unix_s)
            if observation_wall_timestamp_unix_s is not None
            else time.time()
        )
        camera_ages = {
            str(key): max(0.0, float(value))
            for key, value in (observation_camera_age_s or {}).items()
            if isinstance(value, (int, float)) and np.isfinite(float(value))
        }

        def _infer_job() -> dict[str, Any]:
            infer_started_at = time.monotonic()
            actions = self._client.infer(infer_input, use_prefetch=(infer_mode != "sync"))
            return {
                "actions": np.asarray(actions, dtype=np.float32),
                "duration_s": time.monotonic() - infer_started_at,
                "completed_at_monotonic": time.monotonic(),
            }

        future = self._executor.submit(_infer_job)
        return _SubmittedInference(
            future=future,
            inference_step=int(inference_step),
            infer_mode=str(infer_mode),
            use_latency_skip=bool(use_latency_skip),
            trigger_remaining=int(trigger_remaining),
            started_at_monotonic=float(started_at),
            input_state=np.asarray(state, dtype=np.float32).copy(),
            action_counter_at_submit=int(action_counter),
            observation_wall_timestamp_unix_s=float(obs_wall_ts),
            observation_camera_age_s=camera_ages,
        )

    def collect_inference_result(
        self,
        submitted: _SubmittedInference,
        *,
        wait_for_result_s: float = 0.0,
    ) -> _ReadyInference:
        """Collect a completed inference future and fold in adaptive/latency timing.

        The future must already be done; ``wait_for_result_s`` is informational only
        (the caller is responsible for having waited).
        """
        # from ..._0619_async.py:1384-1429 (metric emission dropped)
        payload = submitted.future.result(timeout=0)
        actions = np.asarray(payload["actions"], dtype=np.float32)
        infer_duration_s = float(payload.get("duration_s", float("nan")))
        inference_service_duration_s = (
            float(payload.get("completed_at_monotonic", time.monotonic()))
            - float(submitted.started_at_monotonic)
        )
        self._recompute_adaptive_prefetch_trigger(
            inference_duration_s=inference_service_duration_s,
            log_change=True,
        )
        total_latency_s = time.monotonic() - submitted.started_at_monotonic
        latency_skip_steps = self._latency_skip_steps(total_latency_s, submitted.use_latency_skip)
        return _ReadyInference(
            actions=actions,
            inference_step=int(submitted.inference_step),
            infer_mode=str(submitted.infer_mode),
            inference_duration_s=float(infer_duration_s),
            total_latency_s=float(total_latency_s),
            latency_skip_steps=int(latency_skip_steps),
            trigger_remaining=int(submitted.trigger_remaining),
            input_state=np.asarray(submitted.input_state, dtype=np.float32).copy(),
            action_counter_at_submit=int(submitted.action_counter_at_submit),
            observation_wall_timestamp_unix_s=float(submitted.observation_wall_timestamp_unix_s),
            observation_camera_age_s=dict(submitted.observation_camera_age_s or {}),
            latency_estimate_steps=int(latency_skip_steps),
        )
