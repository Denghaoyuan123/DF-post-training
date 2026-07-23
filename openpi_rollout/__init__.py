"""openpi_rollout — clean, portable pi0.5 post-training rollout stack.

Two processes:
  * GPU policy server  -> ``openpi_rollout.server.serve``  (CFG positive-conditional, no RL_Token)
  * robot-client       -> ``openpi_rollout.client.rollout`` (async inference + SpaceMouse + keyboard + recording)

Configuration surface: :mod:`openpi_rollout.config` (load a host.yaml).
"""

from __future__ import annotations

from openpi_rollout.config import HostConfig, load_config

__all__ = ["HostConfig", "load_config"]
__version__ = "0.1.0"
