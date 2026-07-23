"""Clean pi0.5 post-training policy server.

Loads the post-training checkpoint through the RECAP classifier-free-guidance
stack (``CFGPolicy`` at guidance 1.0 == positive-conditional sampling) and serves
chunked action inference over the openpi msgpack/websocket protocol.

This is the RL_Token-free reduction of ``deploy_pt_adapt.py serve``:
  * NO ``_RLTokenCFGPolicy`` / ``rlt_openpi`` / torch z_rl encoder
  * NO ``online_rlt`` metadata contract
  * a plain ``pt_adapt`` sampling-mode contract is kept so the client can preflight
    that the server really samples ``positive_conditional`` (not a raw-prompt server).

Run:
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    uv run python -m openpi_rollout.server.serve --checkpoint-dir <CKPT> --port 8001

Or programmatically via :func:`serve_policy_server`.
"""

from __future__ import annotations

import argparse
import logging
import os
import pathlib

GUIDANCE_POSITIVE_SUFFIX = "\nAdvantage: positive"


def serve_policy_server(
    checkpoint_dir: str | pathlib.Path,
    *,
    policy_config: str = "pine_foundry_rl_a1_0708",
    host: str = "0.0.0.0",
    port: int = 8001,
    guidance_scale: float = 1.0,
    default_prompt: str | None = None,
    xla_mem_fraction: float = 0.9,
) -> int:
    """Serve the post-training checkpoint over websocket (pure CFG, no RL_Token)."""

    # Set BEFORE importing jax. Explicit env still wins.
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(xla_mem_fraction))

    logging.basicConfig(level=logging.INFO, force=True)

    import jax.numpy as jnp

    import openpi.models.model as _model
    from openpi.policies import cfg_policy as _cfg_policy
    from openpi.serving import websocket_policy_server
    from openpi.shared import normalize as _normalize
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import config as _config

    checkpoint_dir = pathlib.Path(checkpoint_dir).expanduser().resolve()
    if not (checkpoint_dir / "params").is_dir():
        raise ValueError(
            f"--checkpoint-dir must be a JAX/OpenPI checkpoint containing params/: {checkpoint_dir}"
        )

    train_config = _config.get_config(policy_config)

    # --- norm_stats with the serve_policy_w_cfg.py flat-layout fallback --------
    # create_trained_cfg_policy would call load_norm_stats itself, but it lacks the
    # flat-layout fallback that this checkpoint family relies on, so resolve here.
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    norm_stats = None
    if data_config.asset_id is not None:
        try:
            norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)
        except FileNotFoundError:
            pass
    if norm_stats is None:
        norm_stats = _normalize.load(checkpoint_dir / "assets")

    logging.info("Loading model from %s ...", checkpoint_dir)
    # create_trained_cfg_policy does: model.load(restore_params) + swap
    # TokenizePrompt -> TokenizePromptWithPositiveGuidance + build CFGPolicy.
    policy = _cfg_policy.create_trained_cfg_policy(
        train_config,
        checkpoint_dir,
        guidance_scale=guidance_scale,
        default_prompt=default_prompt,
        norm_stats=norm_stats,
    )
    # Force the bf16 param dtype path if a future openpi default changes it.
    _ = jnp  # (kept: some openpi builds require jax imported before serving)

    # Lightweight server->client sampling contract (no online_rlt / RL fields).
    metadata = dict(policy.metadata or {})
    metadata["pt_adapt"] = {
        "sampling": policy.sampling_mode,
        "guidance_scale": float(guidance_scale),
        "prompt_suffix": GUIDANCE_POSITIVE_SUFFIX,
        "policy_config": str(policy_config),
        "entrypoint": str(pathlib.Path(__file__).resolve()),
    }
    policy.metadata = metadata

    if policy.sampling_mode != "positive_conditional":
        logging.warning(
            "guidance_scale=%.3f -> sampling mode %r (expected 'positive_conditional' at 1.0). "
            "This changes the post-trained checkpoint's behaviour; evaluation only.",
            float(guidance_scale),
            policy.sampling_mode,
        )

    logging.info(
        "openpi_rollout server: checkpoint=%s config=%s sampling=%s guidance=%.3f",
        checkpoint_dir,
        policy_config,
        policy.sampling_mode,
        float(guidance_scale),
    )

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=host,
        port=int(port),
        metadata=policy.metadata,
    )
    server.serve_forever()
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openpi_rollout.server.serve",
        description="Clean pi0.5 post-training CFG policy server (no RL_Token).",
    )
    parser.add_argument("--checkpoint-dir", default="/home/pine/post_training/force_all_45000on199999")
    parser.add_argument("--policy-config", default="pine_foundry_rl_a1_0708")
    parser.add_argument("--host", default="0.0.0.0", help="server bind address")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--default-prompt", default=None)
    parser.add_argument("--xla-mem-fraction", type=float, default=0.9)
    parser.add_argument(
        "--config",
        default=None,
        help="optional host.yaml; --checkpoint-dir/--port/etc. override its [server] section",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    checkpoint_dir = args.checkpoint_dir
    policy_config = args.policy_config
    host = args.host
    port = args.port
    guidance_scale = args.guidance_scale
    default_prompt = args.default_prompt
    xla_mem_fraction = args.xla_mem_fraction

    if args.config:
        from openpi_rollout.config import load_config

        cfg = load_config(args.config).server
        # YAML provides defaults; explicit CLI flags (non-default) win via argparse defaults.
        checkpoint_dir = args.checkpoint_dir or cfg.checkpoint_dir
        policy_config = args.policy_config or cfg.policy_config

    return serve_policy_server(
        checkpoint_dir,
        policy_config=policy_config,
        host=host,
        port=port,
        guidance_scale=guidance_scale,
        default_prompt=default_prompt,
        xla_mem_fraction=xla_mem_fraction,
    )


if __name__ == "__main__":
    raise SystemExit(main())
