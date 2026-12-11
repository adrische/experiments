"""Stand-alone evaluator: load a selected PPO checkpoint and evaluate on MountainCarContinuous-v0."""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import base64
import json
import zipfile
from pathlib import Path
from typing import Callable, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Canonical held-out target evaluation grid (v0 = 0.0), used only to report final performance
# after a checkpoint has been selected via validation.
EVAL_X0 = np.linspace(-0.6, -0.4, 100, dtype=np.float64)


class _MultiScaleStepActor(nn.Module):
    """Parallel multi-scale Tanh Layer-1 banks + smooth Tanh combiner."""

    def __init__(self, in_dim: int, action_dim: int, scales=(1.0, 5.0, 25.0), branch_dim: int = 32, head_dim: int = 64):
        super().__init__()
        self.scales = tuple(float(s) for s in scales)
        self.branch_dim = int(branch_dim)
        self.branches = nn.ModuleList([nn.Linear(in_dim, self.branch_dim) for _ in self.scales])
        self.head_fc = nn.Linear(len(self.scales) * self.branch_dim, int(head_dim))
        self.action_net = nn.Linear(int(head_dim), action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.cat([torch.tanh(g * br(x)) for g, br in zip(self.scales, self.branches)], dim=-1)
        return self.action_net(torch.tanh(self.head_fc(h1)))


_ACT_MAP: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU}


class MultiScaleStepPolicy(ActorCriticPolicy):
    """Minimal policy class required by PPO.load for the saved best checkpoint."""

    def __init__(self, *args, scales=(1.0, 5.0, 25.0), branch_dim=32, head_dim=64, vf_dims=(128, 128), vf_act="silu", dist_type="gaussian", df_init=4.0, **kwargs):
        self.scales = tuple(float(s) for s in scales)
        self.branch_dim = int(branch_dim)
        self.head_dim = int(head_dim)
        self.vf_dims = tuple(vf_dims)
        self.vf_act = str(vf_act)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule) -> None:
        in_dim = self.features_dim
        action_dim = int(np.prod(self.action_space.shape))
        self.actor_module = _MultiScaleStepActor(in_dim, action_dim, self.scales, self.branch_dim, self.head_dim)
        act_cls = _ACT_MAP[self.vf_act]
        layers, d = [], in_dim
        for h in self.vf_dims:
            layers += [nn.Linear(d, h), act_cls()]
            d = h
        self.critic_net = nn.Sequential(*layers)
        self.value_net = nn.Linear(d, 1)
        self.log_std = nn.Parameter(torch.ones(action_dim) * self.log_std_init, requires_grad=True)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        feats = self.extract_features(obs)
        dist = self.action_dist.proba_distribution(self.actor_module(feats), self.log_std)
        actions = dist.get_actions(deterministic=deterministic)
        return actions.reshape((-1, *self.action_space.shape)), self.value_net(self.critic_net(feats)), dist.log_prob(actions)

    def get_distribution(self, obs):
        feats = self.extract_features(obs, self.pi_features_extractor)
        return self.action_dist.proba_distribution(self.actor_module(feats), self.log_std)

    def predict_values(self, obs) -> torch.Tensor:
        return self.value_net(self.critic_net(self.extract_features(obs, self.vf_features_extractor)))


class SplitMlpPolicy(ActorCriticPolicy):
    """Minimal policy class required by PPO.load for split-activation MLP checkpoints."""

    def __init__(self, *args, pi_dims=(64, 64), pi_act="tanh", vf_dims=(128, 128), vf_act="silu", **kwargs):
        self.pi_dims = tuple(int(d) for d in pi_dims)
        self.pi_act = str(pi_act)
        self.vf_dims = tuple(int(d) for d in vf_dims)
        self.vf_act = str(vf_act)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule) -> None:
        in_dim = self.features_dim
        action_dim = int(np.prod(self.action_space.shape))
        pi_act_cls = _ACT_MAP[self.pi_act]
        pi_layers, d = [], in_dim
        for h in self.pi_dims:
            pi_layers += [nn.Linear(d, h), pi_act_cls()]
            d = h
        self.actor_net = nn.Sequential(*pi_layers)
        self.action_net = nn.Linear(d, action_dim)
        vf_act_cls = _ACT_MAP[self.vf_act]
        vf_layers, d = [], in_dim
        for h in self.vf_dims:
            vf_layers += [nn.Linear(d, h), vf_act_cls()]
            d = h
        self.critic_net = nn.Sequential(*vf_layers)
        self.value_net = nn.Linear(d, 1)
        self.log_std = nn.Parameter(torch.ones(action_dim) * self.log_std_init, requires_grad=True)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _actor_mean(self, feats: torch.Tensor) -> torch.Tensor:
        return self.action_net(self.actor_net(feats))

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        feats = self.extract_features(obs)
        dist = self.action_dist.proba_distribution(self._actor_mean(feats), self.log_std)
        actions = dist.get_actions(deterministic=deterministic)
        return actions.reshape((-1, *self.action_space.shape)), self.value_net(self.critic_net(feats)), dist.log_prob(actions)

    def get_distribution(self, obs):
        feats = self.extract_features(obs, self.pi_features_extractor)
        return self.action_dist.proba_distribution(self._actor_mean(feats), self.log_std)

    def predict_values(self, obs) -> torch.Tensor:
        return self.value_net(self.critic_net(self.extract_features(obs, self.vf_features_extractor)))


def normalize_obs(obs: np.ndarray) -> np.ndarray:
    return np.array([(float(obs[0]) + 0.3) / 0.9, float(obs[1]) / 0.07], dtype=np.float32)


def _read_sibling_config(model_path: Path) -> Optional[dict]:
    cfg_path = model_path.parent / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text())
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _inspect_zip_policy(model_path: Path) -> str:
    """Infer policy family ('multiscale', 'split_mlp', or 'mlp') from checkpoint metadata."""
    with zipfile.ZipFile(model_path, "r") as zf:
        if "data" in zf.namelist():
            data = json.loads(zf.read("data").decode("utf-8"))
            pk = data.get("policy_kwargs")
            if isinstance(pk, dict):
                if any(k in pk for k in ("scales", "branch_dim", "head_dim")):
                    return "multiscale"
                if "pi_dims" in pk or "pi_act" in pk:
                    return "split_mlp"

            pc = data.get("policy_class")
            if isinstance(pc, dict) and isinstance(pc.get(":serialized:"), str):
                try:
                    raw = base64.b64decode(pc[":serialized:"])
                except (ValueError, TypeError):
                    raw = b""
                if b"MultiScaleStepPolicy" in raw:
                    return "multiscale"
                if b"SplitMlpPolicy" in raw:
                    return "split_mlp"
                if b"ActorCriticPolicy" in raw:
                    return "mlp"
            pc_str = str(pc)
            if "MultiScaleStepPolicy" in pc_str:
                return "multiscale"
            if "SplitMlpPolicy" in pc_str:
                return "split_mlp"
            if "ActorCriticPolicy" in pc_str:
                return "mlp"

    cfg = _read_sibling_config(model_path)
    if cfg is not None:
        if cfg.get("policy") == "multiscale":
            return "multiscale"
        if cfg.get("policy") == "mlp":
            return "split_mlp" if cfg.get("pi_act") != cfg.get("vf_act") else "mlp"
    return "mlp"


def resolve_vecnorm_path(
    model_path: Path,
    norm_mode: str = "auto",
    vecnorm_arg: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve optional VecNormalize stats file without silently falling back to static scaling."""
    if norm_mode not in ("auto", "static", "vecnorm"):
        raise ValueError(f"Unsupported norm_mode: {norm_mode!r}")
    if norm_mode == "static":
        if vecnorm_arg is not None:
            raise ValueError("--vecnorm cannot be specified together with --norm-mode static")
        return None
    if vecnorm_arg is not None:
        if not vecnorm_arg.is_file():
            raise FileNotFoundError(f"VecNormalize stats file not found: {vecnorm_arg}")
        return vecnorm_arg

    cfg = _read_sibling_config(model_path)
    if norm_mode == "auto" and cfg is not None and cfg.get("norm_mode") == "static":
        return None

    candidates = [
        model_path.with_name(f"{model_path.stem}_vecnorm.pkl"),
        model_path.parent / "vecnorm.pkl",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    if norm_mode == "vecnorm" or (norm_mode == "auto" and cfg is not None and cfg.get("norm_mode") == "vecnorm"):
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"VecNormalize stats required for {model_path} but not found (tried: {tried}); pass --vecnorm PATH."
        )
    return None


def load_vecnorm_obs_fn(vecnorm_path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Load frozen VecNormalize obs_rms statistics and return a read-only observation normalizer."""
    dummy_venv = DummyVecEnv([lambda: gym.make("MountainCarContinuous-v0")])
    try:
        vn = VecNormalize.load(str(vecnorm_path), dummy_venv)
    finally:
        dummy_venv.close()
    vn.training = False
    vn.norm_reward = False
    if not vn.norm_obs or vn.obs_rms is None:
        return lambda obs: np.asarray(obs, dtype=np.float32)

    mean = np.asarray(vn.obs_rms.mean, dtype=np.float64).copy()
    std = np.sqrt(np.asarray(vn.obs_rms.var, dtype=np.float64) + float(vn.epsilon))
    clip_obs = float(vn.clip_obs)

    def _vec_norm(obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float64)
        return np.clip((arr - mean) / std, -clip_obs, clip_obs).astype(np.float32)

    return _vec_norm


def run_episode(
    model: PPO,
    env: gym.Env,
    x0: Optional[float] = None,
    seed: Optional[int] = None,
    obs_norm_fn: Callable[[np.ndarray], np.ndarray] = normalize_obs,
) -> tuple[float, float, int, bool]:
    obs, _ = env.reset(seed=seed)
    if x0 is not None:
        obs = np.array([x0, 0.0], dtype=np.float32)
        env.unwrapped.state = obs.copy()
    init_x = float(obs[0])
    total_reward, length, terminated, done = 0.0, 0, False, False
    while not done:
        act, _ = model.predict(obs_norm_fn(obs), deterministic=True)
        act = np.clip(np.asarray(act, dtype=np.float32).reshape(1), -1.0, 1.0)
        obs, reward, terminated, truncated, _ = env.step(act)
        total_reward += float(reward)
        length += 1
        done = bool(terminated or truncated)
    return init_x, total_reward, length, bool(terminated)


def evaluate_grid(
    model: PPO,
    env: gym.Env,
    x0_grid: np.ndarray = EVAL_X0,
    obs_norm_fn: Callable[[np.ndarray], np.ndarray] = normalize_obs,
) -> dict:
    """Deterministic evaluation across x0_grid (v0 = 0.0) on unmodified MountainCarContinuous-v0."""
    results = [run_episode(model, env, x0=float(x0), seed=i, obs_norm_fn=obs_norm_fn) for i, x0 in enumerate(x0_grid)]
    rews = np.asarray([r[1] for r in results], dtype=np.float64)
    lens = np.asarray([r[2] for r in results], dtype=np.int64)
    succ = np.asarray([r[3] for r in results], dtype=bool)
    return {
        "n_episodes": int(len(x0_grid)),
        "mean_reward": float(np.mean(rews)),
        "std_reward": float(np.std(rews)),
        "min_reward": float(np.min(rews)),
        "max_reward": float(np.max(rews)),
        "success_rate": float(np.mean(succ)),
        "timeout_count": int(np.sum(~succ)),
        "mean_length": float(np.mean(lens)),
        "min_length": int(np.min(lens)),
        "max_length": int(np.max(lens)),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    default_model = Path(__file__).resolve().parent / "models" / "best_standalone.zip"
    parser = argparse.ArgumentParser(
        description="Load and evaluate a selected MountainCarContinuous PPO checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved .zip checkpoint")
    parser.add_argument(
        "--policy",
        choices=["auto", "multiscale", "split_mlp", "mlp"],
        default="auto",
        help="Policy class override (auto inspects checkpoint metadata)",
    )
    parser.add_argument(
        "--norm-mode",
        choices=["auto", "static", "vecnorm"],
        default="auto",
        help="Observation normalization mode (auto detects sibling *_vecnorm.pkl or config.json)",
    )
    parser.add_argument("--vecnorm", type=Path, default=None, help="Explicit path to VecNormalize .pkl stats")
    parser.add_argument("--seed", type=int, default=None, help="Optional env reset seed for single-episode mode")
    parser.add_argument("--render", action="store_true", help="Render single-episode rollout")
    parser.add_argument("--grid", action="store_true", help="Evaluate on the canonical 100-pt target grid EVAL_X0")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON path for evaluation output")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    torch.set_num_threads(1)
    policy_kind = _inspect_zip_policy(args.model) if args.policy == "auto" else args.policy
    custom_objects = {
        "multiscale": {"policy_class": MultiScaleStepPolicy},
        "split_mlp": {"policy_class": SplitMlpPolicy},
        "mlp": None,
    }[policy_kind]
    vecnorm_path = resolve_vecnorm_path(args.model, norm_mode=args.norm_mode, vecnorm_arg=args.vecnorm)
    obs_norm_fn = load_vecnorm_obs_fn(vecnorm_path) if vecnorm_path is not None else normalize_obs

    model = PPO.load(args.model, device="cpu", custom_objects=custom_objects)
    norm_desc = f"vecnorm ({vecnorm_path})" if vecnorm_path is not None else "static"
    print(f"Loaded: model={args.model} | policy={policy_kind} | norm={norm_desc}", flush=True)

    env = gym.make("MountainCarContinuous-v0", render_mode="human" if args.render else None)
    try:
        if args.grid:
            m = evaluate_grid(model, env, EVAL_X0, obs_norm_fn=obs_norm_fn)
            print(
                f"Grid (N={m['n_episodes']}): mean_reward={m['mean_reward']:.4f} "
                f"(std={m['std_reward']:.4f}, min={m['min_reward']:.4f}, max={m['max_reward']:.4f}) | "
                f"success={m['success_rate']*100:.1f}% (timeouts={m['timeout_count']}) | "
                f"mean_length={m['mean_length']:.1f} [{m['min_length']}..{m['max_length']}]"
            )
            metrics: dict = m
        else:
            x0, rew, length, ok = run_episode(model, env, seed=args.seed, obs_norm_fn=obs_norm_fn)
            print(f"Episode: init_x={x0:.4f} | reward={rew:.4f} | length={length} | success={ok}")
            metrics = {"init_x": x0, "reward": rew, "length": length, "success": ok}
    finally:
        env.close()

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": str(args.model),
            "policy": policy_kind,
            "norm_mode": "vecnorm" if vecnorm_path is not None else "static",
            "vecnorm": str(vecnorm_path) if vecnorm_path is not None else None,
            "mode": "grid" if args.grid else "episode",
            "metrics": metrics,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved evaluation JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
