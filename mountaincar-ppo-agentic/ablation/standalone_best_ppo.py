"""
Stand-alone reproducible trainer for MultiScaleStepPolicy PPO
on unmodified Gymnasium MountainCarContinuous-v0.

Default configuration matches the Full recipe (4.5M-step cosine LR decay
1e-3 -> 5e-5 + 700k low-LR polishing tail = 5.2M total steps). All environment,
normalization, policy, PPO, LR schedule, and validation parameters can be
overridden from the command line (see `--help`) for external ablation runs.

Checkpoints are evaluated and selected exclusively on the independent validation
grid VAL_X0. To evaluate a saved checkpoint on the held-out target grid, use
run_best_model.py:
  python run_best_model.py --model models/best_standalone.zip --grid

Usage examples:
  Train single seed (seed 0):
    python standalone_best_ppo.py --seeds 0 --out-dir models
  Train multiple seeds (0, 1, 2):
    python standalone_best_ppo.py --seeds 0 1 2 --out-dir models
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def make_val_grid(n_points: int = 1000, seed: int = 2026) -> np.ndarray:
    """Stratified validation grid on [-0.6, -0.4] (v0 = 0.0) used only for checkpoint selection."""
    rng = np.random.default_rng(int(seed))
    n = int(n_points)
    return -0.6 + 0.2 * (np.arange(n) + rng.uniform(0.15, 0.85, size=n)) / float(n)


# Independent 1000-pt stratified validation grid (v0 = 0.0) used only for checkpoint selection.
VAL_X0 = make_val_grid(1000, seed=2026)


def static_normalize_obs(raw_obs: np.ndarray) -> np.ndarray:
    """Static deterministic scaling: x -> (x + 0.3) / 0.9, v -> v / 0.07 (1D or batched (N, 2))."""
    arr = np.asarray(raw_obs, dtype=np.float64)
    out = np.empty(arr.shape, dtype=np.float32)
    out[..., 0] = ((arr[..., 0] + 0.3) / 0.9).astype(np.float32)
    out[..., 1] = (arr[..., 1] / 0.07).astype(np.float32)
    return out


class FiniteHorizonWrapper(gym.Wrapper):
    """Treat TimeLimit truncation as true termination (prevents artificial terminal bootstrapping)."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if truncated and not terminated:
            terminated = True
            truncated = False
        return obs, reward, terminated, truncated, info


class StaticObsNormWrapper(gym.ObservationWrapper):
    """Deterministic static observation scaling into ~[-1, 1]^2."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-np.ones(2, dtype=np.float32) * 2.0,
            high=np.ones(2, dtype=np.float32) * 2.0,
            dtype=np.float32,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return static_normalize_obs(obs)


class RewardScaleWrapper(gym.RewardWrapper):
    """Constant scalar reward scaling (avoids VecNormalize non-stationary return clipping)."""

    def __init__(self, env: gym.Env, scale: float = 0.01):
        super().__init__(env)
        self.scale = float(scale)

    def reward(self, reward):
        return float(reward) * self.scale


_ACT_MAP: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU}


def _make_mlp(in_dim: int, hidden_dims: list[int], act_cls: type[nn.Module]) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(act_cls())
        d = h
    return nn.Sequential(*layers)


def _ortho_init(module: nn.Module, gain: float) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class _MultiScaleStepActor(nn.Module):
    """Parallel multi-scale Tanh Layer-1 banks tiling [-1, 1]^d + smooth Tanh combiner."""

    def __init__(
        self,
        in_dim: int,
        action_dim: int,
        scales=(1.0, 5.0, 25.0),
        branch_dim: int = 32,
        head_dim: int = 64,
    ):
        super().__init__()
        self.scales = tuple(float(s) for s in scales)
        self.branch_dim = int(branch_dim)
        self.branches = nn.ModuleList([nn.Linear(in_dim, self.branch_dim) for _ in self.scales])
        for g_k, br in zip(self.scales, self.branches):
            nn.init.orthogonal_(br.weight, gain=1.0)
            if abs(g_k - 1.0) < 1e-6:
                nn.init.zeros_(br.bias)
            else:
                nn.init.uniform_(br.bias, -1.0, 1.0)

        self.head_fc = nn.Linear(len(self.scales) * self.branch_dim, int(head_dim))
        self.action_net = nn.Linear(int(head_dim), action_dim)
        nn.init.orthogonal_(self.head_fc.weight, gain=np.sqrt(2))
        nn.init.zeros_(self.head_fc.bias)
        with torch.no_grad():
            for k, g_k in enumerate(self.scales):
                c0, c1 = k * self.branch_dim, (k + 1) * self.branch_dim
                if 1.0 < g_k <= 10.0:
                    self.head_fc.weight[:, c0:c1].mul_(0.3)
                elif g_k > 10.0:
                    self.head_fc.weight[:, c0:c1].mul_(0.1)
        nn.init.orthogonal_(self.action_net.weight, gain=0.01)
        nn.init.zeros_(self.action_net.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.cat([torch.tanh(g_k * br(x)) for g_k, br in zip(self.scales, self.branches)], dim=-1)
        return self.action_net(torch.tanh(self.head_fc(h1)))


class MultiScaleStepPolicy(ActorCriticPolicy):
    """Multi-scale Tanh step-bank actor + sharp SiLU critic + diagonal Gaussian action head."""

    def __init__(
        self,
        *args,
        scales=(1.0, 5.0, 25.0),
        branch_dim: int = 32,
        head_dim: int = 64,
        vf_dims=(128, 128),
        vf_act: str = "silu",
        dist_type: str = "gaussian",
        df_init: float = 4.0,
        **kwargs,
    ):
        self.scales = tuple(float(s) for s in scales)
        self.branch_dim = int(branch_dim)
        self.head_dim = int(head_dim)
        self.vf_dims = tuple(vf_dims)
        self.vf_act = str(vf_act)
        self.dist_type = str(dist_type)
        self.df_init = float(df_init)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule) -> None:
        in_dim = self.features_dim
        action_dim = int(np.prod(self.action_space.shape))
        self.actor_module = _MultiScaleStepActor(
            in_dim=in_dim,
            action_dim=action_dim,
            scales=self.scales,
            branch_dim=self.branch_dim,
            head_dim=self.head_dim,
        )
        vf_act_cls = _ACT_MAP[self.vf_act]
        self.critic_net = _make_mlp(in_dim, list(self.vf_dims), vf_act_cls)
        self.value_net = nn.Linear(self.vf_dims[-1], 1)
        _ortho_init(self.critic_net, np.sqrt(2))
        _ortho_init(self.value_net, 1.0)
        self.log_std = nn.Parameter(torch.ones(action_dim) * self.log_std_init, requires_grad=True)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        feats = self.extract_features(obs)
        mean_actions = self.actor_module(feats)
        values = self.value_net(self.critic_net(feats))
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions.reshape((-1, *self.action_space.shape)), values, log_prob

    def evaluate_actions(self, obs, actions: torch.Tensor):
        feats = self.extract_features(obs)
        mean_actions = self.actor_module(feats)
        values = self.value_net(self.critic_net(feats))
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)
        return values, distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs):
        feats = self.extract_features(obs, self.pi_features_extractor)
        return self.action_dist.proba_distribution(self.actor_module(feats), self.log_std)

    def predict_values(self, obs) -> torch.Tensor:
        feats = self.extract_features(obs, self.vf_features_extractor)
        return self.value_net(self.critic_net(feats))


class SplitMlpPolicy(ActorCriticPolicy):
    """MLP actor-critic policy allowing independent actor and critic activations/architectures."""

    def __init__(
        self,
        *args,
        pi_dims=(64, 64),
        pi_act: str = "tanh",
        vf_dims=(128, 128),
        vf_act: str = "silu",
        **kwargs,
    ):
        self.pi_dims = tuple(int(d) for d in pi_dims)
        self.pi_act = str(pi_act)
        self.vf_dims = tuple(int(d) for d in vf_dims)
        self.vf_act = str(vf_act)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule) -> None:
        in_dim = self.features_dim
        action_dim = int(np.prod(self.action_space.shape))
        self.actor_net = _make_mlp(in_dim, list(self.pi_dims), _ACT_MAP[self.pi_act])
        actor_out_dim = self.pi_dims[-1] if self.pi_dims else in_dim
        self.action_net = nn.Linear(actor_out_dim, action_dim)
        self.critic_net = _make_mlp(in_dim, list(self.vf_dims), _ACT_MAP[self.vf_act])
        critic_out_dim = self.vf_dims[-1] if self.vf_dims else in_dim
        self.value_net = nn.Linear(critic_out_dim, 1)
        if self.ortho_init:
            _ortho_init(self.actor_net, np.sqrt(2))
            _ortho_init(self.action_net, 0.01)
            _ortho_init(self.critic_net, np.sqrt(2))
            _ortho_init(self.value_net, 1.0)
        self.log_std = nn.Parameter(torch.ones(action_dim) * self.log_std_init, requires_grad=True)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _actor_mean(self, feats: torch.Tensor) -> torch.Tensor:
        return self.action_net(self.actor_net(feats))

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        feats = self.extract_features(obs)
        mean_actions = self._actor_mean(feats)
        values = self.value_net(self.critic_net(feats))
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions.reshape((-1, *self.action_space.shape)), values, log_prob

    def evaluate_actions(self, obs, actions: torch.Tensor):
        feats = self.extract_features(obs)
        mean_actions = self._actor_mean(feats)
        values = self.value_net(self.critic_net(feats))
        distribution = self.action_dist.proba_distribution(mean_actions, self.log_std)
        return values, distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs):
        feats = self.extract_features(obs, self.pi_features_extractor)
        return self.action_dist.proba_distribution(self._actor_mean(feats), self.log_std)

    def predict_values(self, obs) -> torch.Tensor:
        feats = self.extract_features(obs, self.vf_features_extractor)
        return self.value_net(self.critic_net(feats))


def validate_policy(
    model: PPO,
    x0_grid: np.ndarray = VAL_X0,
    obs_norm_fn: Callable[[np.ndarray], np.ndarray] = static_normalize_obs,
) -> dict:
    """Exact batched deterministic validation on unmodified MountainCarContinuous-v0 across x0_grid (v0 = 0.0)."""
    n = int(len(x0_grid))
    envs = [gym.make("MountainCarContinuous-v0") for _ in range(n)]
    rews = np.zeros(n, dtype=np.float64)
    lens = np.zeros(n, dtype=np.int64)
    succ = np.zeros(n, dtype=bool)
    try:
        obs = np.zeros((n, 2), dtype=np.float32)
        for idx, (env, x0) in enumerate(zip(envs, x0_grid)):
            env.reset(seed=idx)
            state = np.array([float(x0), 0.0], dtype=np.float32)
            env.unwrapped.state = state.copy()
            obs[idx] = state

        active = np.arange(n, dtype=np.int64)
        while len(active) > 0:
            norm_obs = obs_norm_fn(obs[active])
            acts, _ = model.predict(norm_obs, deterministic=True)
            acts = np.clip(np.asarray(acts, dtype=np.float32).reshape(-1, 1), -1.0, 1.0)
            still_active = []
            for k, i in enumerate(active):
                o, rew, terminated, truncated, _ = envs[i].step(acts[k])
                obs[i] = o
                rews[i] += float(rew)
                lens[i] += 1
                if terminated or truncated:
                    succ[i] = bool(terminated)
                else:
                    still_active.append(i)
            active = np.asarray(still_active, dtype=np.int64)
    finally:
        for env in envs:
            env.close()

    return {
        "n_episodes": n,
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


def make_lr_schedule(cfg: Dict[str, Any]) -> Callable[[float], float]:
    """Build learning rate schedule: 'cosine' (with optional constant tail) or 'constant'."""
    lr0 = float(cfg["learning_rate"])
    lr_schedule = str(cfg.get("lr_schedule", "cosine"))
    if lr_schedule == "constant":
        def _const_sched(_prog_rem: float) -> float:
            return lr0

        return _const_sched
    if lr_schedule == "cosine":
        min_frac = float(cfg["lr_min_frac"])
        total_ts = float(cfg["total_timesteps"])
        lr_horizon = float(cfg["lr_horizon_steps"]) if cfg.get("lr_horizon_steps") is not None else total_ts

        def _cos_sched(prog_rem: float) -> float:
            elapsed = max(0.0, (1.0 - float(prog_rem)) * total_ts)
            rem_h = max(0.0, 1.0 - elapsed / max(1.0, lr_horizon))
            frac = 0.5 * (1.0 - math.cos(math.pi * rem_h))
            return lr0 * (min_frac + (1.0 - min_frac) * frac)

        return _cos_sched
    raise ValueError(f"Unsupported lr_schedule: {lr_schedule}")


def _val_key(rec: dict) -> tuple[float, float]:
    return (round(float(rec["val_succ"]), 6), float(rec["val_reward"]))


class ValidationCheckpointCallback(BaseCallback):
    """Periodic validation-grid checkpoint selection."""

    def __init__(
        self,
        eval_interval_steps: int,
        save_dir: Optional[Path],
        val_x0: np.ndarray = VAL_X0,
        vecnorm: Optional[VecNormalize] = None,
    ):
        super().__init__(0)
        self.eval_interval_steps = int(eval_interval_steps)
        self.save_dir = save_dir
        self.val_x0 = np.asarray(val_x0, dtype=np.float64)
        self.vecnorm = vecnorm
        self.t_start = 0.0
        self.next_eval_step = self.eval_interval_steps
        self.best_val: Optional[dict] = None
        self.history: list[dict] = []

    def _on_training_start(self) -> None:
        self.t_start = time.perf_counter()

    def _make_obs_norm_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        if self.vecnorm is None:
            return static_normalize_obs
        mean = np.asarray(self.vecnorm.obs_rms.mean, dtype=np.float64).copy()
        std = np.sqrt(np.asarray(self.vecnorm.obs_rms.var, dtype=np.float64) + float(self.vecnorm.epsilon))
        clip_obs = float(self.vecnorm.clip_obs)

        def _vec_norm(raw_obs: np.ndarray) -> np.ndarray:
            arr = np.asarray(raw_obs, dtype=np.float64)
            return np.clip((arr - mean) / std, -clip_obs, clip_obs).astype(np.float32)

        return _vec_norm

    def _evaluate_val(self, elapsed: float) -> None:
        m = validate_policy(self.model, self.val_x0, obs_norm_fn=self._make_obs_norm_fn())
        log_std = getattr(self.model.policy, "log_std", None)
        policy_std = float(log_std.exp().mean().item()) if log_std is not None else float("nan")
        rec = {
            "timesteps": int(self.num_timesteps),
            "wall_sec": float(elapsed),
            "val_reward": m["mean_reward"],
            "val_succ": m["success_rate"],
            "val_len": m["mean_length"],
            "min_length": m["min_length"],
            "max_length": m["max_length"],
            "policy_std": policy_std,
        }
        self.history.append(rec)
        if self.best_val is None or _val_key(rec) > _val_key(self.best_val):
            self.best_val = rec
            if self.save_dir is not None:
                self.save_dir.mkdir(parents=True, exist_ok=True)
                self.model.save(self.save_dir / "best_model")
                if self.vecnorm is not None:
                    self.vecnorm.save(str(self.save_dir / "best_model_vecnorm.pkl"))

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval_step:
            self.next_eval_step += self.eval_interval_steps
            self._evaluate_val(time.perf_counter() - self.t_start)
        return True

    def _on_training_end(self) -> None:
        if not self.history or self.history[-1]["timesteps"] != int(self.num_timesteps):
            self._evaluate_val(time.perf_counter() - self.t_start)


def get_default_config(seed: int) -> Dict[str, Any]:
    return dict(
        seed=int(seed),
        n_envs=16,
        finite_horizon=True,
        norm_mode="static",
        reward_scale=0.01,
        policy="multiscale",
        scales=(1.0, 5.0, 25.0),
        branch_dim=32,
        head_dim=64,
        pi_dims=(64, 64),
        pi_act="tanh",
        vf_dims=(128, 128),
        vf_act="silu",
        ortho_init=True,
        log_std_init=-0.5,
        use_sde=False,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=1.0,
        gae_lambda=0.998,
        vf_coef=1.0,
        ent_coef=0.0,
        clip_range=0.2,
        max_grad_norm=0.5,
        target_kl=None,
        learning_rate=1e-3,
        lr_schedule="cosine",
        lr_min_frac=0.05,
        lr_horizon_steps=4_500_000,
        total_timesteps=5_200_000,
        eval_interval_steps=281_250,
        val_points=1000,
    )


def _validate_config(cfg: Dict[str, Any]) -> None:
    if cfg["norm_mode"] not in ("static", "vecnorm"):
        raise ValueError(f"Unsupported norm_mode: {cfg['norm_mode']!r}")
    if cfg["policy"] not in ("multiscale", "mlp"):
        raise ValueError(f"Unsupported policy: {cfg['policy']!r}")
    if cfg["lr_schedule"] not in ("cosine", "constant"):
        raise ValueError(f"Unsupported lr_schedule: {cfg['lr_schedule']!r}")
    if str(cfg["pi_act"]) not in _ACT_MAP:
        raise ValueError(f"Unsupported pi_act: {cfg['pi_act']!r}")
    if str(cfg["vf_act"]) not in _ACT_MAP:
        raise ValueError(f"Unsupported vf_act: {cfg['vf_act']!r}")
    if cfg["use_sde"]:
        if cfg["policy"] != "mlp":
            raise ValueError("use_sde=True requires policy='mlp' (MultiScaleStepPolicy does not support gSDE).")
        if str(cfg["pi_act"]) != str(cfg["vf_act"]):
            raise ValueError("use_sde=True requires pi_act == vf_act so SB3's stock MlpPolicy can be used.")
    for key in (
        "n_envs",
        "n_steps",
        "batch_size",
        "n_epochs",
        "total_timesteps",
        "eval_interval_steps",
        "val_points",
    ):
        if int(cfg[key]) < 1:
            raise ValueError(f"{key} must be >= 1, got {cfg[key]!r}")


def train(cfg: Dict[str, Any], save_dir: Optional[Path]) -> Dict[str, Any]:
    _validate_config(cfg)
    torch.set_num_threads(1)
    seed = int(cfg["seed"])
    n_envs = int(cfg["n_envs"])
    finite_horizon = bool(cfg["finite_horizon"])
    norm_mode = str(cfg["norm_mode"])
    reward_scale = float(cfg["reward_scale"])

    def make_env_fn(rank: int):
        def _init():
            env = gym.make("MountainCarContinuous-v0")
            if finite_horizon:
                env = FiniteHorizonWrapper(env)
            if norm_mode == "static":
                env = StaticObsNormWrapper(env)
                env = RewardScaleWrapper(env, scale=reward_scale)
            env = Monitor(env)
            env.reset(seed=seed * 1000 + rank)
            return env
        return _init

    venv: Any = DummyVecEnv([make_env_fn(i) for i in range(n_envs)])
    vecnorm: Optional[VecNormalize] = None
    if norm_mode == "vecnorm":
        vecnorm = VecNormalize(venv, norm_obs=True, norm_reward=True)
        venv = vecnorm

    policy_name = str(cfg["policy"])
    if policy_name == "multiscale":
        policy_cls: Any = MultiScaleStepPolicy
        policy_kwargs: Dict[str, Any] = dict(
            log_std_init=float(cfg["log_std_init"]),
            ortho_init=bool(cfg["ortho_init"]),
            scales=tuple(cfg["scales"]),
            branch_dim=int(cfg["branch_dim"]),
            head_dim=int(cfg["head_dim"]),
            vf_dims=tuple(cfg["vf_dims"]),
            vf_act=str(cfg["vf_act"]),
            dist_type="gaussian",
        )
    elif str(cfg["pi_act"]) == str(cfg["vf_act"]):
        policy_cls = "MlpPolicy"
        policy_kwargs = dict(
            log_std_init=float(cfg["log_std_init"]),
            ortho_init=bool(cfg["ortho_init"]),
            net_arch=dict(pi=[int(d) for d in cfg["pi_dims"]], vf=[int(d) for d in cfg["vf_dims"]]),
            activation_fn=_ACT_MAP[str(cfg["pi_act"])],
        )
    else:
        policy_cls = SplitMlpPolicy
        policy_kwargs = dict(
            log_std_init=float(cfg["log_std_init"]),
            ortho_init=bool(cfg["ortho_init"]),
            pi_dims=tuple(cfg["pi_dims"]),
            pi_act=str(cfg["pi_act"]),
            vf_dims=tuple(cfg["vf_dims"]),
            vf_act=str(cfg["vf_act"]),
        )

    model = PPO(
        policy=policy_cls,
        env=venv,
        learning_rate=make_lr_schedule(cfg),
        n_steps=int(cfg["n_steps"]),
        batch_size=int(cfg["batch_size"]),
        n_epochs=int(cfg["n_epochs"]),
        gamma=float(cfg["gamma"]),
        gae_lambda=float(cfg["gae_lambda"]),
        clip_range=float(cfg["clip_range"]),
        ent_coef=float(cfg["ent_coef"]),
        vf_coef=float(cfg["vf_coef"]),
        max_grad_norm=float(cfg["max_grad_norm"]),
        target_kl=float(cfg["target_kl"]) if cfg["target_kl"] is not None else None,
        use_sde=bool(cfg["use_sde"]),
        policy_kwargs=policy_kwargs,
        device="cpu",
        seed=seed,
        verbose=0,
    )

    val_points = int(cfg["val_points"])
    val_x0 = VAL_X0 if val_points == len(VAL_X0) else make_val_grid(val_points, seed=2026)
    cb = ValidationCheckpointCallback(
        eval_interval_steps=int(cfg["eval_interval_steps"]),
        save_dir=save_dir,
        val_x0=val_x0,
        vecnorm=vecnorm,
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(cfg["total_timesteps"]), callback=cb)
    train_sec = time.perf_counter() - t0
    actual_steps = int(model.num_timesteps)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save(save_dir / "final_model")
        if vecnorm is not None:
            vecnorm.save(str(save_dir / "final_model_vecnorm.pkl"))
        with open(save_dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)

    venv.close()
    return {
        "name": f"seed_{seed}",
        "config": cfg,
        "train_sec": float(train_sec),
        "actual_timesteps": actual_steps,
        "fps": float(actual_steps / max(train_sec, 1e-6)),
        "final_val": cb.history[-1],
        "best_val": cb.best_val,
        "history": cb.history,
    }


def _fmt_val(v: dict) -> str:
    return (
        f"rew={v['val_reward']:.4f} | succ={v['val_succ']*100:.1f}% | "
        f"len={v['val_len']:.1f} [{v['min_length']}..{v['max_length']}] | "
        f"std={v['policy_std']:.4f} | step={v['timesteps']}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    d = get_default_config(0)
    act_choices = sorted(_ACT_MAP.keys())
    parser = argparse.ArgumentParser(
        description="Stand-alone MultiScaleStep PPO trainer (VAL_X0 selection only)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Random seeds to run")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save model checkpoints")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON path for training summary")

    env_g = parser.add_argument_group("environment & normalization")
    env_g.add_argument("--n-envs", type=int, default=d["n_envs"], help="Number of parallel DummyVecEnv workers")
    env_g.add_argument(
        "--finite-horizon",
        action=argparse.BooleanOptionalAction,
        default=d["finite_horizon"],
        help="Treat TimeLimit truncation as terminal",
    )
    env_g.add_argument(
        "--norm-mode",
        choices=["static", "vecnorm"],
        default=d["norm_mode"],
        help="Observation and reward normalization mode",
    )
    env_g.add_argument("--reward-scale", type=float, default=d["reward_scale"], help="Static reward multiplier")

    pol_g = parser.add_argument_group("policy architecture")
    pol_g.add_argument("--policy", choices=["multiscale", "mlp"], default=d["policy"], help="Policy family")
    pol_g.add_argument("--scales", type=float, nargs="+", default=list(d["scales"]), help="MultiScale actor scales")
    pol_g.add_argument("--branch-dim", type=int, default=d["branch_dim"], help="MultiScale branch width")
    pol_g.add_argument("--head-dim", type=int, default=d["head_dim"], help="MultiScale combiner width")
    pol_g.add_argument("--pi-dims", type=int, nargs="+", default=list(d["pi_dims"]), help="MLP actor hidden widths")
    pol_g.add_argument("--pi-act", choices=act_choices, default=d["pi_act"], help="MLP actor activation")
    pol_g.add_argument("--vf-dims", type=int, nargs="+", default=list(d["vf_dims"]), help="Critic hidden widths")
    pol_g.add_argument("--vf-act", choices=act_choices, default=d["vf_act"], help="Critic activation")
    pol_g.add_argument(
        "--ortho-init",
        action=argparse.BooleanOptionalAction,
        default=d["ortho_init"],
        help="Use orthogonal initialization",
    )
    pol_g.add_argument("--log-std-init", type=float, default=d["log_std_init"], help="Initial Gaussian log_std")
    pol_g.add_argument(
        "--use-sde",
        action=argparse.BooleanOptionalAction,
        default=d["use_sde"],
        help="Use generalized State-Dependent Exploration (requires --policy mlp and matching activations)",
    )

    ppo_g = parser.add_argument_group("PPO hyperparameters")
    ppo_g.add_argument("--n-steps", type=int, default=d["n_steps"], help="Rollout steps per env")
    ppo_g.add_argument("--batch-size", type=int, default=d["batch_size"], help="Minibatch size")
    ppo_g.add_argument("--n-epochs", type=int, default=d["n_epochs"], help="PPO update epochs per rollout")
    ppo_g.add_argument("--gamma", type=float, default=d["gamma"], help="Discount factor")
    ppo_g.add_argument("--gae-lambda", type=float, default=d["gae_lambda"], help="GAE lambda")
    ppo_g.add_argument("--vf-coef", type=float, default=d["vf_coef"], help="Value function loss coefficient")
    ppo_g.add_argument("--ent-coef", type=float, default=d["ent_coef"], help="Entropy bonus coefficient")
    ppo_g.add_argument("--clip-range", type=float, default=d["clip_range"], help="PPO clip epsilon")
    ppo_g.add_argument("--max-grad-norm", type=float, default=d["max_grad_norm"], help="Gradient clipping norm")
    ppo_g.add_argument("--target-kl", type=float, default=d["target_kl"], help="Optional early-stop KL threshold")

    sched_g = parser.add_argument_group("learning rate & horizon")
    sched_g.add_argument("--learning-rate", type=float, default=d["learning_rate"], help="Initial learning rate")
    sched_g.add_argument("--lr-schedule", choices=["cosine", "constant"], default=d["lr_schedule"], help="LR schedule")
    sched_g.add_argument("--lr-min-frac", type=float, default=d["lr_min_frac"], help="Cosine final LR fraction")
    sched_g.add_argument(
        "--lr-horizon-steps",
        type=int,
        default=None,
        help=f"Cosine decay horizon in env steps (default: {d['lr_horizon_steps']})",
    )
    sched_g.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help=f"Total training timesteps (default: {d['total_timesteps']})",
    )

    val_g = parser.add_argument_group("validation")
    val_g.add_argument(
        "--eval-interval-steps",
        type=int,
        default=None,
        help=f"Validation cadence in env steps (default: {d['eval_interval_steps']})",
    )
    val_g.add_argument("--val-points", type=int, default=d["val_points"], help="Number of stratified VAL_X0 points")
    return parser


def config_from_args(args: argparse.Namespace, seed: int) -> Dict[str, Any]:
    cfg = get_default_config(seed)
    cfg.update(
        n_envs=int(args.n_envs),
        finite_horizon=bool(args.finite_horizon),
        norm_mode=str(args.norm_mode),
        reward_scale=float(args.reward_scale),
        policy=str(args.policy),
        scales=tuple(float(s) for s in args.scales),
        branch_dim=int(args.branch_dim),
        head_dim=int(args.head_dim),
        pi_dims=tuple(int(d) for d in args.pi_dims),
        pi_act=str(args.pi_act),
        vf_dims=tuple(int(d) for d in args.vf_dims),
        vf_act=str(args.vf_act),
        ortho_init=bool(args.ortho_init),
        log_std_init=float(args.log_std_init),
        use_sde=bool(args.use_sde),
        n_steps=int(args.n_steps),
        batch_size=int(args.batch_size),
        n_epochs=int(args.n_epochs),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        vf_coef=float(args.vf_coef),
        ent_coef=float(args.ent_coef),
        clip_range=float(args.clip_range),
        max_grad_norm=float(args.max_grad_norm),
        target_kl=float(args.target_kl) if args.target_kl is not None else None,
        learning_rate=float(args.learning_rate),
        lr_schedule=str(args.lr_schedule),
        lr_min_frac=float(args.lr_min_frac),
        val_points=int(args.val_points),
    )
    if args.total_steps is not None:
        cfg["total_timesteps"] = int(args.total_steps)
        cfg["lr_horizon_steps"] = min(int(cfg["lr_horizon_steps"]), int(args.total_steps))
        cfg["eval_interval_steps"] = min(int(cfg["eval_interval_steps"]), max(1024, int(args.total_steps) // 2))
    if args.lr_horizon_steps is not None:
        cfg["lr_horizon_steps"] = int(args.lr_horizon_steps)
    if args.eval_interval_steps is not None:
        cfg["eval_interval_steps"] = int(args.eval_interval_steps)
    _validate_config(cfg)
    return cfg


def main() -> None:
    args = build_arg_parser().parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    results = []
    for seed in args.seeds:
        cfg = config_from_args(args, seed)
        s_dir = (out_dir / f"seed_{seed}") if out_dir else None
        r = train(cfg, s_dir)
        results.append(r)
        print(
            f"\n=== {r['name']}: {r['actual_timesteps']} steps ({r['train_sec']:.1f}s, {r['fps']:.0f} fps) ===\n"
            f"  VAL (final): {_fmt_val(r['final_val'])}\n"
            f"  VAL (best) : {_fmt_val(r['best_val'])}",
            flush=True,
        )

    if out_dir is not None and results:
        best_r = max(results, key=lambda x: _val_key(x["best_val"]))
        src = out_dir / best_r["name"] / "best_model.zip"
        if src.exists():
            dst = out_dir / "best_standalone.zip"
            shutil.copy2(src, dst)
            vec_src = out_dir / best_r["name"] / "best_model_vecnorm.pkl"
            if vec_src.exists():
                vec_dst = out_dir / "best_standalone_vecnorm.pkl"
                shutil.copy2(vec_src, vec_dst)
                print(
                    f"\nSelected across seeds by VAL_X0: {best_r['name']} "
                    f"(val_rew={best_r['best_val']['val_reward']:.4f}) -> {dst} (+ {vec_dst})\n"
                    f"Evaluate the selected checkpoint with:\n"
                    f"  python run_best_model.py --model {dst} --vecnorm {vec_dst} --grid",
                    flush=True,
                )
            else:
                print(
                    f"\nSelected across seeds by VAL_X0: {best_r['name']} "
                    f"(val_rew={best_r['best_val']['val_reward']:.4f}) -> {dst}\n"
                    f"Evaluate the selected checkpoint with:\n"
                    f"  python run_best_model.py --model {dst} --grid",
                    flush=True,
                )

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved summary JSON -> {p}")


if __name__ == "__main__":
    main()
