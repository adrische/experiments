"""
Stand-alone reproducible trainer for MultiScaleStepPolicy PPO
on unmodified Gymnasium MountainCarContinuous-v0.

Checkpoints are evaluated and selected exclusively on the independent validation
grid VAL_X0. To evaluate a saved checkpoint on the held-out target grid, use
run_best_model.py:
  python run_best_model.py --model models/best_standalone_4.5m.zip --grid

Usage examples:
  Train 4.5m preset (4.5M cosine decay + 700k low-LR polishing tail = 5.2M steps, seed 0):
    python standalone_best_ppo.py --preset 4.5m --seeds 0 --out-dir models
  Train 9m preset (seeds 0, 1, 2):
    python standalone_best_ppo.py --preset 9m --seeds 0 1 2 --out-dir models
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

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
from stable_baselines3.common.vec_env import DummyVecEnv

# Independent 1000-pt stratified validation grid (v0 = 0.0) used only for checkpoint selection.
_VAL_RNG = np.random.default_rng(2026)
VAL_X0 = -0.6 + 0.2 * (np.arange(1000) + _VAL_RNG.uniform(0.15, 0.85, size=1000)) / 1000.0


def static_normalize_obs(raw_obs: np.ndarray) -> np.ndarray:
    """Static deterministic scaling: x -> (x + 0.3) / 0.9, v -> v / 0.07."""
    return np.array([(float(raw_obs[0]) + 0.3) / 0.9, float(raw_obs[1]) / 0.07], dtype=np.float32)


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
        vf_act_cls = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU}[self.vf_act]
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


def validate_policy(model: PPO, x0_grid: np.ndarray = VAL_X0) -> dict:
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
            act_obs = obs[active].astype(np.float64)
            norm_obs = np.empty((len(active), 2), dtype=np.float32)
            norm_obs[:, 0] = ((act_obs[:, 0] + 0.3) / 0.9).astype(np.float32)
            norm_obs[:, 1] = (act_obs[:, 1] / 0.07).astype(np.float32)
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
    lr0 = float(cfg["learning_rate"])
    lr_min = lr0 * float(cfg["lr_min_frac"])
    if cfg["lr_schedule"] == "exp_steps":
        half_life = float(cfg["lr_half_life_steps"])
        total_ts = float(cfg["total_timesteps"])

        def _exp_sched(prog_rem: float) -> float:
            elapsed = max(0.0, (1.0 - float(prog_rem)) * total_ts)
            return lr_min + (lr0 - lr_min) * (0.5 ** (elapsed / max(1.0, half_life)))

        return _exp_sched
    if cfg["lr_schedule"] == "cosine":
        min_frac = float(cfg["lr_min_frac"])
        total_ts = float(cfg["total_timesteps"])
        lr_horizon = float(cfg["lr_horizon_steps"]) if cfg.get("lr_horizon_steps") is not None else total_ts

        def _cos_sched(prog_rem: float) -> float:
            elapsed = max(0.0, (1.0 - float(prog_rem)) * total_ts)
            rem_h = max(0.0, 1.0 - elapsed / max(1.0, lr_horizon))
            frac = 0.5 * (1.0 - math.cos(math.pi * rem_h))
            return lr0 * (min_frac + (1.0 - min_frac) * frac)

        return _cos_sched
    raise ValueError(f"Unsupported lr_schedule: {cfg['lr_schedule']}")


def _val_key(rec: dict) -> tuple[float, float]:
    return (round(float(rec["val_succ"]), 6), float(rec["val_reward"]))


class ValidationCheckpointCallback(BaseCallback):
    """Periodic VAL_X0 checkpoint selection."""

    def __init__(self, eval_interval_steps: int, save_dir: Optional[Path]):
        super().__init__(0)
        self.eval_interval_steps = int(eval_interval_steps)
        self.save_dir = save_dir
        self.t_start = 0.0
        self.next_eval_step = self.eval_interval_steps
        self.best_val: Optional[dict] = None
        self.history: list[dict] = []

    def _on_training_start(self) -> None:
        self.t_start = time.perf_counter()

    def _evaluate_val(self, elapsed: float) -> None:
        m = validate_policy(self.model, VAL_X0)
        rec = {
            "timesteps": int(self.num_timesteps),
            "wall_sec": float(elapsed),
            "val_reward": m["mean_reward"],
            "val_succ": m["success_rate"],
            "val_len": m["mean_length"],
            "min_length": m["min_length"],
            "max_length": m["max_length"],
            "policy_std": float(self.model.policy.log_std.exp().mean().item()),
        }
        self.history.append(rec)
        if self.best_val is None or _val_key(rec) > _val_key(self.best_val):
            self.best_val = rec
            if self.save_dir is not None:
                self.save_dir.mkdir(parents=True, exist_ok=True)
                self.model.save(self.save_dir / "best_model")

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval_step:
            self.next_eval_step += self.eval_interval_steps
            self._evaluate_val(time.perf_counter() - self.t_start)
        return True

    def _on_training_end(self) -> None:
        if not self.history or self.history[-1]["timesteps"] != int(self.num_timesteps):
            self._evaluate_val(time.perf_counter() - self.t_start)


def get_preset_config(preset: str, seed: int) -> Dict[str, Any]:
    cfg: Dict[str, Any] = dict(
        preset=preset,
        seed=int(seed),
        n_envs=16,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=1.0,
        gae_lambda=0.998,
        vf_coef=1.0,
        ent_coef=0.0,
        clip_range=0.2,
        max_grad_norm=0.5,
        ortho_init=True,
        log_std_init=-0.5,
        learning_rate=1e-3,
        scales=(1.0, 5.0, 25.0),
        branch_dim=32,
        head_dim=64,
        vf_dims=(128, 128),
        vf_act="silu",
    )
    if preset == "4.5m":
        cfg.update(
            total_timesteps=5_200_000,
            lr_horizon_steps=4_500_000,
            eval_interval_steps=281_250,
            lr_schedule="cosine",
            lr_min_frac=0.05,
            target_kl=None,
        )
    elif preset == "9m":
        cfg.update(
            total_timesteps=9_000_000,
            eval_interval_steps=400_000,
            lr_schedule="exp_steps",
            lr_min_frac=0.08,
            lr_half_life_steps=2_000_000,
            target_kl=0.01,
        )
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return cfg


def train(cfg: Dict[str, Any], save_dir: Optional[Path]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    seed = int(cfg["seed"])
    n_envs = int(cfg["n_envs"])

    def make_env_fn(rank: int):
        def _init():
            env = gym.make("MountainCarContinuous-v0")
            env = FiniteHorizonWrapper(env)
            env = StaticObsNormWrapper(env)
            env = RewardScaleWrapper(env, scale=0.01)
            env = Monitor(env)
            env.reset(seed=seed * 1000 + rank)
            return env
        return _init

    venv = DummyVecEnv([make_env_fn(i) for i in range(n_envs)])
    policy_kwargs = dict(
        log_std_init=float(cfg["log_std_init"]),
        ortho_init=bool(cfg["ortho_init"]),
        scales=tuple(cfg["scales"]),
        branch_dim=int(cfg["branch_dim"]),
        head_dim=int(cfg["head_dim"]),
        vf_dims=tuple(cfg["vf_dims"]),
        vf_act=str(cfg["vf_act"]),
        dist_type="gaussian",
    )
    model = PPO(
        policy=MultiScaleStepPolicy,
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
        target_kl=cfg["target_kl"],
        policy_kwargs=policy_kwargs,
        device="cpu",
        seed=seed,
        verbose=0,
    )

    cb = ValidationCheckpointCallback(
        eval_interval_steps=int(cfg["eval_interval_steps"]),
        save_dir=save_dir,
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(cfg["total_timesteps"]), callback=cb)
    train_sec = time.perf_counter() - t0
    actual_steps = int(model.num_timesteps)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save(save_dir / "final_model")

    venv.close()
    return {
        "name": f"{cfg['preset']}_s{seed}",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Stand-alone MultiScaleStep PPO trainer (VAL_X0 selection only)")
    parser.add_argument("--preset", choices=["4.5m", "9m"], default="4.5m")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--total-steps", type=int, default=None, help="Override total_timesteps")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save model checkpoints")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON path for training summary")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    results = []
    for seed in args.seeds:
        cfg = get_preset_config(args.preset, seed)
        if args.total_steps is not None:
            cfg["total_timesteps"] = int(args.total_steps)
            if "lr_horizon_steps" in cfg:
                cfg["lr_horizon_steps"] = min(int(cfg["lr_horizon_steps"]), int(args.total_steps))
            cfg["eval_interval_steps"] = min(int(cfg["eval_interval_steps"]), max(1024, int(args.total_steps) // 2))
        s_dir = (out_dir / f"{args.preset}_s{seed}") if out_dir else None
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
            dst = out_dir / f"best_standalone_{args.preset}.zip"
            shutil.copy2(src, dst)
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
