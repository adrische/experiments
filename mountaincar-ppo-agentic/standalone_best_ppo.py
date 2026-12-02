"""
Stand-alone reproducible trainer & evaluator for Round-3 MultiScaleStepPolicy PPO
on unmodified Gymnasium MountainCarContinuous-v0 (zero local repository imports).

Usage examples:
  Train & evaluate 10m preset (seed 0):
    python standalone_best_ppo.py --mode train --preset 10m --seeds 0
  Train & evaluate 20m preset (seeds 0, 1, 2):
    python standalone_best_ppo.py --mode train --preset 20m --seeds 0 1 2
  Reload and verify any saved .zip checkpoint on the canonical 100-pt grid:
    python standalone_best_ppo.py --mode eval --model models/best_r3_10m.zip
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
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

GRAVITY = 0.0025
POWER = 0.0015
MAX_EPISODE_STEPS = 999

# Canonical 100 equally spaced initial states (v0 = 0.0) and independent 64-pt validation grid.
EVAL_X0 = np.linspace(-0.6, -0.4, 100, dtype=np.float64)
_VAL_RNG = np.random.default_rng(2026)
VAL_X0 = -0.6 + 0.2 * (np.arange(64) + _VAL_RNG.uniform(0.15, 0.85, size=64)) / 64.0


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


def _count_v_sign_changes(velocities: list[float], eps: float = 1e-9) -> int:
    signs = [1 if v > eps else (-1 if v < -eps else 0) for v in velocities]
    signs = [s for s in signs if s != 0]
    if len(signs) < 2:
        return 0
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def evaluate_policy(
    model: PPO,
    x0_grid: np.ndarray = EVAL_X0,
    return_trajectories: bool = False,
) -> dict:
    """Deterministic evaluation on unmodified MountainCarContinuous-v0 across x0_grid (v0 = 0.0)."""
    env = gym.make("MountainCarContinuous-v0")
    rewards, lengths, costs, successes, vscs, wall_hits = [], [], [], [], [], []
    trajectories = [] if return_trajectories else None

    for idx, x0 in enumerate(x0_grid):
        env.reset(seed=idx)
        state = np.array([x0, 0.0], dtype=np.float32)
        env.unwrapped.state = state.copy()
        obs = state.copy()
        ep_rew, ep_cost, ep_len = 0.0, 0.0, 0
        vs = [float(obs[1])]
        hit_wall = False
        ep_traj = [] if return_trajectories else None
        done, terminated = False, False

        while not done:
            act = model.predict(static_normalize_obs(obs), deterministic=True)[0]
            clipped = np.clip(np.asarray(act, dtype=np.float32).reshape(1), -1.0, 1.0)
            if return_trajectories:
                ep_traj.append((float(obs[0]), float(obs[1]), float(clipped[0])))
            obs, rew, terminated, truncated, _ = env.step(clipped)
            ep_rew += float(rew)
            ep_cost += 0.1 * float(clipped[0] ** 2)
            ep_len += 1
            vs.append(float(obs[1]))
            if float(obs[0]) <= -1.1999:
                hit_wall = True
            done = bool(terminated or truncated)

        if return_trajectories:
            ep_traj.append((float(obs[0]), float(obs[1]), 0.0))
            trajectories.append(ep_traj)

        rewards.append(ep_rew)
        lengths.append(ep_len)
        costs.append(ep_cost)
        successes.append(bool(terminated))
        vscs.append(_count_v_sign_changes(vs))
        wall_hits.append(bool(hit_wall))

    env.close()
    rews_a = np.asarray(rewards, dtype=np.float64)
    lens_a = np.asarray(lengths, dtype=np.float64)
    succ_a = np.asarray(successes, dtype=bool)
    vsc_a = np.asarray(vscs, dtype=np.float64)
    out = {
        "n_episodes": int(len(x0_grid)),
        "mean_reward": float(np.mean(rews_a)),
        "std_reward": float(np.std(rews_a)),
        "min_reward": float(np.min(rews_a)),
        "max_reward": float(np.max(rews_a)),
        "success_rate": float(np.mean(succ_a)),
        "timeout_count": int(np.sum(~succ_a)),
        "mean_length": float(np.mean(lens_a)),
        "min_length": int(np.min(lens_a)),
        "max_length": int(np.max(lens_a)),
        "mean_action_cost": float(np.mean(costs)),
        "mean_oscillations": float(np.mean(vsc_a) / 2.0),
        "left_wall_hit_rate": float(np.mean(wall_hits)),
        "rewards": [float(r) for r in rews_a],
        "lengths": [int(l) for l in lens_a],
        "successes": [bool(s) for s in succ_a],
    }
    if return_trajectories:
        out["trajectories"] = trajectories
    return out


def analyze_policy(model: PPO, eval_metrics: Optional[dict] = None) -> dict:
    """Compute Phase-1/Phase-2 cost split, fixed point x*, escape slope dmu/dv, and step ratio."""
    if eval_metrics is None or "trajectories" not in eval_metrics:
        eval_metrics = evaluate_policy(model, EVAL_X0, return_trajectories=True)

    p1_costs, p2_costs, impact_vs = [], [], []
    for i, traj in enumerate(eval_metrics["trajectories"]):
        if not eval_metrics["successes"][i]:
            continue
        xs = np.array([p[0] for p in traj])
        vs = np.array([p[1] for p in traj])
        acts = np.array([p[2] for p in traj[:-1]])
        sc = 0.1 * (acts ** 2)
        idx_min = int(np.argmin(xs[:-1]))
        p1_costs.append(float(sc[:idx_min].sum()))
        p2_costs.append(float(sc[idx_min:].sum()))
        wh = np.where(xs[1:] <= -1.1999)[0]
        if len(wh) > 0:
            impact_vs.append(
                max(abs(float(vs[k]) + float(acts[k]) * POWER - GRAVITY * math.cos(3.0 * float(xs[k]))) for k in wh)
            )
        else:
            impact_vs.append(0.0)

    def mu_raw(x: float, v: float) -> float:
        obs = static_normalize_obs(np.array([x, v], dtype=np.float32))
        return float(np.clip(model.predict(obs, deterministic=True)[0][0], -1.0, 1.0))

    xs_fine = np.linspace(-0.6, -0.4, 2001)
    f_vals, dmu_dv_vals = [], []
    eps_v = 1e-4
    for x in xs_fine:
        f_vals.append(POWER * mu_raw(float(x), 0.0) - GRAVITY * math.cos(3.0 * float(x)))
        dmu_dv_vals.append((mu_raw(float(x), eps_v) - mu_raw(float(x), -eps_v)) / (2.0 * eps_v))
    idx_fp = int(np.argmin(np.abs(np.asarray(f_vals))))
    x_fp = float(xs_fine[idx_fp])
    dmu_dv = float(dmu_dv_vals[idx_fp])
    a_010 = 0.5 * (abs(mu_raw(x_fp, 0.010)) + abs(mu_raw(x_fp, -0.010)))
    a_025 = 0.5 * (abs(mu_raw(x_fp, 0.025)) + abs(mu_raw(x_fp, -0.025)))
    step_ratio = dmu_dv / max(a_010 / 0.010, 1e-6)

    return {
        "mean_reward": eval_metrics["mean_reward"],
        "std_reward": eval_metrics["std_reward"],
        "success_rate": eval_metrics["success_rate"],
        "timeout_count": eval_metrics["timeout_count"],
        "mean_length": eval_metrics["mean_length"],
        "min_length": eval_metrics["min_length"],
        "max_length": eval_metrics["max_length"],
        "length_spread": int(eval_metrics["max_length"] - eval_metrics["min_length"]),
        "mean_oscillations": eval_metrics["mean_oscillations"],
        "phase1_cost_mean": float(np.mean(p1_costs)) if p1_costs else float("nan"),
        "phase2_cost_mean": float(np.mean(p2_costs)) if p2_costs else float("nan"),
        "wall_impact_v_mean": float(np.mean(impact_vs)) if impact_vs else float("nan"),
        "fixed_point_x": x_fp,
        "dmu_dv_at_fp": dmu_dv,
        "abs_a_010": float(a_010),
        "abs_a_025": float(a_025),
        "step_ratio": float(step_ratio),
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

        def _cos_sched(prog_rem: float) -> float:
            frac = 0.5 * (1.0 - math.cos(math.pi * float(prog_rem)))
            return lr0 * (min_frac + (1.0 - min_frac) * frac)

        return _cos_sched
    raise ValueError(f"Unsupported lr_schedule: {cfg['lr_schedule']}")


class StandaloneCallback(BaseCallback):
    """Enforces wall-clock time budget (if > 0) and periodic independent VAL_X0 checkpointing."""

    def __init__(self, time_budget_s: float, eval_interval_steps: int, save_dir: Optional[Path]):
        super().__init__(0)
        self.time_budget_s = float(time_budget_s)
        self.eval_interval_steps = int(eval_interval_steps)
        self.save_dir = save_dir
        self.t_start = 0.0
        self.next_eval_step = self.eval_interval_steps
        self.best_val_reward = -1e9
        self.best_step = 0
        self.best_policy_state = None
        self.history: list[dict] = []

    def _on_training_start(self) -> None:
        self.t_start = time.perf_counter()

    def _on_step(self) -> bool:
        elapsed = time.perf_counter() - self.t_start
        if self.num_timesteps >= self.next_eval_step:
            self.next_eval_step += self.eval_interval_steps
            m = evaluate_policy(self.model, x0_grid=VAL_X0, return_trajectories=False)
            std = float(self.model.policy.log_std.exp().mean().item())
            rec = {
                "timesteps": int(self.num_timesteps),
                "wall_sec": float(elapsed),
                "val_reward": m["mean_reward"],
                "val_succ": m["success_rate"],
                "val_len": m["mean_length"],
                "policy_std": std,
            }
            self.history.append(rec)
            if m["mean_reward"] > self.best_val_reward:
                self.best_val_reward = m["mean_reward"]
                self.best_step = int(self.num_timesteps)
                self.best_policy_state = copy.deepcopy(self.model.policy.state_dict())
                if self.save_dir is not None:
                    self.save_dir.mkdir(parents=True, exist_ok=True)
                    self.model.save(self.save_dir / "best_model")
        return True if self.time_budget_s <= 0.0 else (elapsed < self.time_budget_s)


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
    if preset == "10m":
        cfg.update(
            total_timesteps=4_500_000,
            time_budget_s=540.0,
            eval_interval_steps=281_250,
            lr_schedule="cosine",
            lr_min_frac=0.05,
            target_kl=None,
        )
    elif preset == "20m":
        cfg.update(
            total_timesteps=9_000_000,
            time_budget_s=1200.0,
            eval_interval_steps=400_000,
            lr_schedule="exp_steps",
            lr_min_frac=0.08,
            lr_half_life_steps=2_000_000,
            target_kl=0.01,
        )
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return cfg


def train_and_evaluate(cfg: Dict[str, Any], save_dir: Optional[Path]) -> Dict[str, Any]:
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

    cb = StandaloneCallback(
        time_budget_s=float(cfg["time_budget_s"]),
        eval_interval_steps=int(cfg["eval_interval_steps"]),
        save_dir=save_dir,
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(cfg["total_timesteps"]), callback=cb)
    train_sec = time.perf_counter() - t0
    actual_steps = int(model.num_timesteps)
    final_std = float(model.policy.log_std.exp().mean().item())
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save(save_dir / "final_model")

    final_eval = evaluate_policy(model, EVAL_X0, return_trajectories=True)
    final_forensics = analyze_policy(model, final_eval)
    best_forensics = None
    best_std = final_std
    if cb.best_policy_state is not None:
        model.policy.load_state_dict(cb.best_policy_state)
        best_std = float(model.policy.log_std.exp().mean().item())
        best_eval = evaluate_policy(model, EVAL_X0, return_trajectories=True)
        best_forensics = analyze_policy(model, best_eval)

    venv.close()
    return {
        "name": f"{cfg['preset']}_s{seed}",
        "config": cfg,
        "train_sec": float(train_sec),
        "actual_timesteps": actual_steps,
        "fps": float(actual_steps / max(train_sec, 1e-6)),
        "final_std": final_std,
        "best_step": int(cb.best_step),
        "best_std": best_std,
        "final_forensics": final_forensics,
        "best_forensics": best_forensics,
        "history": cb.history,
    }


def _fmt(f: dict) -> str:
    return (
        f"rew={f['mean_reward']:.4f} succ={f['success_rate']*100:.1f}% "
        f"len={f['mean_length']:.1f} [{f['min_length']}..{f['max_length']}] "
        f"osc={f['mean_oscillations']:.2f} | P1={f['phase1_cost_mean']:.4f} P2={f['phase2_cost_mean']:.4f} | "
        f"dmu/dv={f['dmu_dv_at_fp']:.1f} step_ratio={f['step_ratio']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stand-alone Round-3 MultiScaleStep PPO trainer & evaluator")
    parser.add_argument("--mode", choices=["train", "eval"], required=True)
    parser.add_argument("--preset", choices=["10m", "20m"], default="10m")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--time-budget", type=float, default=None, help="Override wall-clock seconds (0 = step-only)")
    parser.add_argument("--total-steps", type=int, default=None, help="Override total_timesteps")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save model checkpoints")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON path for compact results")
    parser.add_argument("--model", type=str, default=None, help="Model .zip path for --mode eval")
    args = parser.parse_args()

    if args.mode == "eval":
        if not args.model:
            raise SystemExit("--model is required with --mode eval")
        torch.set_num_threads(1)
        try:
            mdl = PPO.load(args.model, device="cpu")
        except Exception:
            mdl = PPO.load(args.model, device="cpu", custom_objects={"policy_class": MultiScaleStepPolicy})
        f = analyze_policy(mdl)
        print(f"EVAL {args.model}: {_fmt(f)}")
        return

    out_dir = Path(args.out_dir) if args.out_dir else None
    results = []
    for seed in args.seeds:
        cfg = get_preset_config(args.preset, seed)
        if args.time_budget is not None:
            cfg["time_budget_s"] = float(args.time_budget)
        if args.total_steps is not None:
            cfg["total_timesteps"] = int(args.total_steps)
            cfg["eval_interval_steps"] = min(int(cfg["eval_interval_steps"]), max(1024, int(args.total_steps) // 2))
        s_dir = (out_dir / f"{args.preset}_s{seed}") if out_dir else None
        r = train_and_evaluate(cfg, s_dir)
        results.append(r)
        print(
            f"\n=== {r['name']}: {r['actual_timesteps']} steps ({r['train_sec']:.1f}s, {r['fps']:.0f} fps, std={r['final_std']:.4f}, best_step={r['best_step']}) ===\n"
            f"  FINAL: {_fmt(r['final_forensics'])}\n"
            f"  BEST : {_fmt(r['best_forensics'])}",
            flush=True,
        )

    if out_dir is not None and len(results) > 0:
        best_r = max(results, key=lambda x: x["best_forensics"]["mean_reward"])
        src = out_dir / best_r["name"] / "best_model.zip"
        if src.exists():
            shutil.copy2(src, out_dir / f"best_standalone_{args.preset}.zip")

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved compact summary JSON -> {p}")


if __name__ == "__main__":
    main()
