"""Minimal stand-alone evaluator: load a selected PPO checkpoint and evaluate on MountainCarContinuous-v0."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy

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
        act_cls = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU}[self.vf_act]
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


def normalize_obs(obs: np.ndarray) -> np.ndarray:
    return np.array([(float(obs[0]) + 0.3) / 0.9, float(obs[1]) / 0.07], dtype=np.float32)


def run_episode(model: PPO, env: gym.Env, x0: Optional[float] = None, seed: Optional[int] = None) -> tuple[float, float, int, bool]:
    obs, _ = env.reset(seed=seed)
    if x0 is not None:
        obs = np.array([x0, 0.0], dtype=np.float32)
        env.unwrapped.state = obs.copy()
    init_x = float(obs[0])
    total_reward, length, terminated, done = 0.0, 0, False, False
    while not done:
        act, _ = model.predict(normalize_obs(obs), deterministic=True)
        act = np.clip(np.asarray(act, dtype=np.float32).reshape(1), -1.0, 1.0)
        obs, reward, terminated, truncated, _ = env.step(act)
        total_reward += float(reward)
        length += 1
        done = bool(terminated or truncated)
    return init_x, total_reward, length, bool(terminated)


def evaluate_grid(model: PPO, env: gym.Env, x0_grid: np.ndarray = EVAL_X0) -> dict:
    """Deterministic evaluation across x0_grid (v0 = 0.0) on unmodified MountainCarContinuous-v0."""
    results = [run_episode(model, env, x0=float(x0), seed=i) for i, x0 in enumerate(x0_grid)]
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


def main() -> None:
    default_model = Path(__file__).resolve().parent / "models" / "best_r3_10m.zip"
    parser = argparse.ArgumentParser(description="Load and evaluate a selected MountainCarContinuous PPO checkpoint.")
    parser.add_argument("--model", type=Path, default=default_model, help="Path to saved .zip checkpoint")
    parser.add_argument("--seed", type=int, default=None, help="Optional env reset seed for single-episode mode")
    parser.add_argument("--render", action="store_true", help="Render single-episode rollout")
    parser.add_argument("--grid", action="store_true", help="Evaluate on the canonical 100-pt target grid EVAL_X0")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu", custom_objects={"policy_class": MultiScaleStepPolicy})
    env = gym.make("MountainCarContinuous-v0", render_mode="human" if args.render else None)
    try:
        if args.grid:
            m = evaluate_grid(model, env, EVAL_X0)
            print(
                f"Grid (N={m['n_episodes']}): mean_reward={m['mean_reward']:.4f} "
                f"(std={m['std_reward']:.4f}, min={m['min_reward']:.4f}, max={m['max_reward']:.4f}) | "
                f"success={m['success_rate']*100:.1f}% (timeouts={m['timeout_count']}) | "
                f"mean_length={m['mean_length']:.1f} [{m['min_length']}..{m['max_length']}]"
            )
        else:
            x0, rew, length, ok = run_episode(model, env, seed=args.seed)
            print(f"Episode: init_x={x0:.4f} | reward={rew:.4f} | length={length} | success={ok}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
