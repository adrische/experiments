This is an extract of the attempt of agentically improving upon the RL Zoo baseline for PPO on MountainCarContinuous-v0 to see what PPO can reach.

The best result gives on `np.linspace(-0.6, -0.4, 100)`:

```python
>>> python run_best_model.py --grid
Grid (N=100): mean_reward=99.4037 | success=100.0% | mean_length=691.4 [577..950]
```

Limitations:
- overfit to evaluation range: something like `np.linspace(-0.59, -0.41, 100)` in `run_best_model.py` finds one time-out trajectory (mean reward ~ 98)
- fairly environment specific... e.g., a priory linear scaling of observations using enviroment specification and no use of running scaling statistics
- the trained agent is selected as best training checkpoint


Code (minimum self-contained and human-readable files):

- `run_best_model.py` Inference only (~100 lines)

- `standalone_best_ppo.py` Train (~600 lines)

The rest of the code + data generated is intentionally missing (has not been reviewed, but can be shared if interested).

The code and experiments where fully conducted by Google Antigravity + Gemini 4 Neon High Orchestrator.

The prompts were:


1. > Improve the performance of gym mountaincar continuous using sb3 ppo. the baseline is given by rlzoo, and a theoretical upper bound is given by a two-phase policy that uses as many oscillations in (x,v) space as possible (with out timing out) to reach the left wall, then reach the goal with the least amount of force applied. this gives average reward ~99.5+ . evaluate average reward on 100 equally spaced points of the initial sample space. try to get as high as possible average reward. training is limited to cpu, and limited to 10 minutes per training (from randomly initialized agent). the goal is to discover new insights into the behaviour of ppo on this problem, and use them to improve evaluation performance.

2. > ok continue. the goal is to discover new insights into the behaviour of ppo on this problem, and use them to improve evaluation performance.

3. > it seems to me that there is still a gap to the theoretically optimum policy, maybe not as much in terms of reward, but qualitatively, as the mean episode length is much less than 1000. this seems because an optimal phase 1 policy has more oscillations. this could be achieved by a lower action. does this have to do anything with how state-dependent action works here?

4. > This seems as if a different (larger? any architecture with step functions? piece-wise linear functions? ) policy network would be more able to model non-smooth (x,v) -> action mapping, together with some changes to exploration noise (maybe "noise of noise" sometimes more, sometimes less exploration)

5. > Ok, continue the analysis in this direction. continue in a new folder/commit. If it helps, explore how relaxing the 10 min constraint helps. the solution or the approaches should not be overly specific to this problem/env, they should have some chance of broader applicability. continue until there is a solution that improves the average episode length and average return.

6. > `@[plots/r3_ablations.png]` here, both the mean reward and the episode length of the right-most "round 3 20m ms-step exp (3-seed)" are higher than for "round 3 10m multiscalestep (3-seed)", while the escape slope is lower. how does this fit together? i had thought that a more spiky policy around x* ~ -pi/6 would be better?

7. > aha, this also has to do with the environment being discrete, and cost is measured per-step. to a cannot be too high (even if only for one step) either

8. > can you 1) collect all the code necessary to reproduce and evaluate / verify the best solution in one stand-alone file (and only the necessary code) 2) check that it gives the same results as reported before 3) analyse additional seeds

9. > can you summarize the key improvements over baseline rlzoo ppo

10. > can you produce a readme.md with this summary

---

Slightly modified extract of the automatically generated readme below (there are some broken references as I only uploaded minimum code to reproduce the result):

## Key Improvements Over Baseline RL Zoo3 PPO

Relative to the official RL Baselines3 Zoo PPO hyperparameters, seven domain-agnostic changes drive the gain from `21.28` (`54.6%`) / `68.37` (`87.7%`) up to `99.19–99.40` (`100%`):

1. **Undiscounted Finite-Horizon Credit Assignment (`gamma=1.0`, `gae_lambda=0.998`, `FiniteHorizonWrapper`, `n_steps=1024`)**
   - *Baseline*: `gamma=0.9999`, `gae_lambda=0.9`, `n_steps=8`, and standard `TimeLimit` truncation bootstrapping. Effective credit horizon is ~8–10 steps—far too short to propagate the terminal `+100` goal reward across a 600–800 step spiral, while discounting (`γ < 1`) and `TimeLimit` bootstrapping artificially penalize longer low-force spirals.
   - *Fix*: `gamma=1.0`, `gae_lambda=0.998`, `n_steps=1024` (full-episode rollouts), and `FiniteHorizonWrapper` (treating `t=999` truncation as true termination with zero terminal bootstrap).

2. **Throughput & Rollout Batch Scaling (`n_envs=16`, `DummyVecEnv`, `torch.set_num_threads(1)`)**
   - *Baseline*: `n_envs=1, n_steps=8` runs an optimizer update every 8 transitions (~`120k` steps in 10 min on CPU).
   - *Fix*: `16` vectorized envs × `1024` steps (`16,384` transitions per update) with single-threaded PyTorch (`~6,000–8,000 fps` on CPU), delivering ~30× more experience (`3.7M` steps in 9 min, `9.0M` steps in 19 min) within the same CPU budget.

3. **Stationary Scaling Instead of `VecNormalize` (`StaticObsNormWrapper` + `RewardScaleWrapper(0.01)`)**
   - *Baseline*: `VecNormalize(norm_obs=True, norm_reward=True)` shifts running observation statistics and rescales/clips returns as episode lengths grow from `100` to `700+` steps, distorting value targets when the policy return spread narrows to `[99.1, 99.4]`.
   - *Fix*: Deterministic static scaling into `~[-1, 1]^2` and constant `0.01` reward scaling keep value targets completely stationary.

4. **Diagonal Gaussian Exploration Without `gSDE` or Entropy Floor (`use_sde=False`, `ent_coef=0.0`, `log_std_init=-0.5`)**
   - *Baseline*: `use_sde=True`, `log_std_init=-3.29` (`σ ≈ 0.037`), `ent_coef=0.00429`. Small initial `σ` with `gSDE` hurts early goal discovery (`54.6%` succ at `20k`) and causes premature mode lock-in, while `ent_coef > 0` prevents exploration noise `σ` from annealing—imposing an implicit `0.1 · σ²` per-step cost penalty that blocks long spirals.
   - *Fix*: Diagonal Gaussian starting at `log_std_init=-0.5` (`σ ≈ 0.61`, ensuring immediate goal discovery) with `ent_coef=0.0`, allowing `σ` to anneal smoothly to `0.02–0.05`.

5. **Asymmetric Sharp Critic (`[128, 128] SiLU`, `vf_coef=1.0`, `ortho_init=True`)**
   - *Baseline*: Symmetric `[64, 64] Tanh` actor/critic with `vf_coef=0.19` and `ortho_init=False`.
   - *Fix*: Decoupling a larger, sharper `[128, 128] SiLU` critic (`vf_coef=1.0`, orthogonal initialization; `+1.93` reward over symmetric MLP in 300s ablations) resolves subtle `0.01`-scale return differences across long spirals.

6. **Multi-Scale Monotonic Step Actor (`MultiScaleStepPolicy`, `scales=(1.0, 5.0, 25.0)`)**
   - *Baseline*: Single-scale `[64, 64] Tanh` actor suffers from spectral bias—lowering outer-loop force to extend episode length drags down the equilibrium escape slope `dμ/dv(x*, 0)` near `x* ≈ -π/6`, triggering deterministic timeouts whenever `dμ/dv` drops below `~15.5`.
   - *Fix*: Layer 1 uses three parallel `Tanh` banks at scales `(1.0, 5.0, 25.0)` with biases uniformly tiling `[-1, 1]^d` and softly scaled head weights (`0.3x` / `0.1x`). Unlike oscillatory Fourier features, high-gain `Tanh` saturates flat (`±1`) away from its switching hyperplane, allowing PPO to synthesize a **small-amplitude, sharp step near `v = 0`** (`dμ/dv ≈ 20–40`, compressing episode-length spread) paired with **flat, minimal force (`|a| ≈ 0.09–0.12`)** on outer oscillations.

7. **Budget-Invariant Learning Rate Schedule & Stratified Validation (`exp_steps`, `target_kl=0.01`, 64-pt `VAL_X0`)**
   - *Baseline*: Constant small `lr=7.77e-5`, `clip_range=0.1`, no validation checkpointing.
   - *Fix*: `lr=1e-3`, `clip_range=0.2`, `max_grad_norm=0.5` with cosine decay (`10m`) or budget-invariant exponential decay (`lr_half_life=2M`, `target_kl=0.01` for `20m` so extended budgets do not over-drive `25x` weights early), paired with 64 stratified independent validation states (`VAL_X0`) to checkpoint the highest-return safe policy before late-training horizon-cliff drift.