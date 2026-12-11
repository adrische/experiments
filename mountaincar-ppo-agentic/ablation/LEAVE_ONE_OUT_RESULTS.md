# Study B: Leave-One-Out (Subtractive) Ablation Results (`MultiScaleStepPolicy` PPO)

Zero-leakage Study B ablation conducted strictly according to [`ABLATION_STUDY.md`](ABLATION_STUDY.md) by calling [`standalone_best_ppo.py`](standalone_best_ppo.py) and [`run_best_model.py`](run_best_model.py) unmodified.

## Protocol & Compute Summary

- **Environment & Packages:** Python `3.14.4`, `torch 2.15.0+cpu`, `gymnasium 1.4.0`, `stable-baselines3 2.9.2` (`/home/adrian/Documents/mountaincar-naive-agy/.venv/bin/python`).
- **Threading & Concurrency:** At most `7` concurrent single-threaded processes (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- **Disjoint LR Tuning:** Half-decade 3-point grid (with at most 1-step boundary extension per `VAL_X0` slope rule) evaluated on **disjoint seeds `10, 11`** using `VAL_X0` (`1,000` stratified points, RNG seed `2026`).
- **Reporting Seeds:** Fresh seeds **`0, 1, 2`** trained at frozen selected LRs. Cross-seed `Mean ± SD` uses sample standard deviation (`n=3`, `ddof=1`).
- **Held-out Test (`EVAL_X0`):** `100`-point canonical grid (`np.linspace(-0.6, -0.4, 100)`) via `run_best_model.py --grid`, executed strictly once after all training and LR selections were frozen (`VecNormalize` checkpoints automatically matched with `*_vecnorm.pkl`).

---

## 1. Primary Study B Results (`EVAL_X0` Held-Out Test & `VAL_X0` Audit)

| Variant | Tuned LR | Total Steps | VAL_X0 Best Mean (Succ%) | EVAL_X0 Best Mean ± SD | EVAL_X0 Seeds `[s0, s1, s2]` | EVAL_X0 Succ% (Timeouts/300) | EVAL_X0 Min (Mean / Global) | EVAL_X0 Final Mean ± SD (Succ%) | EVAL_X0 Mean Len `[min..max]` | Best-of-3 Winner (`EVAL_X0`) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Full` (Reference) | `1e-3` (fixed) | `5.2M` | 99.34 (100.0%) | 99.34 ± 0.08 | `[99.34, 99.26, 99.42]` | 100.0% (0/300) | 99.20 / 99.14 | 98.70 ± 0.49 (99.3%) | 596.8 `[412..871]` | s2: 99.42 (100%) |
| `Full \ C2` (`-StaticNorm`) | `3e-4` (tuned) | `5.2M` | 98.88 (100.0%) | 98.88 ± 0.27 | `[98.59, 98.91, 99.13]` | 100.0% (0/300) | 98.63 / 98.22 | 98.61 ± 0.29 (99.7%) | 330.2 `[177..759]` | s2: 99.13 (100%) |
| `Full \ C3a` (`-FiniteHorizon`) | `1e-3` (tuned) | `5.2M` | 99.34 (100.0%) | 99.34 ± 0.04 | `[99.37, 99.35, 99.30]` | 100.0% (0/300) | 99.22 / 99.17 | 99.36 ± 0.04 (100.0%) | 590.9 `[485..820]` | s0: 99.37 (100%) |
| `Full \ C3b` (`-Gamma1/GAE`) | `3e-4` (tuned) | `5.2M` | 64.82 (66.7%) | 64.82 ± 56.13 | `[97.09, -0.00, 97.36]` | 66.7% (100/300) | 64.16 / -0.00 | 64.81 ± 56.14 (66.7%) | 427.0 `[86..999]` | s2: 97.36 (100%) |
| `Full \ C3b_gamma` (`-Gamma1`, `gamma=0.9999`) | `1e-3` (tuned) | `5.2M` | 98.12 (100.0%) | 98.12 ± 0.06 | `[98.15, 98.16, 98.06]` | 100.0% (0/300) | 97.56 / 97.47 | 98.12 ± 0.05 (100.0%) | 157.2 `[129..189]` | s1: 98.16 (100%) |
| `Full \ C3b_lambda` (`-GAE0.998`, `gae_lambda=0.9`) | `3e-4` (tuned) | `5.2M` | 65.79 (66.7%) | 65.79 ± 56.98 | `[98.76, -0.00, 98.62]` | 66.7% (100/300) | 65.45 / -0.00 | 65.80 ± 56.99 (66.7%) | 607.1 `[248..999]` | s0: 98.76 (100%) |
| `Full \ C4` (`-SiLU-Critic`) | `1e-3` (tuned) | `5.2M` | 99.35 (100.0%) | 99.35 ± 0.03 | `[99.33, 99.34, 99.38]` | 100.0% (0/300) | 99.19 / 99.16 | 97.76 ± 0.62 (98.3%) | 594.2 `[488..965]` | s2: 99.38 (100%) |
| `Full \ C5` (`-MultiScaleActor`) | `1e-3` (tuned) | `5.2M` | 99.22 (100.0%) | 99.22 ± 0.06 | `[99.16, 99.21, 99.28]` | 100.0% (0/300) | 99.10 / 99.03 | 97.97 ± 0.57 (98.7%) | 516.1 `[409..962]` | s2: 99.28 (100%) |
| `Full \ C5` (`scales=(1,1,1)` ctrl) | `3e-3` (tuned) | `5.2M` | 99.08 (100.0%) | 99.07 ± 0.08 | `[99.06, 99.00, 99.16]` | 100.0% (0/300) | 98.90 / 98.78 | 96.93 ± 0.61 (97.7%) | 465.7 `[327..784]` | s2: 99.16 (100%) |
| `Full \ C6a` (`-CosineSched`) | `3e-4` (tuned) | `5.2M` | 99.20 (100.0%) | 99.20 ± 0.07 | `[99.18, 99.28, 99.15]` | 100.0% (0/300) | 99.09 / 99.05 | 98.61 ± 0.58 (99.3%) | 499.3 `[333..796]` | s1: 99.28 (100%) |
| `Full \ C6b` (`-PolishingTail`) | `1e-3` (fixed) | `4.5M` | 99.31 (100.0%) | 99.31 ± 0.13 | `[99.34, 99.17, 99.42]` | 100.0% (0/300) | 99.16 / 99.03 | 98.31 ± 1.70 (99.0%) | 582.2 `[336..871]` | s2: 99.42 (100%) |
| `Full \ C7` (`-ValSelection`) | `1e-3` (fixed) | `5.2M (post-hoc)` | 98.43 (99.1%) | 98.70 ± 0.49 | `[98.38, 99.26, 98.46]` | 99.3% (2/300) | 32.78 / -0.40 | 98.70 ± 0.49 (99.3%) | 651.5 `[412..999]` | s1: 99.26 (100%) |
| `Full \ C7` (`64-pt VAL_X0` ctrl) | `1e-3` (fixed) | `5.2M` | 99.37 (100.0%) | 99.37 ± 0.10 | `[99.40, 99.26, 99.45]` | 100.0% (0/300) | 99.25 / 99.14 | 98.70 ± 0.49 (99.3%) | 635.3 `[412..950]` | s2: 99.45 (100%) |
| `Full \ ent0` (`ent=0.00429` opt) | `1e-3` (fixed) | `5.2M` | 98.94 (100.0%) | 98.94 ± 0.65 | `[99.33, 98.19, 99.30]` | 100.0% (0/300) | 98.69 / 97.68 | 97.98 ± 1.47 (99.0%) | 448.8 `[137..901]` | s0: 99.33 (100%) |

> **Note on `Full \ C7 (64-pt VAL_X0)`:** Its `VAL_X0 Best Mean` column above reflects selection on its `64`-pt grid; see Section 4 below for the post-hoc `1,000`-pt `VAL_X0` audit.

---

## 2. Leave-One-Out Deltas vs. `Full`

| Variant | Δ EVAL_X0 Best Mean | Δ EVAL_X0 Succ% | Δ EVAL_X0 Final Mean | Δ Mean Len | Hypothesis Tested |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Full` (Reference) | `0.00` (ref) | `0.0%` | `0.00` | `0.0` | Full reference recipe (`4.5M` cosine `1e-3 -> 5e-5` + `700k` polishing tail). |
| `Full \ C2` (`-StaticNorm`) | `-0.46` | `+0.0%` | `-0.09` | `-266.6` | Impact of stationary obs/reward scaling vs. running `VecNormalize(obs, rew)`. |
| `Full \ C3a` (`-FiniteHorizon`) | `+0.00` | `+0.0%` | `+0.67` | `-5.9` | Impact of eliminating artificial terminal bootstrapping at step 999. |
| `Full \ C3b` (`-Gamma1/GAE`) | `-34.52` | `-33.3%` | `-33.88` | `-169.9` | Impact of undiscounted long-horizon credit assignment (`gamma=1.0, gae=0.998`). |
| `Full \ C3b_gamma` (`-Gamma1`, `gamma=0.9999`) | `-1.22` | `+0.0%` | `-0.58` | `-439.7` | Isolates undiscounted returns (`gamma=1.0` vs. `0.9999`) while keeping `gae_lambda=0.998`. |
| `Full \ C3b_lambda` (`-GAE0.998`, `gae_lambda=0.9`) | `-33.55` | `-33.3%` | `-32.90` | `+10.3` | Isolates long-horizon GAE (`gae_lambda=0.998` vs. `0.9`) while keeping `gamma=1.0`. |
| `Full \ C4` (`-SiLU-Critic`) | `+0.01` | `+0.0%` | `-0.94` | `-2.6` | Value of wider `SiLU` critic (`[128,128]` `SiLU` vs. `[64,64]` `Tanh`). |
| `Full \ C5` (`-MultiScaleActor`) | `-0.12` | `+0.0%` | `-0.73` | `-80.7` | Value of `_MultiScaleStepActor` step banks vs. plain `[64,64]` `Tanh` MLP. |
| `Full \ C5` (`scales=(1,1,1)` ctrl) | `-0.27` | `+0.0%` | `-1.77` | `-131.1` | Parameter-matched multi-scale control (`scales=(1,1,1)` vs. `(1,5,25)`). |
| `Full \ C6a` (`-CosineSched`) | `-0.14` | `+0.0%` | `-0.09` | `-97.5` | Value of cosine LR annealing vs. constant LR across `5.2M` steps. |
| `Full \ C6b` (`-PolishingTail`) | `-0.03` | `+0.0%` | `-0.38` | `-14.6` | Marginal value of the `4.5M -> 5.2M` constant `5e-5` polishing tail. |
| `Full \ C7` (`-ValSelection`) | `-0.64` | `-0.7%` | `+0.00` | `+54.7` | Value of `VAL_X0` early stopping (`best_model` vs. `final_model`). |
| `Full \ C7` (`64-pt VAL_X0` ctrl) | `+0.03` | `+0.0%` | `+0.00` | `+38.4` | Value of dense `1,000`-pt `VAL_X0` grid vs. coarser `64`-pt validation grid. |
| `Full \ ent0` (`ent=0.00429` opt) | `-0.40` | `+0.0%` | `-0.71` | `-148.0` | Whether RL-Zoo entropy regularization (`0.00429`) prevents low-energy convergence. |

---

## 3. LR Tuning Grid Audit (Disjoint Seeds `10, 11` on `VAL_X0` Only)

| Variant | Initial Grid | Tested LRs & Per-Seed `VAL_X0` `[s10, s11]` (Mean Succ%) | Boundary Extension | Selected LR |
| :--- | :--- | :--- | :--- | :---: |
| `Full \ C2` (`-StaticNorm`) | `{3e-4, 1e-3, 3e-3}` | **1e-4**: `[99.16 (100%), 98.20 (100%)]` (mean succ `100.0%`)<br>**3e-4**: `[99.16 (100%), 99.10 (100%)]` (mean succ `100.0%`)<br>**1e-3**: `[98.51 (100%), 98.53 (100%)]` (mean succ `100.0%`)<br>**3e-3**: `[98.90 (100%), 98.50 (100%)]` (mean succ `100.0%`) | `lower -> 1e-4` (Lower edge 3e-4 strictly best (succ=100.00%, rew=99.13, fails=0 vs mid 1e-3 succ=100.00%, rew=98.52, fails=0).) | `3e-4` |
| `Full \ C3a` (`-FiniteHorizon`) | `{3e-4, 1e-3, 3e-3}` | **3e-4**: `[99.20 (100%), 99.17 (100%)]` (mean succ `100.0%`)<br>**1e-3**: `[99.28 (100%), 99.41 (100%)]` (mean succ `100.0%`)<br>**3e-3**: `[98.18 (100%), 99.13 (100%)]` (mean succ `100.0%`) | No | `1e-3` |
| `Full \ C3b` (`-Gamma1/GAE`) | `{3e-4, 1e-3, 3e-3}` | **1e-4**: `[97.98 (100%), -0.00 (0%)]` (mean succ `50.0%`)<br>**3e-4**: `[98.65 (100%), -0.00 (0%)]` (mean succ `50.0%`)<br>**1e-3**: `[-0.00 (0%), -0.01 (0%)]` (mean succ `0.0%`)<br>**3e-3**: `[-0.07 (0%), -0.04 (0%)]` (mean succ `0.0%`) | `lower -> 1e-4` (Lower edge 3e-4 strictly best (succ=50.00%, rew=49.33, fails=0 vs mid 1e-3 succ=0.00%, rew=-0.00, fails=0).) | `3e-4` |
| `Full \ C3b_gamma` (`-Gamma1`, `gamma=0.9999`) | `{3e-4, 1e-3, 3e-3}` | **3e-4**: `[98.04 (100%), 98.04 (100%)]` (mean succ `100.0%`)<br>**1e-3**: `[98.35 (100%), 98.13 (100%)]` (mean succ `100.0%`)<br>**3e-3**: `[98.12 (100%), 98.15 (100%)]` (mean succ `100.0%`) | No | `1e-3` |
| `Full \ C3b_lambda` (`-GAE0.998`, `gae_lambda=0.9`) | `{3e-4, 1e-3, 3e-3}` | **1e-4**: `[98.34 (100%), -0.00 (0%)]` (mean succ `50.0%`)<br>**3e-4**: `[98.95 (100%), -0.00 (0%)]` (mean succ `50.0%`)<br>**1e-3**: `[-0.02 (0%), -0.19 (0%)]` (mean succ `0.0%`)<br>**3e-3**: `[-61.64 (8%), -0.10 (0%)]` (mean succ `3.8%`) | `lower -> 1e-4` (Lower edge 3e-4 strictly best (succ=50.00%, rew=49.47, fails=0 vs mid 1e-3 succ=0.00%, rew=-0.10, fails=0).) | `3e-4` |
| `Full \ C4` (`-SiLU-Critic`) | `{3e-4, 1e-3, 3e-3}` | **3e-4**: `[99.11 (100%), 99.10 (100%)]` (mean succ `100.0%`)<br>**1e-3**: `[99.28 (100%), 99.31 (100%)]` (mean succ `100.0%`)<br>**3e-3**: `[98.37 (100%), 99.29 (100%)]` (mean succ `100.0%`) | No | `1e-3` |
| `Full \ C5` (`-MultiScaleActor`) | `{3e-4, 1e-3, 3e-3}` | **3e-4**: `[99.10 (100%), 99.12 (100%)]` (mean succ `100.0%`)<br>**1e-3**: `[99.15 (100%), 99.22 (100%)]` (mean succ `100.0%`)<br>**3e-3**: `[99.17 (100%), 99.11 (100%)]` (mean succ `100.0%`) | No | `1e-3` |
| `Full \ C5` (`scales=(1,1,1)` ctrl) | `{3e-4, 1e-3, 3e-3}` | **3e-4**: `[99.10 (100%), 99.15 (100%)]` (mean succ `100.0%`)<br>**1e-3**: `[99.12 (100%), 99.20 (100%)]` (mean succ `100.0%`)<br>**3e-3**: `[99.12 (100%), 99.25 (100%)]` (mean succ `100.0%`)<br>**1e-2**: `[99.03 (100%), 98.20 (100%)]` (mean succ `100.0%`) | `upper -> 1e-2` (Upper edge 3e-3 strictly best (succ=100.00%, rew=99.19 vs mid 1e-3 succ=100.00%, rew=99.16).) | `3e-3` |
| `Full \ C6a` (`-CosineSched`) | `{1e-4, 3e-4, 1e-3}` | **1e-4**: `[99.18 (100%), 99.16 (100%)]` (mean succ `100.0%`)<br>**3e-4**: `[99.30 (100%), 99.21 (100%)]` (mean succ `100.0%`)<br>**1e-3**: `[99.12 (100%), 99.08 (100%)]` (mean succ `100.0%`) | No | `3e-4` |

---

## 4. Validation & Compute Audit

| Variant | Selected LR | `VAL_X0` Mean ± SD (Succ%) | `best_step` Mean `[min..max]` | Total Steps | Wall-Clock / Seed (7-way parallel) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Full` (Reference) | `1e-3` | 99.34 ± 0.08 (100.0%) | 4,267,957 `[3,093,760..5,210,112]` | `5,200,000` | 1711.6s (28.5m) |
| `Full \ C2` (`-StaticNorm`) | `3e-4` | 98.88 ± 0.27 (100.0%) | 4,785,909 `[3,937,504..5,210,112]` | `5,200,000` | 1590.9s (26.5m) |
| `Full \ C3a` (`-FiniteHorizon`) | `1e-3` | 99.34 ± 0.04 (100.0%) | 4,736,709 `[4,218,752..5,210,112]` | `5,200,000` | 1554.4s (25.9m) |
| `Full \ C3b` (`-Gamma1/GAE`) | `3e-4` | 64.82 ± 56.13 (66.7%) | 3,754,661 `[843,760..5,210,112]` | `5,200,000` | 1637.5s (27.3m) |
| `Full \ C3b_gamma` (`-Gamma1`, `gamma=0.9999`) | `1e-3` | 98.12 ± 0.06 (100.0%) | 4,361,712 `[2,812,512..5,210,112]` | `5,200,000` | 1364.2s (22.7m) |
| `Full \ C3b_lambda` (`-GAE0.998`, `gae_lambda=0.9`) | `3e-4` | 65.79 ± 56.98 (66.7%) | 3,986,709 `[1,687,504..5,210,112]` | `5,200,000` | 1406.7s (23.4m) |
| `Full \ C4` (`-SiLU-Critic`) | `1e-3` | 99.35 ± 0.03 (100.0%) | 4,031,253 `[3,375,008..4,500,000]` | `5,200,000` | 1459.7s (24.3m) |
| `Full \ C5` (`-MultiScaleActor`) | `1e-3` | 99.22 ± 0.06 (100.0%) | 2,906,261 `[2,531,264..3,656,256]` | `5,200,000` | 1291.5s (21.5m) |
| `Full \ C5` (`scales=(1,1,1)` ctrl) | `3e-3` | 99.08 ± 0.08 (100.0%) | 1,781,253 `[1,687,504..1,968,752]` | `5,200,000` | 1599.6s (26.7m) |
| `Full \ C6a` (`-CosineSched`) | `3e-4` | 99.20 ± 0.07 (100.0%) | 3,750,005 `[3,375,008..4,218,752]` | `5,200,000` | 1441.1s (24.0m) |
| `Full \ C6b` (`-PolishingTail`) | `1e-3` | 99.31 ± 0.13 (100.0%) | 4,034,987 `[3,093,760..4,505,600]` | `4,500,000` | 1475.0s (24.6m) |
| `Full \ C7` (`-ValSelection`) | `1e-3` | 98.43 ± 0.76 (99.1%) | 5,210,112 `[5,210,112..5,210,112]` | `5,200,000` | 1711.6s (28.5m) |
| `Full \ C7` (`64-pt VAL_X0` ctrl) | `1e-3` | 99.37 ± 0.10 (100.0%) | 3,986,709 `[1,968,752..5,210,112]` | `5,200,000` | 1454.8s (24.2m) |
| `Full \ ent0` (`ent=0.00429` opt) | `1e-3` | 98.94 ± 0.65 (100.0%) | 4,361,707 `[3,656,256..5,210,112]` | `5,200,000` | 1117.8s (18.6m) |

### Post-Hoc `1,000`-pt `VAL_X0` Audit for `Full \ C7 (64-pt VAL_X0)`

| Seed | 64-pt `VAL_X0` Selection Score (`best_model`) | Post-Hoc `1,000`-pt `VAL_X0` (`best_model`) | Post-Hoc `1,000`-pt `VAL_X0` (`final_model`) | `EVAL_X0` (`best_model`) |
| :---: | :---: | :---: | :---: | :---: |
| `0` | 99.40 (100.0%) @ step `1,968,752` | 98.90 (99.5%) | 97.78 (98.4%) | 99.40 (100.0%) |
| `1` | 99.26 (100.0%) @ step `5,210,112` | 99.26 (100.0%) | 99.26 (100.0%) | 99.26 (100.0%) |
| `2` | 99.45 (100.0%) @ step `4,781,264` | 99.35 (99.9%) | 98.26 (98.8%) | 99.45 (100.0%) |

---

## 5. Exact Reproducing Calls Per Ablation

All commands below run unmodified [`standalone_best_ppo.py`](standalone_best_ppo.py) and [`run_best_model.py`](run_best_model.py) with single-threaded BLAS/Torch (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`). Replace `python` with `/home/adrian/Documents/mountaincar-naive-agy/.venv/bin/python` (Python `3.14.4`, `torch 2.15.0+cpu`, `gymnasium 1.4.0`, `stable-baselines3 2.9.2`). Full runnable script: [`ablation_results/reproduce_commands.sh`](ablation_results/reproduce_commands.sh).

### Full

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full/run_s0 --out-json ablation_results/report/full/run_s0/summary.json
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full/run_s1 --out-json ablation_results/report/full/run_s1/summary.json
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full/run_s2 --out-json ablation_results/report/full/run_s2/summary.json
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full/combined --out-json ablation_results/report/full/combined/summary.json
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full/seed_2_final_model_eval.json
```

### Full \ C2 (-StaticNorm)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `1e-4, 3e-4, 1e-3, 3e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c2/lr_1e-4/run_s10 --out-json ablation_results/tuning/full_minus_c2/lr_1e-4/run_s10/summary.json --norm-mode vecnorm --learning-rate 1e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c2/lr_1e-4/run_s11 --out-json ablation_results/tuning/full_minus_c2/lr_1e-4/run_s11/summary.json --norm-mode vecnorm --learning-rate 1e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c2/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c2/lr_3e-4/run_s10/summary.json --norm-mode vecnorm --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c2/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c2/lr_3e-4/run_s11/summary.json --norm-mode vecnorm --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c2/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c2/lr_1e-3/run_s10/summary.json --norm-mode vecnorm --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c2/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c2/lr_1e-3/run_s11/summary.json --norm-mode vecnorm --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c2/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c2/lr_3e-3/run_s10/summary.json --norm-mode vecnorm --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c2/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c2/lr_3e-3/run_s11/summary.json --norm-mode vecnorm --learning-rate 3e-3
```

**Phase 2 — Reporting training calls (LR=`3e-4`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c2/run_s0 --out-json ablation_results/report/full_minus_c2/run_s0/summary.json --norm-mode vecnorm --learning-rate 3e-4
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c2/run_s1 --out-json ablation_results/report/full_minus_c2/run_s1/summary.json --norm-mode vecnorm --learning-rate 3e-4
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c2/run_s2 --out-json ablation_results/report/full_minus_c2/run_s2/summary.json --norm-mode vecnorm --learning-rate 3e-4
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c2/combined --out-json ablation_results/report/full_minus_c2/combined/summary.json --norm-mode vecnorm --learning-rate 3e-4
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c2/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c2/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c2/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c2/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c2/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c2/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c2/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c2/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c2/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c2/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c2/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c2/seed_2_final_model_eval.json
```

### Full \ C3a (-FiniteHorizon)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `3e-4, 1e-3, 3e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3a/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c3a/lr_3e-4/run_s10/summary.json --no-finite-horizon --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3a/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c3a/lr_3e-4/run_s11/summary.json --no-finite-horizon --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3a/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3a/lr_1e-3/run_s10/summary.json --no-finite-horizon --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3a/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3a/lr_1e-3/run_s11/summary.json --no-finite-horizon --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3a/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3a/lr_3e-3/run_s10/summary.json --no-finite-horizon --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3a/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3a/lr_3e-3/run_s11/summary.json --no-finite-horizon --learning-rate 3e-3
```

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c3a/run_s0 --out-json ablation_results/report/full_minus_c3a/run_s0/summary.json --no-finite-horizon --learning-rate 1e-3
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c3a/run_s1 --out-json ablation_results/report/full_minus_c3a/run_s1/summary.json --no-finite-horizon --learning-rate 1e-3
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c3a/run_s2 --out-json ablation_results/report/full_minus_c3a/run_s2/summary.json --no-finite-horizon --learning-rate 1e-3
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c3a/combined --out-json ablation_results/report/full_minus_c3a/combined/summary.json --no-finite-horizon --learning-rate 1e-3
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c3a/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3a/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3a/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3a/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3a/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3a/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3a/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3a/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3a/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3a/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3a/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3a/seed_2_final_model_eval.json
```

### Full \ C3b (-Gamma1/GAE)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `1e-4, 3e-4, 1e-3, 3e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b/lr_1e-4/run_s10 --out-json ablation_results/tuning/full_minus_c3b/lr_1e-4/run_s10/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 1e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b/lr_1e-4/run_s11 --out-json ablation_results/tuning/full_minus_c3b/lr_1e-4/run_s11/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 1e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c3b/lr_3e-4/run_s10/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c3b/lr_3e-4/run_s11/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3b/lr_1e-3/run_s10/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3b/lr_1e-3/run_s11/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3b/lr_3e-3/run_s10/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3b/lr_3e-3/run_s11/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-3
```

**Phase 2 — Reporting training calls (LR=`3e-4`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c3b/run_s0 --out-json ablation_results/report/full_minus_c3b/run_s0/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c3b/run_s1 --out-json ablation_results/report/full_minus_c3b/run_s1/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c3b/run_s2 --out-json ablation_results/report/full_minus_c3b/run_s2/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-4
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c3b/combined --out-json ablation_results/report/full_minus_c3b/combined/summary.json --gamma 0.9999 --gae-lambda 0.9 --learning-rate 3e-4
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c3b/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b/seed_2_final_model_eval.json
```

### Full \ C3b_gamma (-Gamma1, gamma=0.9999)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `3e-4, 1e-3, 3e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b_gamma/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c3b_gamma/lr_3e-4/run_s10/summary.json --gamma 0.9999 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b_gamma/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c3b_gamma/lr_3e-4/run_s11/summary.json --gamma 0.9999 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b_gamma/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3b_gamma/lr_1e-3/run_s10/summary.json --gamma 0.9999 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b_gamma/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3b_gamma/lr_1e-3/run_s11/summary.json --gamma 0.9999 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b_gamma/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3b_gamma/lr_3e-3/run_s10/summary.json --gamma 0.9999 --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b_gamma/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3b_gamma/lr_3e-3/run_s11/summary.json --gamma 0.9999 --learning-rate 3e-3
```

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c3b_gamma/run_s0 --out-json ablation_results/report/full_minus_c3b_gamma/run_s0/summary.json --gamma 0.9999 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c3b_gamma/run_s1 --out-json ablation_results/report/full_minus_c3b_gamma/run_s1/summary.json --gamma 0.9999 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c3b_gamma/run_s2 --out-json ablation_results/report/full_minus_c3b_gamma/run_s2/summary.json --gamma 0.9999 --learning-rate 1e-3
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c3b_gamma/combined --out-json ablation_results/report/full_minus_c3b_gamma/combined/summary.json --gamma 0.9999 --learning-rate 1e-3
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c3b_gamma/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_gamma/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_gamma/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_gamma/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_gamma/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_gamma/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_gamma/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_gamma/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_gamma/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_gamma/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_gamma/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_gamma/seed_2_final_model_eval.json
```

### Full \ C3b_lambda (-GAE0.998, gae_lambda=0.9)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `1e-4, 3e-4, 1e-3, 3e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_1e-4/run_s10 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_1e-4/run_s10/summary.json --gae-lambda 0.9 --learning-rate 1e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_1e-4/run_s11 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_1e-4/run_s11/summary.json --gae-lambda 0.9 --learning-rate 1e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_3e-4/run_s10/summary.json --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_3e-4/run_s11/summary.json --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_1e-3/run_s10/summary.json --gae-lambda 0.9 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_1e-3/run_s11/summary.json --gae-lambda 0.9 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_3e-3/run_s10/summary.json --gae-lambda 0.9 --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c3b_lambda/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c3b_lambda/lr_3e-3/run_s11/summary.json --gae-lambda 0.9 --learning-rate 3e-3
```

**Phase 2 — Reporting training calls (LR=`3e-4`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c3b_lambda/run_s0 --out-json ablation_results/report/full_minus_c3b_lambda/run_s0/summary.json --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c3b_lambda/run_s1 --out-json ablation_results/report/full_minus_c3b_lambda/run_s1/summary.json --gae-lambda 0.9 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c3b_lambda/run_s2 --out-json ablation_results/report/full_minus_c3b_lambda/run_s2/summary.json --gae-lambda 0.9 --learning-rate 3e-4
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c3b_lambda/combined --out-json ablation_results/report/full_minus_c3b_lambda/combined/summary.json --gae-lambda 0.9 --learning-rate 3e-4
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c3b_lambda/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_lambda/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_lambda/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_lambda/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_lambda/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_lambda/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_lambda/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_lambda/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_lambda/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_lambda/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c3b_lambda/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c3b_lambda/seed_2_final_model_eval.json
```

### Full \ C4 (-SiLU-Critic)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `3e-4, 1e-3, 3e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c4/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c4/lr_3e-4/run_s10/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c4/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c4/lr_3e-4/run_s11/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c4/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c4/lr_1e-3/run_s10/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c4/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c4/lr_1e-3/run_s11/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c4/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c4/lr_3e-3/run_s10/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c4/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c4/lr_3e-3/run_s11/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 3e-3
```

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c4/run_s0 --out-json ablation_results/report/full_minus_c4/run_s0/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 1e-3
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c4/run_s1 --out-json ablation_results/report/full_minus_c4/run_s1/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 1e-3
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c4/run_s2 --out-json ablation_results/report/full_minus_c4/run_s2/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 1e-3
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c4/combined --out-json ablation_results/report/full_minus_c4/combined/summary.json --vf-dims 64 64 --vf-act tanh --learning-rate 1e-3
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c4/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c4/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c4/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c4/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c4/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c4/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c4/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c4/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c4/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c4/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c4/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c4/seed_2_final_model_eval.json
```

### Full \ C5 (-MultiScaleActor)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `3e-4, 1e-3, 3e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c5/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c5/lr_3e-4/run_s10/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c5/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c5/lr_3e-4/run_s11/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c5/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c5/lr_1e-3/run_s10/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c5/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c5/lr_1e-3/run_s11/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c5/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c5/lr_3e-3/run_s10/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c5/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c5/lr_3e-3/run_s11/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 3e-3
```

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c5/run_s0 --out-json ablation_results/report/full_minus_c5/run_s0/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 1e-3
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c5/run_s1 --out-json ablation_results/report/full_minus_c5/run_s1/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 1e-3
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c5/run_s2 --out-json ablation_results/report/full_minus_c5/run_s2/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 1e-3
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c5/combined --out-json ablation_results/report/full_minus_c5/combined/summary.json --policy mlp --pi-dims 64 64 --pi-act tanh --vf-dims 128 128 --vf-act silu --learning-rate 1e-3
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c5/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c5/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c5/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c5/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c5/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c5/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c5/seed_2_final_model_eval.json
```

### Full \ C5 (scales=(1,1,1))

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `3e-4, 1e-3, 3e-3, 1e-2`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_3e-4/run_s10/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_3e-4/run_s11/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_1e-3/run_s10/summary.json --scales 1.0 1.0 1.0 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_1e-3/run_s11/summary.json --scales 1.0 1.0 1.0 --learning-rate 1e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_3e-3/run_s10 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_3e-3/run_s10/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_3e-3/run_s11 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_3e-3/run_s11/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-3
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_1e-2/run_s10 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_1e-2/run_s10/summary.json --scales 1.0 1.0 1.0 --learning-rate 1e-2
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c5_scales1/lr_1e-2/run_s11 --out-json ablation_results/tuning/full_minus_c5_scales1/lr_1e-2/run_s11/summary.json --scales 1.0 1.0 1.0 --learning-rate 1e-2
```

**Phase 2 — Reporting training calls (LR=`3e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c5_scales1/run_s0 --out-json ablation_results/report/full_minus_c5_scales1/run_s0/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-3
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c5_scales1/run_s1 --out-json ablation_results/report/full_minus_c5_scales1/run_s1/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-3
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c5_scales1/run_s2 --out-json ablation_results/report/full_minus_c5_scales1/run_s2/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-3
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c5_scales1/combined --out-json ablation_results/report/full_minus_c5_scales1/combined/summary.json --scales 1.0 1.0 1.0 --learning-rate 3e-3
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c5_scales1/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c5_scales1/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5_scales1/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c5_scales1/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5_scales1/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c5_scales1/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5_scales1/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c5_scales1/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5_scales1/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c5_scales1/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c5_scales1/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c5_scales1/seed_2_final_model_eval.json
```

### Full \ C6a (-CosineSched)

**Phase 1 — LR tuning calls (`VAL_X0`, seeds `10, 11`, tested LRs: `1e-4, 3e-4, 1e-3`):**

```bash
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c6a/lr_1e-4/run_s10 --out-json ablation_results/tuning/full_minus_c6a/lr_1e-4/run_s10/summary.json --lr-schedule constant --learning-rate 1e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c6a/lr_1e-4/run_s11 --out-json ablation_results/tuning/full_minus_c6a/lr_1e-4/run_s11/summary.json --lr-schedule constant --learning-rate 1e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c6a/lr_3e-4/run_s10 --out-json ablation_results/tuning/full_minus_c6a/lr_3e-4/run_s10/summary.json --lr-schedule constant --learning-rate 3e-4
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c6a/lr_3e-4/run_s11 --out-json ablation_results/tuning/full_minus_c6a/lr_3e-4/run_s11/summary.json --lr-schedule constant --learning-rate 3e-4
python standalone_best_ppo.py --seeds 10 --out-dir ablation_results/tuning/full_minus_c6a/lr_1e-3/run_s10 --out-json ablation_results/tuning/full_minus_c6a/lr_1e-3/run_s10/summary.json --lr-schedule constant --learning-rate 1e-3
python standalone_best_ppo.py --seeds 11 --out-dir ablation_results/tuning/full_minus_c6a/lr_1e-3/run_s11 --out-json ablation_results/tuning/full_minus_c6a/lr_1e-3/run_s11/summary.json --lr-schedule constant --learning-rate 1e-3
```

**Phase 2 — Reporting training calls (LR=`3e-4`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c6a/run_s0 --out-json ablation_results/report/full_minus_c6a/run_s0/summary.json --lr-schedule constant --learning-rate 3e-4
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c6a/run_s1 --out-json ablation_results/report/full_minus_c6a/run_s1/summary.json --lr-schedule constant --learning-rate 3e-4
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c6a/run_s2 --out-json ablation_results/report/full_minus_c6a/run_s2/summary.json --lr-schedule constant --learning-rate 3e-4
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c6a/combined --out-json ablation_results/report/full_minus_c6a/combined/summary.json --lr-schedule constant --learning-rate 3e-4
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c6a/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c6a/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6a/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c6a/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6a/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c6a/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6a/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c6a/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6a/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c6a/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6a/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c6a/seed_2_final_model_eval.json
```

### Full \ C6b (-PolishingTail)

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c6b/run_s0 --out-json ablation_results/report/full_minus_c6b/run_s0/summary.json --total-steps 4500000 --lr-horizon-steps 4500000 --eval-interval-steps 281250
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c6b/run_s1 --out-json ablation_results/report/full_minus_c6b/run_s1/summary.json --total-steps 4500000 --lr-horizon-steps 4500000 --eval-interval-steps 281250
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c6b/run_s2 --out-json ablation_results/report/full_minus_c6b/run_s2/summary.json --total-steps 4500000 --lr-horizon-steps 4500000 --eval-interval-steps 281250
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c6b/combined --out-json ablation_results/report/full_minus_c6b/combined/summary.json --total-steps 4500000 --lr-horizon-steps 4500000 --eval-interval-steps 281250
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c6b/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c6b/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6b/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c6b/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6b/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c6b/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6b/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c6b/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6b/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c6b/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c6b/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c6b/seed_2_final_model_eval.json
```

### Full \ C7 (-ValSelection)

Post-hoc evaluation of `Full`'s `final_model.zip` across seeds `0, 1, 2` (zero extra training runs):

```bash
# Training: same calls as Full (see above)
python run_best_model.py --model ablation_results/report/full/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full/seed_2_final_model_eval.json
```

### Full \ C7 (64-pt VAL_X0)

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_c7_val64/run_s0 --out-json ablation_results/report/full_minus_c7_val64/run_s0/summary.json --val-points 64
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_c7_val64/run_s1 --out-json ablation_results/report/full_minus_c7_val64/run_s1/summary.json --val-points 64
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_c7_val64/run_s2 --out-json ablation_results/report/full_minus_c7_val64/run_s2/summary.json --val-points 64
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_c7_val64/combined --out-json ablation_results/report/full_minus_c7_val64/combined/summary.json --val-points 64
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_c7_val64/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_c7_val64/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c7_val64/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_c7_val64/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c7_val64/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_c7_val64/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c7_val64/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_c7_val64/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c7_val64/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_c7_val64/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_c7_val64/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_c7_val64/seed_2_final_model_eval.json
```

### Full \ ent0 (ent=0.00429)

**Phase 2 — Reporting training calls (LR=`1e-3`, seeds `0, 1, 2`):**

```bash
# Per-seed parallel-safe calls actually executed:
python standalone_best_ppo.py --seeds 0 --out-dir ablation_results/report/full_minus_ent0/run_s0 --out-json ablation_results/report/full_minus_ent0/run_s0/summary.json --ent-coef 0.00429
python standalone_best_ppo.py --seeds 1 --out-dir ablation_results/report/full_minus_ent0/run_s1 --out-json ablation_results/report/full_minus_ent0/run_s1/summary.json --ent-coef 0.00429
python standalone_best_ppo.py --seeds 2 --out-dir ablation_results/report/full_minus_ent0/run_s2 --out-json ablation_results/report/full_minus_ent0/run_s2/summary.json --ent-coef 0.00429
# Equivalent sequential single-call form:
python standalone_best_ppo.py --seeds 0 1 2 --out-dir ablation_results/report/full_minus_ent0/combined --out-json ablation_results/report/full_minus_ent0/combined/summary.json --ent-coef 0.00429
```

**Phase 3 — Held-out `EVAL_X0` evaluation calls (`run_best_model.py`):**

```bash
python run_best_model.py --model ablation_results/report/full_minus_ent0/run_s0/seed_0/best_model.zip --grid --out-json ablation_results/eval/full_minus_ent0/seed_0_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_ent0/run_s0/seed_0/final_model.zip --grid --out-json ablation_results/eval/full_minus_ent0/seed_0_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_ent0/run_s1/seed_1/best_model.zip --grid --out-json ablation_results/eval/full_minus_ent0/seed_1_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_ent0/run_s1/seed_1/final_model.zip --grid --out-json ablation_results/eval/full_minus_ent0/seed_1_final_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_ent0/run_s2/seed_2/best_model.zip --grid --out-json ablation_results/eval/full_minus_ent0/seed_2_best_model_eval.json
python run_best_model.py --model ablation_results/report/full_minus_ent0/run_s2/seed_2/final_model.zip --grid --out-json ablation_results/eval/full_minus_ent0/seed_2_final_model_eval.json
```

