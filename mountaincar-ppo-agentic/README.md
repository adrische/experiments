


========================================================

Approach / Results:
* Was overfit to np.linspace(-0.6, -0.4, 100)

Now 
* Stricter training / evaluation set separation. Training: 1000 unif random points, eval np.linspace(-0.6, -0.4, 100)
* Did not pursue the overfit model further.
* Train 3 seeds, get 3 best checkpoints (1 per seed), evaluate each checkpoint on eval set -> 3 values: mean 99.34, max 99.42
* ->  beat pi_ana (99.39) only for best seed best checkpoint selection.
* Best mean trajectory length [min..max] 596.8 [412..871] still lower than pi_ana 769 [571..968]
* Potentially still some headroom with more tuning (e.g., LR)


========================================================

TBD:
- Still don't fully understand pi_ana
- Evaluation should be on finer grid? To better approximate E_{x~unif(-0.6,-0.4)}[R(x, pi)]  (gap around -pi/6)


========================================================

Literature:
* Approach points to combination of existing methods

========================================================

Ablation: 
- more compute intensive and subtle than expected (e.g., need comparable LR tuning budget per configuration)
- Currently agent-driven, not reviewed (esp. LR tuning)
- Have leave-one-out ablation
- Others WIP. 
- Ablation of all combinations of all methods probably not realistic.

Preliminary ablation results: [LEAVE_ONE_OUT_RESULTS.md](/mountaincar-ppo-agentic/ablation/LEAVE_ONE_OUT_RESULTS.md)
- Most modifications relevant either to reward or trajectory length
- Silu instead of tanh critic could be left out (only impact on training stability at training end "final" checkpoint)


========================================================

Preliminary ideas to test for applicability across environments:

* Adaptive gamma / adaptive lambda (GAE) (as function of horizon length): Try to be comparable across environments with different numbers of steps (e.g., can compare 100 steps vs 1000 steps optimization horizon) (e.g., PPO on swimmer is not solved for gamma = 0.99 but for 0.9999).
* Fixed obs space + reward scaling when ranges are known in advance
* Learning rate schedules
* Tanh split layer with different scales



========================================================

Files:

Some broken references as this is only a partial upload.

[/minimal](/mountaincar-ppo-agentic/minimal): minimum files for training & evaluation of best model (AI + human review, reproduction)

`python standalone_best_ppo.py --preset 4.5m --seeds 0 1 2 --out-dir models`

```
=== 4.5m_s0: 5210112 steps (778.8s, 6690 fps) ===
  VAL (final): rew=97.7755 | succ=98.4% | len=687.9 [570..999] | std=0.0502 | step=5210112
  VAL (best) : rew=99.3418 | succ=100.0% | len=633.4 [491..981] | std=0.0664 | step=3093760

=== 4.5m_s1: 5210112 steps (745.8s, 6986 fps) ===
  VAL (final): rew=99.2576 | succ=100.0% | len=501.0 [412..846] | std=0.0246 | step=5210112
  VAL (best) : rew=99.2576 | succ=100.0% | len=501.0 [412..846] | std=0.0246 | step=5210112

=== 4.5m_s2: 5210112 steps (767.7s, 6786 fps) ===
  VAL (final): rew=98.2578 | succ=98.8% | len=767.9 [641..999] | std=0.0216 | step=5210112
  VAL (best) : rew=99.4174 | succ=100.0% | len=659.9 [565..958] | std=0.0225 | step=4500000
```




`python run_best_model.py --model models/best_standalone_4.5m.zip --grid`
```
Grid (N=100): mean_reward=99.4190 (std=0.0498, min=99.3056, max=99.4995) | success=100.0% (timeouts=0) | mean_length=658.2 [565..823]
```

[/ablation](/mountaincar-ppo-agentic/ablation/): ablation study scripts + results (AI + few spot checks)
