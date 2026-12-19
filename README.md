# Adaptive Traffic Light Control with Q-learning

A traffic light learns **when to switch** at a busy four-way intersection. It uses tabular Q-learning
and is compared against the controllers used in practice: a fixed-time plan and a queue-based actuated rule.

**CSCI3235 Reinforcement Learning · Endterm / Final project** · Team of 4: Suleimen Madi (23B030398) · Zhaxybayev Aibar (23B030353) · Tursynkhan Alikhan (23B030407) · Mukhamedali Daniyaruly (23B031269)

![Live demo: the same traffic hits three controllers](figures/demo.gif)

## Results

All controllers face **exactly the same traffic** on 100 held-out episodes. Q-learning is trained with 10 independent seeds.

| Controller | Avg queue (vehicles) | Avg waiting per admitted vehicle |
|---|---|---|
| Random | 69.08 | 152.5 s |
| Fixed-time, tuned by grid search | 11.19 | 20.2 s |
| Actuated rule, tuned by grid search | 5.44 | 9.8 s |
| **Q-learning** (mean ± std, 10 seeds) | **4.91 ± 0.14** | **8.88 ± 0.26 s** |

*Waiting per admitted vehicle* is the waiting time accumulated within the 12-minute episode, divided by the cars that entered a queue. Cars still queued at the cutoff (about 5.5 per episode for Q-learning, 5.7 for the actuated rule, 12 for fixed-time) count only the waiting observed so far.

- **−56 %** average delay compared with the tuned fixed-time plan, and **−9.6 %** compared with the tuned actuated rule.
- **All 10 seeds** beat the actuated rule. In a paired comparison Q-learning wins **94 of 100 episodes**.
- It stays the best controller on two demand patterns it never saw during training.
- What it learned: keep the green while the green lanes still have cars, and switch once they are almost empty. This avoids paying the 4-second yellow too early.

<p align="center">
  <img src="figures/fig1_learning_curve.png" width="49%">
  <img src="figures/fig4_learned_policy.png" width="49%">
</p>

## The problem as an MDP

Every 2 seconds the controller chooses **keep** or **switch**. A switch costs 4 s of yellow in which no one moves.
Demand changes halfway through each 12-minute episode: North-South rush first, then East-West rush.

| | |
|---|---|
| **State** | queue on the green axis, queue on the red axis (9 bins each), phase, yellow flag, time since green (5 bins). This gives 1,620 states |
| **Actions** | 0 = keep, 1 = switch (ignored while yellow) |
| **Transitions** | Bernoulli arrivals per lane (p = 0.40 rush / 0.15 light). A green lane serves 1 car per step. A switch costs 2 yellow steps. Queues are capped at 30 |
| **Reward** | − number of cars waiting, so the return is minus the total waiting time within the episode |
| **Episode** | 360 steps, **truncated** by a time limit. It is never terminated, so the Q-target still bootstraps at the end |

Q-learning settings: α = 0.1, γ = 0.9, ε decays linearly from 1.0 to 0.05 over the first 1,500 of 3,000 episodes.
Every hyperparameter, for both the agent and the baselines, was chosen on separate tuning episodes. They were never chosen on the evaluation episodes.

## Quick start

Requires Python 3.10+. Tested on Python 3.12, macOS, CPU only. No GPU, dataset or internet is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run every command from the project root. `python scripts/demo.py` or the IDE's Run button work as well.

| Command | What it does | Time |
|---|---|---|
| `python -m tests.test_traffic_rl` | 8 sanity checks of the environment and the agent | < 1 s |
| `python -m scripts.demo` | live demo window: fixed-time vs actuated rule vs Q-learning | 30 s |
| `python -m scripts.run_experiments` | tunes baselines, trains 10 agents and the γ ablation, evaluates everything | ~4 min (8 cores) |
| `python -m scripts.make_figures` | redraws fig1–fig5 from the saved results | ~10 s |
| `python -m scripts.decision_moment` | finds where the agent keeps green but the rule would switch, and estimates the cost of each choice (fig6) | ~1 min |
| `python -m scripts.regime_feature` | adds a demand-regime bit to the state and compares it with the main agent (fig7) | ~8 min |

The trained Q-tables and all results are already included, so the demo and the figures work without retraining.

Demo options:
- `--agent-seed 3` shows the agent trained with seed 3.
- `--episode-seed 500007` runs it on different traffic.
- `--fps 4` slows it down to follow single decisions.
- `--save figures/demo.gif` records a GIF instead of opening a window.

## Project structure

```
traffic_rl/                  the library
├── env.py                   intersection MDP as a Gymnasium environment
├── agents.py                state discretisation, Q-learning, fixed-time / actuated / random baselines
└── paths.py                 locations of results/, models/ and figures/
scripts/                     everything you run
├── run_experiments.py       main experiment; every setting is in CONFIG
├── make_figures.py          report figures fig1–fig5
├── decision_moment.py       keep-vs-switch analysis where the agent and the rule disagree (fig6)
├── regime_feature.py        follow-up: does a demand-regime feature help? (fig7)
└── demo.py                  live visual demonstration
tests/test_traffic_rl.py     sanity checks
results/                     every number: results.json (per seed and per episode), results_table.md,
                             baselines.json, decision_moments.json, regime_feature.json, train_log.txt
models/                      the 10 trained Q-tables (q_table_seed0.npy … q_table_seed9.npy)
figures/                     fig1–fig7 and the recorded demo (demo.gif)
report/                      report.pdf, its source report.md and build_report.py
presentation/                slides.pdf for the final defence and build_slides.py
```

## Experiments

1. **Baselines.** Both are tuned by grid search on 30 tuning episodes:
   - the fixed-time plan over 841 green splits (best is 20 s / 20 s);
   - the actuated rule over 176 settings (best is a 6 s minimum green and a margin of 3 cars).
2. **Main run.** Q-learning is trained with 10 seeds, then the greedy policies are evaluated on 100 held-out episodes.
3. **Generalisation.** The same trained agents and tuned baselines are run on unseen demand: balanced, and constant N-S heavy.
4. **Ablation.** γ ∈ {0, 0.9, 0.99} with 5 seeds each. γ = 0 is myopic and γ = 0.99 learns too slowly in a table.
5. **Demand-regime feature** (follow-up). One extra state bit says whether the demand flip has happened (1,620 → 3,240 states). Same seeds, traffic and evaluation episodes.

| Avg queue on unseen demand | Fixed-time | Actuated | Q-learning |
|---|---|---|---|
| balanced | 7.98 | 7.08 | **5.85 ± 0.26** |
| N-S heavy | 22.97 | 5.21 | **4.86 ± 0.24** |

| Avg queue, 100 held-out episodes | 3,000 training episodes | 6,000 training episodes |
|---|---|---|
| Q-learning | **4.91 ± 0.14** | 4.98 ± 0.25 |
| Q-learning + regime bit | 5.42 ± 0.70 | 5.03 ± 0.16 |

The regime bit does not help. With the same budget each of the twice as many states is visited half as often, so learning is slower and less stable. With double the budget the two agents are equal within noise. With the bit the agent does act differently before and after the flip, in about 14 % of decisions (4 seeds, 6,000 episodes), but mostly in close calls where the keep-vs-switch Q-gap is about half the usual one. The aliasing is real but costs little in this scenario.

## Reproducibility

- Training run k (k = 0…9) uses agent seed k and traffic seeds `10,000,000 · (k + 1) + episode`.
- Tuning uses episode seeds 1000–1029. Evaluation uses 500000–500099, which are never used for training or tuning.
- Running `scripts.run_experiments` twice gives bit-identical `results/results.json` and Q-tables.

## Limitations

- **Simulator.** It is simplified: one intersection, two phases, no turning traffic or pedestrians.
- **State bins.** They are hand-made. Rare states such as very long queues are poorly learned.
- **Hidden demand regime.** The state has no time or arrival-rate feature, so the same queues mean different future arrivals before and after the demand flip. The task is partially observable, and the agent learns one action averaged over both regimes. Adding a regime bit did not improve the result (experiment 5), so this costs little here, but it could matter under sharper or more frequent demand changes.
- **Training demand.** The agent is trained on one demand pattern; much heavier or irregular traffic is untested.
- **Baselines.** They are only as strong as their search grids.
- **Next steps.** SUMO simulation, DQN or PPO on raw queues, and several intersections (multi-agent RL).

More detail is in the [report](report/report.pdf).

## Team and contribution

| Member | Student ID | Contribution |
|---|---|---|
| Suleimen Madi | 23B030398 | Problem formulation and MDP design: environment (`traffic_rl/env.py`), demand scenarios, unit tests |
| Zhaxybayev Aibar | 23B030353 | Baselines: fixed-time and actuated controllers, grid-search tuning, evaluation protocol |
| Tursynkhan Alikhan | 23B030407 | Results analysis: figures, generalisation and γ experiments, report and slides |
| Mukhamedali Daniyaruly | 23B031269 | Q-learning agent and training, multi-seed experiment pipeline, reproducibility, live demo |

All four members reviewed the whole project and can explain every part of it for the final defence.

The Endterm submission is this repository. At the Final the team presents and defends the same project with a live demo (`python -m scripts.demo`) and the slides in `presentation/slides.pdf`.

## AI use

We used Claude Code (Anthropic) as a coding assistant to help implement the code and draft the report. The team set the requirements, reviewed and checked the results, and can explain every part of the project. All numbers come from the submitted code.
