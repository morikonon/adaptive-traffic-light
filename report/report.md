# Adaptive Traffic Light Control with Q-learning

**CSCI3235 Reinforcement Learning · Endterm project · Team: Suleimen Madi (23B030398) · Zhaxybayev Aibar (23B030353) · Tursynkhan Alikhan (23B030407) · Mukhamedali Daniyaruly (23B031269)**

## 1. Problem and why RL fits

A traffic light at a four-way intersection must decide, every 2 seconds, whether to keep the current green or switch to the other direction. Switching is not free: the 4-second yellow/all-red clearance serves no one. So the right moment to switch depends on how many cars are waiting on each side, and on how many will still arrive. Demand also changes during the episode: North-South (N-S) traffic is heavy first, then East-West (E-W) traffic.

RL fits this problem for three reasons. First, every decision has a **delayed effect**: a switch costs time now and pays off only later. Second, arrivals are **random**. Third, the agent is **not given the traffic model** and must learn from interaction. Real intersections are mostly run by fixed-time plans or hand-tuned actuated rules. These are strong but need manual tuning, which makes them natural baselines.

## 2. The MDP

| Element | Definition |
|---|---|
| **State** (raw) | queues on N, S, E, W lanes; current phase; whether the light is yellow; steps since green began |
| **State** (agent) | discretised to 9 × 9 × 2 × 2 × 5 = **1,620** states. The dimensions are: queue on the green axis (two lanes, 9 bins: 0, 1–2, 3–4, 5–7, 8–11, 12–16, 17–23, 24–31, 32+), queue on the red axis (same bins), phase, yellow flag and green time (0–2, 3–5, 6–9, 10–14, 15+ steps) |
| **Actions** | 0 = keep the current green, 1 = switch (ignored during yellow) |
| **Transitions** | Each lane gets a car with probability p per step, with **N-S p = 0.40 and E-W p = 0.15** in the first half and swapped in the second. Each green lane discharges 1 car per step. A switch gives 2 steps (4 s) of yellow with no discharge. Queues are capped at 30 cars per lane, and blocked cars are counted |
| **Reward** | **r = −(total cars waiting)** after each step. The return is minus the total vehicle-time spent waiting within the episode |
| **Termination** | No terminal state. An episode is **truncated** after 360 steps (12 min). Because the time limit is not a true end, the Q-learning target still bootstraps at truncation |

The environment follows the Gymnasium API (`reset`, `step` → obs, reward, terminated, truncated, info), and 8 unit tests check discharge, yellow loss, the queue cap and the truncation handling.

## 3. Algorithm: tabular Q-learning

**Q(s,a) ← Q(s,a) + α [ r + γ · max<sub>a'</sub> Q(s',a') − Q(s,a) ]**, with ε-greedy exploration.

We chose Q-learning because the state is small enough for a table after discretisation. It is off-policy, so it learns the greedy policy even while exploring. Its result is also fully inspectable (Fig. 4).

Settings: α = 0.1, **γ = 0.9**, Q initialised to 0, ε decays linearly from 1.0 to 0.05 over the first 1,500 episodes, and training runs 3,000 episodes (1.08 M steps) per seed. These settings were picked from a small search (1,000 vs 3,000 episodes; γ ∈ {0.9, 0.95, 0.99}; constant vs decaying α) evaluated on **tuning episodes only**.

## 4. Experimental setup and baselines

* **Baselines.** All baselines are tuned by grid search on the same 30 tuning episodes:
  * **Random** switching (sanity check).
  * **Fixed-time** plan: the best of 841 green splits is 20 s N-S / 20 s E-W.
  * **Actuated rule**: after a minimum green, switch when the red-axis queue exceeds the green-axis queue by a margin. The best of 176 settings is 6 s minimum green and a margin of 3 cars. This is a strong, realistic baseline.
* **Seeds.** Q-learning is trained with **10 independent seeds** (agent and traffic randomness). The table reports mean ± std across seeds.
* **Evaluation.** Every controller is evaluated with the greedy policy on the **same 100 held-out episodes**. Their traffic seeds were never used for training or tuning.
* **Extra tests.** The trained agents are evaluated on two demand patterns **they never saw**, and a γ ablation (0, 0.9, 0.99) is run on 5 seeds each.
* **Runtime and reproducibility.** The whole experiment runs in about 4 minutes on an 8-core laptop CPU and reproduces `results.json` exactly.

**Delay metric.** *Average delay* is the waiting time accumulated within the episode per admitted vehicle: total vehicle-seconds spent in queues ÷ number of cars that entered a queue. A car still queued at the 12-minute cutoff contributes only the waiting observed so far, so the metric slightly favours controllers that leave cars behind; this is why the residual queue at the cutoff is reported too.

## 5. Results

| Controller (100 held-out episodes) | Avg queue (vehicles) | Avg waiting per admitted vehicle (s) | Served cars / episode | Switches |
|---|---|---|---|---|
| Random | 69.08 | 152.5 | 222.6 | 119.8 |
| Fixed-time (tuned) | 11.19 | 20.2 | 385.5 | 30.0 |
| Actuated rule (tuned) | 5.44 | 9.8 | 391.8 | 43.4 |
| **Q-learning, mean ± std over 10 seeds** | **4.91 ± 0.14** | **8.88 ± 0.26** | 392.2 | 43.4 |

<div class="row"><img src="../figures/fig1_learning_curve.png"><img src="../figures/fig2_comparison.png"></div>
<p class="cap"><b>Fig. 1</b> Learning curve: the greedy policy is evaluated every 100 episodes. <b>Fig. 2</b> Delay on the held-out episodes; the error bar is std over 10 seeds.</p>

* **Q-learning reduces average delay by 56 %** vs the tuned fixed-time plan and by **9.6 %** vs the tuned actuated rule.
* **All 10 seeds beat the actuated rule**: the worst seed has a queue of 5.23, against 5.44 for the rule.
* In a paired comparison on the same traffic, Q-learning wins **94 of 100 episodes**. The mean gap is 0.53 ± 0.09 cars (95 % CI).
* Not every car is served: of 397.5 cars arriving per episode, Q-learning serves 392.1 and the actuated rule 391.8, so about 5.5 and 5.7 cars are still queued at the cutoff (fixed-time: 12.0). Both adaptive controllers switch equally often (43.4 times), so the gain comes from **when** the light switches.
* **Training (Fig. 1).** The greedy policy beats fixed-time after about 1,100 episodes and the actuated rule after about 1,700. It is flat from 1,800 episodes on. The bump at about 1,300 episodes, while ε is still high, shows that learning is not monotonic.

<img class="wide" src="../figures/fig3_episode_timeline.png">
<p class="cap"><b>Fig. 3</b> One held-out episode; the green shading marks N-S green. The fixed plan keeps a 50/50 split, so E-W queues build up after the demand flips. Both adaptive controllers follow the demand.</p>

<div class="row"><img src="../figures/fig4_learned_policy.png"><img src="../figures/fig5_robustness_gamma.png"></div>
<p class="cap"><b>Fig. 4</b> Learned policy, seed 0, shown only in states the policy actually reaches. <b>Fig. 5</b> Unseen demand patterns and the γ ablation.</p>

**What was learned (Fig. 4).** The agent keeps the green while the green approach still has cars, and switches when it has (almost) emptied and cars are waiting on the other side. This is close to *exhaustive service*, a known good policy when switching has a fixed cost. It avoids paying the 4 s yellow while cars can still be served. The actuated rule instead switches as soon as the other side has 3 more cars, even if the green lanes are still discharging.

**Robustness (Fig. 5, left).** With no retraining, on a constant balanced demand (unseen) Q-learning gets 5.85 ± 0.26 against 7.08 (actuated) and 7.98 (fixed). On constant heavy N-S demand it gets 4.86 ± 0.24 against 5.21 and 22.97. The fixed plan, tuned for the flip scenario, fails when the demand split changes. The learned policy reacts to queues, so it transfers.

**Discount factor (Fig. 5, right; 5 seeds).** γ = 0.9 gives 4.98 ± 0.17. γ = 0 (myopic) gives 5.72 ± 0.62: a switch never pays off within one step. Only when the green lanes are empty do keep and switch cost the same, so the myopic agent switches there by chance, and its result depends strongly on the seed. γ = 0.99 gives 14.11 ± 5.99: the effective horizon of about 100 steps makes the targets noisy and slow to propagate in a table with a constant α, and 3,000 episodes are not enough. So the planning horizon matters, but more is not better under a fixed budget.

## 6. Limitations and possible improvements

* **Simplified simulator.** There is one intersection, two phases, no turning movements or pedestrians, one car per lane per step and Bernoulli arrivals. A next step would be a microscopic simulator such as SUMO.
* **Hand-made discretisation.** The bins were designed by hand. Queues within a bin look the same to the agent, and rare states (e.g. very long queues) are poorly learned. Fig. 4 shows only the reached states for this reason. DQN on raw queues would remove the bins.
* **The state does not show the demand regime.** The same queue observation implies different future arrivals before the flip (N-S rush, p = 0.40 on N-S) and after it (p = 0.40 on E-W). For example, 3 cars on a green N-S axis will be refilled quickly before the flip but not after it. The table cannot tell these apart, so the problem is partially observable and Q-learning learns one action per state, averaged over both regimes. Adding the episode half, or a recent arrival-rate estimate, to the state would remove this aliasing. We tested the first option after submission (`scripts/regime_feature.py`, Fig. 7 in the repository): with one regime bit (3,240 states) the agent gets 5.42 ± 0.70 at 3,000 training episodes and 5.03 ± 0.16 at 6,000, against 4.91 ± 0.14 and 4.98 ± 0.25 without it. The bit does not help: the larger table learns more slowly, and with enough training the two are equal within noise. The aliasing is real but costs little in this scenario.
* **Fixed demand model.** The agent is trained on one demand pattern. It transferred to two others here, but much heavier or more irregular traffic was not tested.
* **Tuning budget.** The comparison is fair only within the grids searched. A richer actuated rule (e.g. max-pressure or gap-out logic) might close the 10 % gap.
* **Statistics.** The baselines are deterministic given the traffic, so their only variability is over episodes. Q-learning's variability across seeds is small (std 0.14), but 10 seeds and 100 episodes are still a finite sample.
* **Improvements.** Multi-intersection control (multi-agent RL), DQN or PPO with continuous features, a reward that also penalises maximum waiting time (fairness), and min/max green constraints for safety.

## 7. Team contribution and AI use

| Member | Student ID | Contribution |
|---|---|---|
| Suleimen Madi | 23B030398 | Problem formulation and MDP design: environment (`traffic_rl/env.py`), demand scenarios, unit tests |
| Zhaxybayev Aibar | 23B030353 | Baselines: fixed-time and actuated controllers, grid-search tuning, evaluation protocol |
| Tursynkhan Alikhan | 23B030407 | Results analysis: figures, generalisation and γ experiments, report and slides |
| Mukhamedali Daniyaruly | 23B031269 | Q-learning agent and training, multi-seed experiment pipeline, reproducibility, live demo |

All four members reviewed the whole project and can explain every part of it for the final defence.

**AI use.** We used Claude Code (Anthropic) as a coding assistant to help implement the code and draft the report. The team set the requirements, reviewed and checked the results, and can explain every part of the project. All numbers come from the submitted code.
