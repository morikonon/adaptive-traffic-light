"""Where the learned controller and the actuated rule disagree, and what the 4-second clearance costs.

Follows the Q-learning agent through the demo episode. At every step where the actuated rule would
switch but the agent keeps the green, it estimates the expected waiting over the next 40 s for both
choices from that exact state (500 random futures each, the agent's policy afterwards).

    python -m scripts.decision_moment      # prints all moments, draws figures/fig6_decision_moment.png
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __package__:   # also allow `python scripts/x.py` and the IDE Run button
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.env import TrafficIntersectionEnv, KEEP, SWITCH, NS_GREEN
from traffic_rl.agents import QLearningAgent, ActuatedPolicy
from traffic_rl.paths import RESULTS, MODELS, FIGURES

EPISODE_SEED = 500_000
FUTURES = 500
HORIZON = 20            # steps = 40 s


def expected_wait(env, first_action, agent):
    """Mean vehicle-seconds of waiting over the next HORIZON steps after `first_action`."""
    totals = []
    for k in range(FUTURES):
        sim = copy.deepcopy(env)
        sim.np_random = np.random.default_rng(k)     # same set of futures for both actions
        obs, reward, *_ = sim.step(first_action)
        total = -reward
        for _ in range(HORIZON - 1):
            obs, reward, terminated, truncated, _ = sim.step(agent.act(obs))
            total -= reward
            if terminated or truncated:
                break
        totals.append(2.0 * total)
    return float(np.mean(totals))


def find_moments(agent, rule):
    env = TrafficIntersectionEnv()
    obs, _ = env.reset(seed=EPISODE_SEED)
    moments, step, done = [], 0, False
    while not done:
        action = agent.act(obs)
        if obs[5] == 0 and action == KEEP and rule.act(obs) == SWITCH:
            moments.append({"step": step, "time_s": 2 * step, "obs": obs.tolist(),
                            "keep": expected_wait(env, KEEP, agent),
                            "switch": expected_wait(env, SWITCH, agent)})
        obs, _, terminated, truncated, _ = env.step(action)
        done, step = terminated or truncated, step + 1
    return moments


def draw(moment, moments):
    qn, qs, qe, qw, phase = moment["obs"][:5]
    green = "N-S" if phase == NS_GREEN else "E-W"
    red = "E-W" if phase == NS_GREEN else "N-S"
    green_q, red_q = (qn + qs, qe + qw) if phase == NS_GREEN else (qe + qw, qn + qs)
    keep_better = sum(m["switch"] > m["keep"] for m in moments)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1, 1.2]})
    ax.bar([0, 1], [moment["keep"], moment["switch"]], color=["#1f77b4", "#ff7f0e"])
    for x, v in enumerate([moment["keep"], moment["switch"]]):
        ax.text(x, v + 3, f"{v:.0f} veh·s", ha="center", fontsize=9)
    ax.set_xticks([0, 1], ["Keep green\n(Q-learning)", "Switch now\n(actuated rule)"])
    ax.set_ylabel("Expected waiting, next 40 s (veh·s)")
    ax.set_title(f"t = {moment['time_s']} s: {green} green, {green_q} cars on green, {red_q} on red", fontsize=10)
    ax.set_ylim(0, max(moment["keep"], moment["switch"]) * 1.2)

    bx.axis("off")
    bx.text(0, 1, "Why keeping wins here", fontsize=11, fontweight="bold", va="top")
    bx.text(0, 0.86,
            f"The rule switches because the red side has {red_q - green_q} more cars.\n"
            f"Switching now starts 4 s of clearance: nobody moves,\n"
            f"so the {green_q} cars still on green and the {red_q} on red all wait.\n"
            f"Keeping serves up to 2 cars per step first; the agent\n"
            f"switches once the green lanes are (almost) empty,\n"
            f"so the 4 s are paid while fewer cars are waiting.\n\n"
            f"Over the whole demo episode the two controllers disagree\n"
            f"like this {len(moments)} times; keeping is better in {keep_better},\n"
            f"switching would have been better in {len(moments) - keep_better}.",
            fontsize=9, va="top", family="monospace")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_decision_moment.png", dpi=160)


def main():
    with open(RESULTS / "baselines.json") as f:
        rule = ActuatedPolicy(*json.load(f)["actuated"]["params"])
    agent = QLearningAgent()
    agent.q = np.load(MODELS / "q_table_seed0.npy")
    moments = find_moments(agent, rule)
    for m in moments:
        print(f"t = {m['time_s']:3d} s  queues N,S,E,W = {m['obs'][:4]}  "
              f"keep {m['keep']:6.1f}  switch {m['switch']:6.1f}  veh·s over 40 s")
    shown = max(moments, key=lambda m: m["switch"] - m["keep"] if m["time_s"] < 200 else -1)
    draw(shown, moments)
    with open(RESULTS / "decision_moments.json", "w") as f:
        json.dump({"episode_seed": EPISODE_SEED, "futures": FUTURES, "horizon_steps": HORIZON,
                   "shown_time_s": shown["time_s"], "moments": moments}, f, indent=1)
    print(f"shown in figures/fig6_decision_moment.png: t = {shown['time_s']} s")


if __name__ == "__main__":
    main()
