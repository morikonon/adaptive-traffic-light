"""Follow-up experiment: does telling the agent the demand regime fix the state aliasing?

The main agent cannot tell whether the N-S rush or the E-W rush is on, so identical queues before
and after the flip share one Q-value. Here the observation gets one extra bit (0 before the flip,
1 after) and the Q-table one extra dimension (1620 -> 3240 states). Everything else is the same as
the main run: 10 training seeds, the same training traffic, epsilon schedule and hyperparameters,
and the same 100 held-out evaluation episodes. Because the bigger table sees each state half as
often, both agents are also compared with twice the training budget.

    python -m scripts.regime_feature      # about 8 minutes; needs results/ and models/ from scripts.run_experiments
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __package__:   # also allow `python scripts/x.py` and the IDE Run button
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.env import TrafficIntersectionEnv
from traffic_rl.agents import QLearningAgent, STATE_SHAPE, discretize
from traffic_rl.paths import RESULTS, MODELS, FIGURES
from scripts.run_experiments import CONFIG, train_q


class RegimeEnv(TrafficIntersectionEnv):
    """Same intersection; the observation also says which half of the episode the next step is in."""

    def _obs(self):
        return np.append(super()._obs(), int(self.t >= self.horizon // 2))


class RegimeAgent(QLearningAgent):
    state_shape = STATE_SHAPE + (2,)

    @staticmethod
    def state(obs):
        return discretize(obs[:7]) + (int(obs[7]),)


def train(job):
    """Worker: (use_regime_bit, episodes, seed) -> (Q-table, learning curve)."""
    use_regime, episodes, seed = job
    CONFIG["episodes"] = episodes          # read by train_q and its epsilon schedule
    if use_regime:
        return train_q(seed, env_cls=RegimeEnv, agent_cls=RegimeAgent)
    return train_q(seed)


def episode_queues(agent, env_cls):
    """Per-episode average queue and the average queue in each half, over the held-out episodes."""
    env = env_cls(demand=CONFIG["demand"])
    half = env.horizon // 2
    whole, first, second = [], [], []
    for s in CONFIG["eval_episode_seeds"]:
        obs, _ = env.reset(seed=s)
        queues, done = [], False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
            queues.append(-reward)
            done = terminated or truncated
        whole.append(np.mean(queues)); first.append(np.mean(queues[:half])); second.append(np.mean(queues[half:]))
    return np.array(whole), np.array(first), np.array(second)


def load(agent_cls, q):
    agent = agent_cls()
    agent.q = q
    return agent


def summarise(base, regime):
    """base / regime: per seed, the (whole, first half, second half) queues over the held-out episodes."""
    b = np.array([x[0].mean() for x in base])
    r = np.array([x[0].mean() for x in regime])
    # average the 10 agents per episode, then pair episode by episode
    diff = np.mean([x[0] for x in base], axis=0) - np.mean([x[0] for x in regime], axis=0)
    half = lambda runs, i: float(np.mean([x[i].mean() for x in runs]))
    return {"base_per_seed": b.tolist(), "regime_per_seed": r.tolist(),
            "base_mean": float(b.mean()), "base_std": float(b.std(ddof=1)),
            "regime_mean": float(r.mean()), "regime_std": float(r.std(ddof=1)),
            "seeds_improved": int((r < b).sum()), "episodes_improved": int((diff > 0).sum()),
            "episode_gap_mean": float(diff.mean()), "episode_gap_std": float(diff.std(ddof=1)),
            "first_half": {"base": half(base, 1), "regime": half(regime, 1)},
            "second_half": {"base": half(base, 2), "regime": half(regime, 2)}}


def main():
    seeds, budgets = CONFIG["train_seeds"], [CONFIG["episodes"], 2 * CONFIG["episodes"]]
    # the main agents (3000 episodes) are already saved by run_experiments.py
    jobs = [(True, n, k) for n in budgets for k in seeds] + [(False, budgets[1], k) for k in seeds]
    with Pool() as pool:
        trained = dict(zip(jobs, pool.map(train, jobs)))

    with open(RESULTS / "results.json") as f:
        main_results = json.load(f)
    rule = main_results["demands"][CONFIG["demand"]]["Actuated rule (tuned)"]["mean"]["avg_queue"]
    saved = [(np.load(MODELS / f"q_table_seed{k}.npy"), main_results["learning_curves"]["curves"][k]) for k in seeds]

    out = {"description": "Q-learning with an extra state bit for the demand regime (before / after the flip)",
           "states": int(np.prod(RegimeAgent.state_shape)), "actuated_rule": rule, "budgets": {}}
    for n in budgets:
        base_q = saved if n == budgets[0] else [trained[(False, n, k)] for k in seeds]
        reg_q = [trained[(True, n, k)] for k in seeds]
        base = [episode_queues(load(QLearningAgent, q), TrafficIntersectionEnv) for q, _ in base_q]
        regime = [episode_queues(load(RegimeAgent, q), RegimeEnv) for q, _ in reg_q]
        block = summarise(base, regime)
        block["base_curves"] = [c for _, c in base_q]
        block["regime_curves"] = [c for _, c in reg_q]
        out["budgets"][str(n)] = block
        print(f"--- {n} training episodes ---")
        print(f"avg queue, Q-learning:          {block['base_mean']:.2f} ± {block['base_std']:.2f}")
        print(f"avg queue, Q-learning + regime: {block['regime_mean']:.2f} ± {block['regime_std']:.2f}"
              f"   (actuated rule {rule:.2f})")
        print(f"seeds improved {block['seeds_improved']}/10, episodes improved {block['episodes_improved']}/100, "
              f"gap {block['episode_gap_mean']:.2f} ± {block['episode_gap_std']:.2f}")
        print("first half  base / regime:", round(block["first_half"]["base"], 2), round(block["first_half"]["regime"], 2))
        print("second half base / regime:", round(block["second_half"]["base"], 2), round(block["second_half"]["regime"], 2))

    with open(RESULTS / "regime_feature.json", "w") as f:
        json.dump(out, f, indent=1)
    draw(out)


def draw(out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    longest = out["budgets"][max(out["budgets"], key=int)]
    every = CONFIG["curve_every"]
    for curves, label, colour in [(longest["base_curves"], "Q-learning", "#1f77b4"),
                                  (longest["regime_curves"], "Q-learning + regime bit", "#2ca02c")]:
        c = np.array(curves)
        x = every * np.arange(1, c.shape[1] + 1)
        ax.plot(x, np.median(c, 0), color=colour, label=label)
        ax.fill_between(x, np.percentile(c, 25, 0), np.percentile(c, 75, 0), color=colour, alpha=0.2)
    ax.axhline(out["actuated_rule"], color="#7f7f7f", ls="--", lw=1, label="Actuated rule (tuned)")
    ax.set_ylim(4, 12); ax.set_xlabel("Training episode"); ax.set_ylabel("Avg queue (veh), tuning episodes")
    ax.set_title("Learning curves (median and interquartile range, 10 seeds)", fontsize=10); ax.legend(fontsize=8)

    labels, x = list(out["budgets"]), np.arange(len(out["budgets"]))
    for shift, key, label, colour in [(-0.2, "base", "Q-learning", "#1f77b4"),
                                      (0.2, "regime", "Q-learning + regime bit", "#2ca02c")]:
        means = [out["budgets"][n][f"{key}_mean"] for n in labels]
        stds = [out["budgets"][n][f"{key}_std"] for n in labels]
        bx.bar(x + shift, means, 0.4, yerr=stds, capsize=4, color=colour, label=label)
        for xi, m in zip(x + shift, means):
            bx.text(xi, 4.05, f"{m:.2f}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    bx.axhline(out["actuated_rule"], color="#7f7f7f", ls="--", lw=1, label="Actuated rule (tuned)")
    bx.set_ylim(4, 6.6); bx.set_xticks(x, [f"{n} episodes" for n in labels])
    bx.set_ylabel("Avg queue (veh), 100 held-out episodes"); bx.set_title("Mean ± std over 10 seeds", fontsize=10)
    bx.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_regime_feature.png", dpi=160)


if __name__ == "__main__":
    main()
