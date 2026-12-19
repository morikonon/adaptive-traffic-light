"""Draw every report figure from results/ and models/ (run after scripts.run_experiments).

    python -m scripts.make_figures
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __package__:   # also allow `python scripts/x.py` and the IDE Run button
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.env import TrafficIntersectionEnv, NS_GREEN, EW_GREEN
from traffic_rl.paths import RESULTS, MODELS, FIGURES
from traffic_rl.agents import (QLearningAgent, FixedTimePolicy, ActuatedPolicy, evaluate, discretize,
                    QUEUE_BINS, GREEN_BINS)

COLORS = {"Fixed-time (tuned)": "#d62728", "Actuated rule (tuned)": "#ff7f0e", "Q-learning": "#1f77b4"}
COMPARED = list(COLORS)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)


def rollout(env, policy, seed):
    """Yield (obs before the step, obs after the step) for one greedy episode."""
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        nxt, _, terminated, truncated, _ = env.step(policy.act(obs))
        yield obs, nxt
        obs, done = nxt, terminated or truncated


def learning_curve(R, controllers):
    C = R["config"]
    curves = np.array(R["learning_curves"]["curves"])
    x = np.arange(1, curves.shape[1] + 1) * R["learning_curves"]["every"]
    mean, std = curves.mean(0), curves.std(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(x, mean, color=COLORS["Q-learning"], lw=2, label=f"Q-learning (mean ± std, {len(curves)} seeds)")
    ax.fill_between(x, mean - std, mean + std, color=COLORS["Q-learning"], alpha=0.2)
    for name in ["Fixed-time (tuned)", "Actuated rule (tuned)"]:
        level = evaluate(controllers[name], C["curve_episode_seeds"], C["demand"])["avg_queue"]
        ax.axhline(level, color=COLORS[name], ls="--", label=name)
    decay_end = C["epsilon_decay_fraction"] * C["episodes"]
    ax.axvline(decay_end, color="k", lw=0.8, ls=":")
    ax.text(decay_end, 6.5, " ε reaches 0.05", fontsize=8)
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 20, 50], ["5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Greedy avg queue (vehicles)")
    ax.set_title("Learning curve (greedy policy on 10 tuning episodes)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig1_learning_curve.png")


def comparison(R):
    block = R["demands"][R["config"]["demand"]]
    fig, (bars_ax, box_ax) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})
    delays = [block[n]["mean"]["avg_delay_s"] for n in COMPARED]
    errors = [0, 0, block["Q-learning"]["seed_std"]["avg_delay_s"]]
    bars = bars_ax.bar(range(3), delays, yerr=errors, capsize=5, color=[COLORS[n] for n in COMPARED])
    for bar, delay in zip(bars, delays):
        bars_ax.text(bar.get_x() + bar.get_width() / 2, delay + 0.4, f"{delay:.1f} s", ha="center", fontsize=9)
    bars_ax.set_xticks(range(3), ["Fixed-time", "Actuated\nrule", "Q-learning"])
    bars_ax.set_ylabel("Average delay per vehicle (s)")
    bars_ax.set_title("Held-out episodes (100)")

    boxes = box_ax.boxplot([block[n]["per_episode_avg_queue"] for n in COMPARED],
                           vert=False, patch_artist=True, widths=0.6, showfliers=False)
    for patch, name in zip(boxes["boxes"], COMPARED):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.6)
    box_ax.set_yticks([1, 2, 3], ["Fixed-time", "Actuated", "Q-learning"])
    box_ax.set_xlabel("Avg queue per episode (vehicles)")
    box_ax.set_title("Spread over the 100 episodes")
    save(fig, "fig2_comparison.png")


def episode_timeline(R, controllers):
    C = R["config"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.2), sharex=True, sharey=True)
    for ax, name in zip(axes, COMPARED):
        env = TrafficIntersectionEnv(demand=C["demand"])
        steps = [nxt for _, nxt in rollout(env, controllers[name], C["eval_episode_seeds"][0])]
        ns = [o[0] + o[1] for o in steps]
        ew = [o[2] + o[3] for o in steps]
        ns_green = [o[4] == NS_GREEN and o[5] == 0 for o in steps]
        t = 2 * np.arange(1, len(steps) + 1)
        ax.fill_between(t, 0, 1, where=ns_green, transform=ax.get_xaxis_transform(),
                        color="#2ca02c", alpha=0.08, step="pre")
        ax.plot(t, ns, label="N-S queue", color="#1f4e79")
        ax.plot(t, ew, label="E-W queue", color="#c55a11")
        ax.axvline(360, color="k", lw=0.8, ls=":")
        ax.set_title(f"{name}: avg queue {np.mean(np.add(ns, ew)):.2f}", fontsize=10, loc="left")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].text(362, axes[0].get_ylim()[1] * 0.9, "demand flips: E-W rush", fontsize=8)
    axes[-1].set_xlabel("Time (s)  — green shading = N-S has green")
    fig.supylabel("Vehicles waiting")
    save(fig, "fig3_episode_timeline.png")


def learned_policy(R, agent):
    C = R["config"]
    # only show states the greedy policy actually reaches on the held-out episodes
    visits = np.zeros(agent.q.shape[:-1])
    env = TrafficIntersectionEnv(demand=C["demand"])
    for seed in C["eval_episode_seeds"]:
        for obs, _ in rollout(env, agent, seed):
            visits[discretize(obs)] += 1

    labels = [f"{a}-{b - 1}" for a, b in zip([0, *QUEUE_BINS[:-1]], QUEUE_BINS)] + [f"{QUEUE_BINS[-1]}+"]
    green_bin = 2
    cmap = matplotlib.colors.ListedColormap(["#2ca02c", "#d62728"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, phase in zip(axes, [NS_GREEN, EW_GREEN]):
        greedy = np.argmax(agent.q[:, :, phase, 0, green_bin, :], axis=-1).astype(float)
        grid = np.where(visits[:, :, phase, 0, green_bin] == 0, np.nan, greedy)
        ax.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=45, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xlabel("Queue on the RED axis")
        ax.set_ylabel("Queue on the GREEN axis")
        axis_name = "N-S" if phase == NS_GREEN else "E-W"
        ax.set_title(f"{axis_name} has green for {GREEN_BINS[1]}–{GREEN_BINS[2] - 1} steps", fontsize=10)
    fig.suptitle("Learned greedy action (seed 0): green = keep, red = switch, "
                 "white = not reached by the learned policy", fontsize=10)
    save(fig, "fig4_learned_policy.png")


def robustness_and_gamma(R):
    C = R["config"]
    demands = [C["demand"]] + C["other_demands"]
    fig, (demand_ax, gamma_ax) = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw={"width_ratios": [1.5, 1]})
    width = 0.26
    for i, name in enumerate(COMPARED):
        values = [R["demands"][d][name]["mean"]["avg_queue"] for d in demands]
        errors = [R["demands"][d][name].get("seed_std", {}).get("avg_queue", 0) for d in demands]
        demand_ax.bar(np.arange(3) + (i - 1) * width, values, width, yerr=errors, capsize=3,
                      color=COLORS[name], label=name)
    demand_ax.set_xticks(range(3), ["rush_flip\n(trained on)", "balanced\n(unseen)", "ns_heavy\n(unseen)"])
    demand_ax.set_ylabel("Avg queue (vehicles)")
    demand_ax.legend(fontsize=8)
    demand_ax.set_title("Same controllers on other demand patterns")

    ablation = R["gamma_ablation"]
    gammas = sorted(ablation, key=float)
    gamma_ax.bar(range(len(gammas)), [np.mean(ablation[g]) for g in gammas],
                 yerr=[np.std(ablation[g], ddof=1) for g in gammas], capsize=4, color=COLORS["Q-learning"], alpha=0.8)
    for i, g in enumerate(gammas):
        gamma_ax.scatter([i] * len(ablation[g]), ablation[g], color="k", s=10, zorder=3)
    gamma_ax.set_xticks(range(len(gammas)), [f"γ = {g}" for g in gammas])
    gamma_ax.set_ylabel("Avg queue (vehicles)")
    gamma_ax.set_title(f"Discount factor ({len(ablation[gammas[0]])} seeds each)")
    save(fig, "fig5_robustness_gamma.png")


def main():
    with open(RESULTS / "results.json") as f:
        R = json.load(f)
    tuned = R["baselines"]
    agent = QLearningAgent()
    agent.q = np.load(MODELS / "q_table_seed0.npy")
    controllers = {"Fixed-time (tuned)": FixedTimePolicy(*tuned["fixed_time"]["params"]),
                   "Actuated rule (tuned)": ActuatedPolicy(*tuned["actuated"]["params"]),
                   "Q-learning": agent}
    FIGURES.mkdir(exist_ok=True)
    learning_curve(R, controllers)
    comparison(R)
    episode_timeline(R, controllers)
    learned_policy(R, agent)
    robustness_and_gamma(R)
    print("figures written to figures/")


if __name__ == "__main__":
    main()
