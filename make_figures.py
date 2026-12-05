"""Build every report figure from results/ and models/ (run after run_experiments.py)."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from traffic_env import TrafficIntersectionEnv, NS_GREEN
from agents import (QLearningAgent, FixedTimePolicy, ActuatedPolicy, evaluate,
                    QUEUE_BINS, GREEN_BINS)

COLORS = {"Random": "#9e9e9e", "Fixed-time (tuned)": "#d62728",
          "Actuated rule (tuned)": "#ff7f0e", "Q-learning": "#1f77b4"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

with open("results/results.json") as f:
    R = json.load(f)
C, B = R["config"], R["baselines"]
os.makedirs("figures", exist_ok=True)
fixed = FixedTimePolicy(*B["fixed_time"]["params"])
actuated = ActuatedPolicy(*B["actuated"]["params"])
agent = QLearningAgent(); agent.q = np.load("models/q_table_seed0.npy")


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"figures/{name}", dpi=160); plt.close(fig)


# 1. learning curve
curves = np.array(R["learning_curves"]["curves"])
x = np.arange(1, curves.shape[1] + 1) * R["learning_curves"]["every"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
m, s = curves.mean(0), curves.std(0)
ax.plot(x, m, color=COLORS["Q-learning"], lw=2, label=f"Q-learning (mean ± std, {len(curves)} seeds)")
ax.fill_between(x, m - s, m + s, color=COLORS["Q-learning"], alpha=0.2)
for name, pol in [("Fixed-time (tuned)", fixed), ("Actuated rule (tuned)", actuated)]:
    ax.axhline(evaluate(pol, C["curve_episode_seeds"], C["demand"])["avg_queue"], color=COLORS[name], ls="--", label=name)
ax.axvline(C["epsilon_decay_fraction"] * C["episodes"], color="k", lw=0.8, ls=":")
ax.text(C["epsilon_decay_fraction"] * C["episodes"], 6.5, " ε reaches 0.05", fontsize=8)
ax.set_yscale("log"); ax.set_yticks([5, 10, 20, 50], ["5", "10", "20", "50"]); ax.minorticks_off()
ax.set_xlabel("Training episode"); ax.set_ylabel("Greedy avg queue (vehicles)")
ax.set_title("Learning curve (greedy policy on 10 tuning episodes)")
ax.legend(fontsize=8, loc="upper right"); save(fig, "fig1_learning_curve.png")

# 2. main comparison on held-out episodes
main = R["demands"][C["demand"]]
names = ["Fixed-time (tuned)", "Actuated rule (tuned)", "Q-learning"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})
delays = [main[n]["mean"]["avg_delay_s"] for n in names]
err = [0, 0, main["Q-learning"]["seed_std"]["avg_delay_s"]]
bars = a1.bar(range(3), delays, yerr=err, capsize=5, color=[COLORS[n] for n in names])
for b, d in zip(bars, delays):
    a1.text(b.get_x() + b.get_width() / 2, d + 0.4, f"{d:.1f} s", ha="center", fontsize=9)
a1.set_xticks(range(3), ["Fixed-time", "Actuated\nrule", "Q-learning"])
a1.set_ylabel("Average delay per vehicle (s)"); a1.set_title("Held-out episodes (100)")
data = [main[n]["per_episode_avg_queue"] for n in names]
bp = a2.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False)
for patch, n in zip(bp["boxes"], names):
    patch.set_facecolor(COLORS[n]); patch.set_alpha(0.6)
a2.set_yticks([1, 2, 3], ["Fixed-time", "Actuated", "Q-learning"])
a2.set_xlabel("Avg queue per episode (vehicles)"); a2.set_title("Spread over the 100 episodes")
save(fig, "fig2_comparison.png")

# 3. one episode, queues over time
fig, axes = plt.subplots(3, 1, figsize=(9, 5.2), sharex=True, sharey=True)
for ax, (name, pol) in zip(axes, [("Fixed-time (tuned)", fixed), ("Actuated rule (tuned)", actuated), ("Q-learning", agent)]):
    env = TrafficIntersectionEnv(demand=C["demand"])
    obs, _ = env.reset(seed=C["eval_episode_seeds"][0])
    ns, ew, ph, done = [], [], [], False
    while not done:
        obs, _, term, trunc, _ = env.step(pol.act(obs)); done = term or trunc
        ns.append(obs[0] + obs[1]); ew.append(obs[2] + obs[3]); ph.append(obs[4] == NS_GREEN and obs[5] == 0)
    t = 2 * np.arange(1, len(ns) + 1)
    ax.fill_between(t, 0, 1, where=ph, transform=ax.get_xaxis_transform(), color="#2ca02c", alpha=0.08, step="pre")
    ax.plot(t, ns, label="N-S queue", color="#1f4e79"); ax.plot(t, ew, label="E-W queue", color="#c55a11")
    ax.axvline(360, color="k", lw=0.8, ls=":")
    ax.set_title(f"{name}: avg queue {np.mean(np.add(ns, ew)):.2f}", fontsize=10, loc="left")
axes[0].legend(loc="upper right", fontsize=8, ncol=2)
axes[0].text(362, axes[0].get_ylim()[1] * 0.9, "demand flips: E-W rush", fontsize=8)
axes[-1].set_xlabel("Time (s)  — green shading = N-S has green")
fig.supylabel("Vehicles waiting")
save(fig, "fig3_episode_timeline.png")

# 4. learned policy, masked to the states the greedy policy actually reaches on held-out episodes
from agents import discretize
visits = np.zeros(agent.q.shape[:-1])
env = TrafficIntersectionEnv(demand=C["demand"])
for seed in C["eval_episode_seeds"]:
    obs, _ = env.reset(seed=seed); done = False
    while not done:
        visits[discretize(obs)] += 1
        obs, _, term, trunc, _ = env.step(agent.act(obs)); done = term or trunc
labels = [f"{a}-{b - 1}" for a, b in zip([0, *QUEUE_BINS[:-1]], QUEUE_BINS)] + [f"{QUEUE_BINS[-1]}+"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
gt = 2
for ax, phase in zip(axes, [NS_GREEN, 1]):
    qs = agent.q[:, :, phase, 0, gt, :]
    grid = np.where(visits[:, :, phase, 0, gt] == 0, np.nan, np.argmax(qs, axis=-1).astype(float))
    ax.imshow(grid, origin="lower", cmap=matplotlib.colors.ListedColormap(["#2ca02c", "#d62728"]), vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, fontsize=7); ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Queue on the RED axis"); ax.set_ylabel("Queue on the GREEN axis")
    ax.set_title(("N-S" if phase == NS_GREEN else "E-W") + f" has green for {GREEN_BINS[1]}–{GREEN_BINS[2] - 1} steps", fontsize=10)
fig.suptitle("Learned greedy action (seed 0): green = keep, red = switch, white = not reached by the learned policy", fontsize=10)
save(fig, "fig4_learned_policy.png")

print("share of greedy time steps in green-phase states:", round(visits[:, :, :, 0, :].sum() / visits.sum(), 3))

# 5. robustness to other demand and gamma ablation
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw={"width_ratios": [1.5, 1]})
demands = [C["demand"]] + C["other_demands"]
w = 0.26
for i, n in enumerate(names):
    vals = [R["demands"][d][n]["mean"]["avg_queue"] for d in demands]
    errs = [R["demands"][d][n].get("seed_std", {}).get("avg_queue", 0) for d in demands]
    a1.bar(np.arange(3) + (i - 1) * w, vals, w, yerr=errs, capsize=3, color=COLORS[n], label=n)
a1.set_xticks(range(3), ["rush_flip\n(trained on)", "balanced\n(unseen)", "ns_heavy\n(unseen)"])
a1.set_ylabel("Avg queue (vehicles)"); a1.legend(fontsize=8)
a1.set_title("Same controllers on other demand patterns")
abl = R["gamma_ablation"]
gs = sorted(abl, key=float)
a2.bar(range(len(gs)), [np.mean(abl[g]) for g in gs], yerr=[np.std(abl[g], ddof=1) for g in gs],
       capsize=4, color=COLORS["Q-learning"], alpha=0.8)
for i, g in enumerate(gs):
    a2.scatter([i] * len(abl[g]), abl[g], color="k", s=10, zorder=3)
a2.set_xticks(range(len(gs)), [f"γ = {g}" for g in gs])
a2.set_ylabel("Avg queue (vehicles)"); a2.set_title(f"Discount factor ({len(abl[gs[0]])} seeds each)")
save(fig, "fig5_robustness_gamma.png")
print("figures written to figures/")
