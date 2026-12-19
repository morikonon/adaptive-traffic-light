"""Full experiment: tune the baselines, train Q-learning on 10 seeds, evaluate everything on
held-out traffic, test unseen demand patterns and run a discount-factor ablation.

    python -m scripts.run_experiments      # about 4 minutes on an 8-core laptop CPU
"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

if not __package__:   # also allow `python scripts/x.py` and the IDE Run button
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.env import TrafficIntersectionEnv
from traffic_rl.agents import QLearningAgent, FixedTimePolicy, ActuatedPolicy, RandomPolicy, run_episode, evaluate
from traffic_rl.paths import RESULTS, MODELS

CONFIG = {
    "demand": "rush_flip",
    "episodes": 3000,
    "alpha": 0.1,
    "gamma": 0.9,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_fraction": 0.5,                            # epsilon reaches its floor halfway through training
    "train_seeds": list(range(10)),
    "tune_episode_seeds": list(range(1_000, 1_030)),          # used to tune every method
    "eval_episode_seeds": list(range(500_000, 500_100)),      # held out, used only for the final numbers
    "curve_every": 100,
    "curve_episode_seeds": list(range(1_000, 1_010)),
    "gamma_ablation": [0.0, 0.9, 0.99],
    "ablation_seeds": list(range(5)),
    "other_demands": ["balanced", "ns_heavy"],
}


def epsilon_at(episode):
    c = CONFIG
    decay_episodes = c["epsilon_decay_fraction"] * c["episodes"]
    return max(c["epsilon_end"], c["epsilon_start"] - (c["epsilon_start"] - c["epsilon_end"]) * episode / decay_episodes)


def train_q(seed, gamma=CONFIG["gamma"], record_curve=True,
            env_cls=TrafficIntersectionEnv, agent_cls=QLearningAgent):
    """Train one Q-learning agent; returns its Q-table and the greedy learning curve."""
    c = CONFIG
    env = env_cls(demand=c["demand"])
    agent = agent_cls(alpha=c["alpha"], gamma=gamma, seed=seed)
    curve = []
    for episode in range(c["episodes"]):
        # training traffic never overlaps with the tuning or evaluation episodes
        traffic_seed = 10_000_000 * (seed + 1) + episode
        run_episode(env, agent, seed=traffic_seed, epsilon=epsilon_at(episode), learn=True)
        if record_curve and (episode + 1) % c["curve_every"] == 0:
            curve.append(evaluate(agent, c["curve_episode_seeds"], c["demand"], env_cls)["avg_queue"])
    return agent.q, curve


def grid_search(make_policy, grid):
    seeds, demand = CONFIG["tune_episode_seeds"], CONFIG["demand"]
    score, params = min((evaluate(make_policy(*p), seeds, demand)["avg_queue"], p) for p in grid)
    return {"params": list(params), "tune_avg_queue": score}


def tune_baselines():
    fixed = grid_search(FixedTimePolicy, itertools.product(range(2, 31), repeat=2))
    actuated = grid_search(ActuatedPolicy, itertools.product(range(0, 16), range(0, 11)))
    fixed["grid"] = "g_ns, g_ew in 2..30"
    actuated["grid"] = "min_green in 0..15, margin in 0..10"
    return {"fixed_time": fixed, "actuated": actuated}


def make_baselines(tuned):
    # built fresh for every demand pattern so the random controller always starts from the same RNG state
    return {
        "Random": RandomPolicy(seed=0),
        "Fixed-time (tuned)": FixedTimePolicy(*tuned["fixed_time"]["params"]),
        "Actuated rule (tuned)": ActuatedPolicy(*tuned["actuated"]["params"]),
    }


def agent_from(q):
    agent = QLearningAgent()
    agent.q = q
    return agent


def run_episodes(policy, demand):
    env = TrafficIntersectionEnv(demand=demand)
    return [run_episode(env, policy, s) for s in CONFIG["eval_episode_seeds"]]


def mean_of(runs, stat=np.mean, **kw):
    return {k: float(stat([r[k] for r in runs], **kw)) for k in runs[0]}


def evaluate_demand(demand, tuned, q_tables):
    block = {}
    for name, policy in make_baselines(tuned).items():
        runs = run_episodes(policy, demand)
        block[name] = {"mean": mean_of(runs),
                       "episode_std": mean_of(runs, np.std),
                       "per_episode_avg_queue": [r["avg_queue"] for r in runs]}
    q_runs = [run_episodes(agent_from(q), demand) for q in q_tables]
    per_seed = [mean_of(runs) for runs in q_runs]
    block["Q-learning"] = {
        "mean": mean_of(per_seed),
        "seed_std": mean_of(per_seed, np.std, ddof=1),
        "per_seed": per_seed,
        # averaged over the 10 agents, so it can be paired episode by episode with the baselines
        "per_episode_avg_queue": np.mean([[r["avg_queue"] for r in runs] for runs in q_runs], axis=0).tolist(),
    }
    return block


def results_table(block):
    lines = ["| Controller | Avg queue (veh) | Avg delay (s) | Throughput (veh/episode) | Switches | Blocked |",
             "|---|---|---|---|---|---|"]
    for name, r in block.items():
        m, sd = r["mean"], r.get("seed_std")
        cell = lambda k: f"{m[k]:.2f} ± {sd[k]:.2f}" if sd else f"{m[k]:.2f}"
        lines.append(f"| {name} | {cell('avg_queue')} | {cell('avg_delay_s')} | "
                     f"{m['throughput']:.1f} | {m['switches']:.1f} | {m['blocked']:.1f} |")
    return "\n".join(lines)


def main():
    t0 = time.time()
    c = CONFIG
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    # Q-learning runs in worker processes while the baselines are tuned in this one
    ablation_jobs = [(seed, g) for g in c["gamma_ablation"] if g != c["gamma"] for seed in c["ablation_seeds"]]
    with Pool() as pool:
        training = pool.map_async(train_q, c["train_seeds"])
        ablation = pool.starmap_async(train_q, [(seed, g, False) for seed, g in ablation_jobs])
        tuned = tune_baselines()
        training, ablation = training.get(), ablation.get()
    print(f"training + tuning done in {time.time() - t0:.0f}s")

    with open(RESULTS / "baselines.json", "w") as f:
        json.dump(tuned, f, indent=2)
    q_tables = [q for q, _ in training]
    for seed, q in zip(c["train_seeds"], q_tables):
        np.save(MODELS / f"q_table_seed{seed}.npy", q)

    results = {"config": c, "baselines": tuned, "demands": {}}
    for demand in [c["demand"]] + c["other_demands"]:
        results["demands"][demand] = evaluate_demand(demand, tuned, q_tables)
    results["learning_curves"] = {"every": c["curve_every"], "curves": [curve for _, curve in training]}

    # the gamma = 0.9 entry reuses the main agents with the same seeds as the other gammas
    main_per_seed = results["demands"][c["demand"]]["Q-learning"]["per_seed"]
    ablation_results = {str(c["gamma"]): [s["avg_queue"] for s in main_per_seed[:len(c["ablation_seeds"])]]}
    for (_, g), (q, _) in zip(ablation_jobs, ablation):
        score = evaluate(agent_from(q), c["eval_episode_seeds"], c["demand"])["avg_queue"]
        ablation_results.setdefault(str(g), []).append(score)
    results["gamma_ablation"] = ablation_results

    with open(RESULTS / "results.json", "w") as f:
        json.dump(results, f, indent=1)
    table = results_table(results["demands"][c["demand"]])
    with open(RESULTS / "results_table.md", "w") as f:
        f.write(table + "\n\nQ-learning: mean ± std over 10 training seeds; "
                        "every controller is evaluated on the same 100 held-out episodes.\n")

    print(table)
    for d in c["other_demands"]:
        print(d, {n: round(r["mean"]["avg_queue"], 2) for n, r in results["demands"][d].items()})
    print("gamma ablation:", {g: round(float(np.mean(v)), 2) for g, v in ablation_results.items()})
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
