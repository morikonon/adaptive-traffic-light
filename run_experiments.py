"""Full experiment: tune baselines, train Q-learning on 10 seeds, evaluate, ablate gamma, test other demands.

    python run_experiments.py           # ~5 min on an 8-core laptop
"""
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from traffic_env import TrafficIntersectionEnv
from agents import QLearningAgent, FixedTimePolicy, ActuatedPolicy, RandomPolicy, run_episode, evaluate

CONFIG = {
    "demand": "rush_flip",
    "episodes": 3000,
    "alpha": 0.1,
    "gamma": 0.9,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_fraction": 0.5,     # epsilon reaches its floor halfway through training
    "train_seeds": list(range(10)),
    "tune_episode_seeds": list(range(1_000, 1_030)),         # used to tune every method
    "eval_episode_seeds": list(range(500_000, 500_100)),     # held out, used only for final numbers
    "curve_every": 100,
    "curve_episode_seeds": list(range(1_000, 1_010)),
    "gamma_ablation": [0.0, 0.9, 0.99],
    "ablation_seeds": list(range(5)),
    "other_demands": ["balanced", "ns_heavy"],
}


def train_q(seed, gamma=CONFIG["gamma"], record_curve=True):
    c = CONFIG
    env = TrafficIntersectionEnv(demand=c["demand"])
    agent = QLearningAgent(alpha=c["alpha"], gamma=gamma, seed=seed)
    decay_episodes = c["epsilon_decay_fraction"] * c["episodes"]
    curve = []
    for ep in range(c["episodes"]):
        eps = max(c["epsilon_end"], c["epsilon_start"] - (c["epsilon_start"] - c["epsilon_end"]) * ep / decay_episodes)
        # training traffic never overlaps with the tuning or evaluation episodes
        run_episode(env, agent, seed=10_000_000 * (seed + 1) + ep, epsilon=eps, learn=True)
        if record_curve and (ep + 1) % c["curve_every"] == 0:
            curve.append(evaluate(agent, c["curve_episode_seeds"], c["demand"])["avg_queue"])
    return agent.q, curve


def tune_baselines():
    seeds, demand = CONFIG["tune_episode_seeds"], CONFIG["demand"]
    fixed = min(((evaluate(FixedTimePolicy(a, b), seeds, demand)["avg_queue"], (a, b))
                 for a, b in itertools.product(range(2, 31), repeat=2)))
    actuated = min(((evaluate(ActuatedPolicy(m, h), seeds, demand)["avg_queue"], (m, h))
                    for m, h in itertools.product(range(0, 16), range(0, 11))))
    return {"fixed_time": {"params": list(fixed[1]), "tune_avg_queue": fixed[0],
                           "grid": "g_ns, g_ew in 2..30"},
            "actuated": {"params": list(actuated[1]), "tune_avg_queue": actuated[0],
                         "grid": "min_green in 0..15, margin in 0..10"}}


def per_episode(policy, seeds, demand):
    env = TrafficIntersectionEnv(demand=demand)
    return [run_episode(env, policy, s) for s in seeds]


def summarise(runs):
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def agent_from(q):
    a = QLearningAgent()
    a.q = q
    return a


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    c = CONFIG

    with Pool() as pool:
        training = pool.map_async(train_q, c["train_seeds"])
        ablation_jobs = [(s, g) for g in c["gamma_ablation"] if g != c["gamma"] for s in c["ablation_seeds"]]
        ablation = pool.starmap_async(train_q, [(s, g, False) for s, g in ablation_jobs])
        baselines = tune_baselines()
        training, ablation = training.get(), ablation.get()
    print(f"training + tuning done in {time.time() - t0:.0f}s")
    with open("results/baselines.json", "w") as f:
        json.dump(baselines, f, indent=2)

    q_tables = [q for q, _ in training]
    for seed, q in zip(c["train_seeds"], q_tables):
        np.save(f"models/q_table_seed{seed}.npy", q)

    controllers = {
        "Random": RandomPolicy(seed=0),
        "Fixed-time (tuned)": FixedTimePolicy(*baselines["fixed_time"]["params"]),
        "Actuated rule (tuned)": ActuatedPolicy(*baselines["actuated"]["params"]),
    }
    results = {"config": c, "baselines": baselines, "demands": {}}
    for demand in [c["demand"]] + c["other_demands"]:
        block = {}
        for name, policy in controllers.items():
            if name == "Random":
                policy = RandomPolicy(seed=0)
            runs = per_episode(policy, c["eval_episode_seeds"], demand)
            block[name] = {"mean": summarise(runs),
                           "episode_std": {k: float(np.std([r[k] for r in runs])) for k in runs[0]},
                           "per_episode_avg_queue": [r["avg_queue"] for r in runs]}
        q_runs = [per_episode(agent_from(q), c["eval_episode_seeds"], demand) for q in q_tables]
        per_seed = [summarise(r) for r in q_runs]
        block["Q-learning"] = {
            "mean": {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]},
            "seed_std": {k: float(np.std([s[k] for s in per_seed], ddof=1)) for k in per_seed[0]},
            "per_seed": per_seed,
            "per_episode_avg_queue": np.mean([[r["avg_queue"] for r in runs] for runs in q_runs], axis=0).tolist(),
        }
        results["demands"][demand] = block

    results["learning_curves"] = {"every": c["curve_every"], "curves": [cv for _, cv in training]}

    abl = {str(c["gamma"]): [s["avg_queue"] for s in results["demands"][c["demand"]]["Q-learning"]["per_seed"][:len(c["ablation_seeds"])]]}
    for (s, g), (q, _) in zip(ablation_jobs, ablation):
        abl.setdefault(str(g), []).append(evaluate(agent_from(q), c["eval_episode_seeds"], c["demand"])["avg_queue"])
    results["gamma_ablation"] = abl

    with open("results/results.json", "w") as f:
        json.dump(results, f, indent=1)

    main_block = results["demands"][c["demand"]]
    lines = ["| Controller | Avg queue (veh) | Avg delay (s) | Throughput (veh/episode) | Switches | Blocked |",
             "|---|---|---|---|---|---|"]
    for name, r in main_block.items():
        m = r["mean"]
        sd = r.get("seed_std")
        fmt = (lambda k: f"{m[k]:.2f} ± {sd[k]:.2f}") if sd else (lambda k: f"{m[k]:.2f}")
        lines.append(f"| {name} | {fmt('avg_queue')} | {fmt('avg_delay_s')} | {m['throughput']:.1f} | {m['switches']:.1f} | {m['blocked']:.1f} |")
    table = "\n".join(lines)
    with open("results/results_table.md", "w") as f:
        f.write(table + "\n\nQ-learning: mean ± std over 10 training seeds; every controller is evaluated on the same 100 held-out episodes.\n")
    print(table)
    for d in c["other_demands"]:
        print(d, {n: round(r["mean"]["avg_queue"], 2) for n, r in results["demands"][d].items()})
    print("gamma ablation:", {g: round(float(np.mean(v)), 2) for g, v in abl.items()})
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
