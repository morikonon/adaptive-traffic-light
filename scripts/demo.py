"""Live visual demo: the same traffic hits three controllers side by side.

    python -m scripts.demo                          # live window
    python -m scripts.demo --fps 4                  # slower, to point at single decisions
    python -m scripts.demo --save figures/demo.gif  # record a GIF instead

The Q-learning panel flags every moment where the tuned actuated rule, in the agent's own state,
would switch while the agent keeps the green.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

if not __package__:   # also allow `python scripts/x.py` and the IDE Run button
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.env import TrafficIntersectionEnv, NS_GREEN, KEEP, SWITCH
from traffic_rl.agents import QLearningAgent, FixedTimePolicy, ActuatedPolicy
from traffic_rl.paths import RESULTS, MODELS

GAP = 0.65          # distance between queued cars
ROAD = 1.0          # half-width of the box in the middle
LANE = 0.35         # offset of a lane from the road centre line
# for lanes N, S, E, W: direction in which the queue grows away from the box, and the lane offset
QUEUE_DIRECTION = [(0, 1), (0, -1), (1, 0), (-1, 0)]
LANE_OFFSET = [(-LANE, 0), (LANE, 0), (0, LANE), (0, -LANE)]


def load_controllers(seed):
    with open(RESULTS / "baselines.json") as f:
        best = json.load(f)
    agent = QLearningAgent()
    agent.q = np.load(MODELS / f"q_table_seed{seed}.npy")
    return [("Fixed-time (tuned)", FixedTimePolicy(*best["fixed_time"]["params"])),
            ("Actuated rule (tuned)", ActuatedPolicy(*best["actuated"]["params"])),
            (f"Q-learning (seed {seed})", agent)]


def car_positions(queues):
    points = []
    for n, (dx, dy), (ox, oy) in zip(queues, QUEUE_DIRECTION, LANE_OFFSET):
        distance = ROAD + 0.4 + GAP * np.arange(n)
        points.append(np.c_[ox + dx * distance, oy + dy * distance])
    return np.concatenate(points)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-seed", type=int, default=500_000)
    p.add_argument("--agent-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=360)
    p.add_argument("--save", default=None)
    p.add_argument("--fps", type=int, default=12)
    args = p.parse_args()

    controllers = load_controllers(args.agent_seed)
    envs = [TrafficIntersectionEnv() for _ in controllers]
    obs = [env.reset(seed=args.episode_seed)[0] for env in envs]   # identical arrivals for every controller
    totals = [0.0] * len(envs)

    fig, axes = plt.subplots(1, len(envs), figsize=(4.2 * len(envs), 4.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02, wspace=0.05)
    span = ROAD + 0.4 + GAP * 14      # queues longer than 14 cars run off the panel
    artists = []
    for ax, (name, _) in zip(axes, controllers):
        ax.set_xlim(-span, span); ax.set_ylim(-span, span); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(plt.Rectangle((-ROAD, -span), 2 * ROAD, 2 * span, color="#d9d9d9"))
        ax.add_patch(plt.Rectangle((-span, -ROAD), 2 * span, 2 * ROAD, color="#d9d9d9"))
        ns_light = plt.Circle((-ROAD - 0.9, ROAD + 0.9), 0.6)
        ew_light = plt.Circle((ROAD + 0.9, ROAD + 0.9), 0.6)
        ax.add_patch(ns_light); ax.add_patch(ew_light)
        ax.text(-ROAD - 0.9, ROAD + 1.8, "N-S", ha="center", fontsize=9)
        ax.text(ROAD + 0.9, ROAD + 1.8, "E-W", ha="center", fontsize=9)
        cars = ax.scatter([], [], s=24, marker="s", color="#1f4e79")
        ax.set_title(name, fontsize=12, fontweight="bold")
        info = ax.text(0, -span + 0.5, "", ha="center", va="bottom", fontsize=10, family="monospace")
        artists.append((ns_light, ew_light, cars, info))
    clock = fig.suptitle("")
    note = axes[-1].text(0, span - 0.3, "", ha="center", va="top", fontsize=10, color="#b35900", fontweight="bold")
    rule, agent_obs = controllers[1][1], lambda: obs[-1]
    hold = [0]

    def colour(green, yellow):
        return "#f2b705" if yellow else ("#2ca02c" if green else "#d62728")

    def update(t):
        # in the agent's own state: would the actuated rule switch while the agent keeps the green?
        o = agent_obs()
        if o[5] == 0 and rule.act(o) == SWITCH and controllers[-1][1].act(o) == KEEP:
            hold[0] = 8
        note.set_text("rule would SWITCH here,\nQ-learning keeps green" if hold[0] > 0 else "")
        hold[0] -= 1
        for i, ((_, ctrl), env) in enumerate(zip(controllers, envs)):
            obs[i], reward, *_ = env.step(ctrl.act(obs[i]))
            totals[i] += -reward
            q, phase, yellow = obs[i][:4], obs[i][4], obs[i][5] > 0
            ns_light, ew_light, cars, info = artists[i]
            ns_light.set_color(colour(phase == NS_GREEN, yellow))
            ew_light.set_color(colour(phase != NS_GREEN, yellow))
            cars.set_offsets(car_positions(q))
            info.set_text(f"queue now {q.sum():3d}   avg queue {totals[i] / (t + 1):5.2f}")
        rush = "N-S rush" if t < envs[0].horizon // 2 else "E-W rush"
        clock.set_text(f"time {2 * (t + 1):4d} s   ({rush})   same random arrivals in all three")
        return []

    anim = FuncAnimation(fig, update, frames=args.steps, interval=1000 / args.fps, repeat=False)
    if args.save:
        anim.save(args.save, writer=PillowWriter(fps=args.fps), dpi=75)
        print("saved", args.save, "final avg queues:", [round(x / args.steps, 2) for x in totals])
    else:
        plt.show()


if __name__ == "__main__":
    main()
