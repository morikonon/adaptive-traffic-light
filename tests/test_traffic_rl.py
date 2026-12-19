"""Sanity checks for the environment and agents.

    python -m tests.test_traffic_rl        # or: python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np

if not __package__:   # also allow `python scripts/x.py` and the IDE Run button
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.env import TrafficIntersectionEnv, KEEP, SWITCH, NS_GREEN, EW_GREEN
from traffic_rl.agents import QLearningAgent, FixedTimePolicy, ActuatedPolicy, discretize, run_episode


def no_arrivals_env(**kw):
    env = TrafficIntersectionEnv(**kw)
    env.rates[:] = 0.0
    return env


def test_green_lanes_discharge_one_car_per_step():
    env = no_arrivals_env()
    env.reset(seed=0)
    env.queues[:] = [3, 1, 2, 2]
    obs, reward, *_ = env.step(KEEP)
    assert list(obs[:4]) == [2, 0, 2, 2]          # only N and S are served under NS green
    assert reward == -6.0


def test_switch_costs_yellow_steps_without_service():
    env = no_arrivals_env(yellow_steps=2)
    env.reset(seed=0)
    env.queues[:] = [5, 5, 5, 5]
    env.step(SWITCH)                               # yellow step 1
    obs, *_ = env.step(KEEP)                       # yellow step 2 -> phase flips
    assert list(obs[:4]) == [5, 5, 5, 5] and obs[4] == EW_GREEN and obs[5] == 0
    obs, *_ = env.step(KEEP)
    assert list(obs[:4]) == [5, 5, 4, 4]


def test_actions_ignored_during_yellow():
    env = no_arrivals_env(yellow_steps=3)
    env.reset(seed=0)
    env.step(SWITCH)
    obs, *_ = env.step(SWITCH)                     # must not restart or cancel the yellow
    assert obs[5] == 1 and obs[4] == NS_GREEN


def test_queue_cap_blocks_arrivals():
    env = TrafficIntersectionEnv(max_queue=2)
    env.rates[:] = 1.0
    env.reset(seed=0)
    blocked = 0
    for _ in range(5):
        obs, _, _, _, info = env.step(KEEP)
        blocked += info["blocked"]
    assert obs[:4].max() <= 2 and blocked > 0


def test_episode_is_truncated_not_terminated():
    env = TrafficIntersectionEnv(horizon=10)
    env.reset(seed=0)
    for t in range(10):
        _, _, terminated, truncated, _ = env.step(KEEP)
        assert not terminated
    assert truncated


def test_same_seed_same_episode():
    env = TrafficIntersectionEnv()
    a = run_episode(env, FixedTimePolicy(10, 10), seed=7)
    b = run_episode(env, FixedTimePolicy(10, 10), seed=7)
    assert a == b


def test_q_update_bootstraps_on_truncation():
    agent = QLearningAgent(alpha=1.0, gamma=0.5)
    obs = np.array([0, 0, 0, 0, 0, 0, 0]); nxt = np.array([1, 0, 0, 0, 0, 0, 1])
    agent.q[discretize(nxt)] = [-4.0, -10.0]
    agent.update(obs, KEEP, -1.0, nxt, terminated=False)
    assert agent.q[discretize(obs) + (KEEP,)] == -1.0 + 0.5 * -4.0
    agent.update(obs, KEEP, -1.0, nxt, terminated=True)
    assert agent.q[discretize(obs) + (KEEP,)] == -1.0


def test_policies():
    obs = np.array([0, 0, 4, 4, NS_GREEN, 0, 5])
    assert FixedTimePolicy(5, 5).act(obs) == SWITCH and FixedTimePolicy(6, 5).act(obs) == KEEP
    assert ActuatedPolicy(3, 3).act(obs) == SWITCH and ActuatedPolicy(6, 3).act(obs) == KEEP


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"all {len(tests)} tests passed")
