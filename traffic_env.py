"""Single four-way intersection with a two-phase traffic light (Gymnasium API).

One step is 2 seconds. Approaches are ordered N, S, E, W.
Phase 0 gives green to N+S, phase 1 gives green to E+W.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

N, S, E, W = range(4)
NS_GREEN, EW_GREEN = 0, 1
KEEP, SWITCH = 0, 1

DEMANDS = {
    # per-lane arrival probability per step for (N, S, E, W) in the first and second half of an episode
    "rush_flip": ((0.40, 0.40, 0.15, 0.15), (0.15, 0.15, 0.40, 0.40)),
    "balanced": ((0.28, 0.28, 0.28, 0.28), (0.28, 0.28, 0.28, 0.28)),
    "ns_heavy": ((0.45, 0.45, 0.12, 0.12), (0.45, 0.45, 0.12, 0.12)),
}


class TrafficIntersectionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, demand="rush_flip", horizon=360, yellow_steps=2, max_queue=30):
        self.rates = np.array(DEMANDS[demand], dtype=float)
        self.demand = demand
        self.horizon = horizon
        self.yellow_steps = yellow_steps
        self.max_queue = max_queue
        # observation: queues N,S,E,W, current phase, yellow steps left, steps since green started
        self.observation_space = spaces.Box(
            low=0, high=max(max_queue, horizon), shape=(7,), dtype=np.int64)
        self.action_space = spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.queues = np.zeros(4, dtype=np.int64)
        self.phase = NS_GREEN
        self.yellow_left = 0
        self.green_time = 0
        self.t = 0
        return self._obs(), {}

    def _obs(self):
        return np.array([*self.queues, self.phase, self.yellow_left, self.green_time], dtype=np.int64)

    def step(self, action):
        departed = np.zeros(4, dtype=np.int64)
        if self.yellow_left == 0 and action == SWITCH:
            self.yellow_left = self.yellow_steps
        if self.yellow_left > 0:
            # yellow/all-red clearance: no lane discharges and actions are ignored
            self.yellow_left -= 1
            if self.yellow_left == 0:
                self.phase = 1 - self.phase
                self.green_time = 0
        else:
            green = (N, S) if self.phase == NS_GREEN else (E, W)
            for lane in green:
                if self.queues[lane] > 0:
                    self.queues[lane] -= 1
                    departed[lane] = 1
            self.green_time += 1

        rates = self.rates[0] if self.t < self.horizon // 2 else self.rates[1]
        arrivals = (self.np_random.random(4) < rates).astype(np.int64)
        blocked = np.maximum(self.queues + arrivals - self.max_queue, 0)
        self.queues = np.minimum(self.queues + arrivals, self.max_queue)

        self.t += 1
        reward = -float(self.queues.sum())
        truncated = self.t >= self.horizon
        info = {"arrived": int(arrivals.sum() - blocked.sum()), "departed": int(departed.sum()),
                "blocked": int(blocked.sum())}
        return self._obs(), reward, False, truncated, info
