import numpy as np

from traffic_rl.env import KEEP, SWITCH, NS_GREEN, TrafficIntersectionEnv

QUEUE_BINS = np.array([1, 3, 5, 8, 12, 17, 24, 32])   # total queue on an axis (two lanes) -> 9 levels
GREEN_BINS = np.array([3, 6, 10, 15])                  # steps since green started -> 5 levels
STATE_SHAPE = (len(QUEUE_BINS) + 1, len(QUEUE_BINS) + 1, 2, 2, len(GREEN_BINS) + 1)


def discretize(obs):
    """Raw observation -> tabular state: (green-axis queue, red-axis queue, phase, in yellow, green time)."""
    qn, qs, qe, qw, phase, yellow_left, green_time = obs
    ns, ew = qn + qs, qe + qw
    green_q, red_q = (ns, ew) if phase == NS_GREEN else (ew, ns)
    return (int(np.digitize(green_q, QUEUE_BINS)), int(np.digitize(red_q, QUEUE_BINS)),
            int(phase), int(yellow_left > 0), int(np.digitize(green_time, GREEN_BINS)))


class QLearningAgent:
    state_shape = STATE_SHAPE

    def __init__(self, alpha=0.1, gamma=0.95, seed=0):
        self.q = np.zeros(self.state_shape + (2,))
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def state(obs):
        return discretize(obs)

    def act(self, obs, epsilon=0.0):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(2))
        q = self.q[self.state(obs)]
        # ties (e.g. unvisited states) are broken towards KEEP so the greedy policy is deterministic
        return int(np.argmax(q))

    def update(self, obs, action, reward, next_obs, terminated):
        s, s2 = self.state(obs), self.state(next_obs)
        # the time limit is a truncation, not a real terminal state, so we still bootstrap there
        target = reward if terminated else reward + self.gamma * self.q[s2].max()
        self.q[s + (action,)] += self.alpha * (target - self.q[s + (action,)])


class FixedTimePolicy:
    """Pre-timed signal: green for g_ns steps on N-S, then g_ew steps on E-W, regardless of traffic."""

    def __init__(self, g_ns, g_ew):
        self.g = (g_ns, g_ew)

    def act(self, obs, epsilon=0.0):
        phase, yellow_left, green_time = obs[4], obs[5], obs[6]
        return SWITCH if yellow_left == 0 and green_time >= self.g[phase] else KEEP


class ActuatedPolicy:
    """Queue-based rule: after a minimum green, switch when the red axis queue exceeds the green one by `margin`."""

    def __init__(self, min_green, margin):
        self.min_green, self.margin = min_green, margin

    def act(self, obs, epsilon=0.0):
        qn, qs, qe, qw, phase, yellow_left, green_time = obs
        green_q, red_q = (qn + qs, qe + qw) if phase == NS_GREEN else (qe + qw, qn + qs)
        if yellow_left or green_time < self.min_green:
            return KEEP
        return SWITCH if red_q - green_q >= self.margin else KEEP


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, epsilon=0.0):
        return int(self.rng.integers(2))


def run_episode(env, policy, seed, epsilon=0.0, learn=False):
    obs, _ = env.reset(seed=seed)
    total_reward, arrived, departed, blocked, switches = 0.0, 0, 0, 0, 0
    done = False
    while not done:
        action = policy.act(obs, epsilon)
        switches += int(action == SWITCH and obs[5] == 0)
        next_obs, reward, terminated, truncated, info = env.step(action)
        if learn:
            policy.update(obs, action, reward, next_obs, terminated)
        total_reward += reward
        arrived += info["arrived"]; departed += info["departed"]; blocked += info["blocked"]
        obs, done = next_obs, terminated or truncated
    steps = env.horizon
    return {
        "return": total_reward,
        "avg_queue": -total_reward / steps,
        # waiting accumulated within the episode per admitted vehicle (2 s per step); cars still
        # queued at the cutoff contribute only the waiting observed so far
        "avg_delay_s": 2.0 * -total_reward / max(arrived, 1),
        "throughput": departed,
        "blocked": blocked,
        "switches": switches,
    }


def evaluate(policy, seeds, demand="rush_flip", env_cls=TrafficIntersectionEnv):
    env = env_cls(demand=demand)
    runs = [run_episode(env, policy, s) for s in seeds]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
