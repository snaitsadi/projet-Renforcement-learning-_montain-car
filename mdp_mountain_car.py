import logging
import pickle
from collections import defaultdict
import numpy as np
import tqdm

logging.basicConfig(level=logging.INFO)

DISCRETIZATION_POSITION, DISCRETIZATION_VELOCITY = 20, 20   ##15, 10
NUM_ITERATIONS = 1000
NUMBER_OF_SAMPLES = 30
GAMMA = 0.99

def discretize_position(position, n):
    space = np.linspace(-1.2, 0.6, n + 1)
    return np.digitize(np.clip(position, -1.2, 0.6), space) - 1

def discretize_velocity(velocity, n):
    space = np.linspace(-0.07, 0.07, n + 1)
    return np.digitize(np.clip(velocity, -0.07, 0.07), space) - 1

def discretize(position, velocity, discretization):
    return (
        discretize_position(position, discretization[0]),
        discretize_velocity(velocity, discretization[1]),
    )

def sample_position_from_discretized(position, n):
    space = np.linspace(-1.2, 0.6, n + 1)
    low, high = space[position], space[position + 1]
    return np.random.uniform(low, high)

def sample_velocity_from_discretized(velocity, n):
    space = np.linspace(-0.07, 0.07, n + 1)
    low, high = space[velocity], space[velocity + 1]
    return np.random.uniform(low, high)

def map_state_to_continuous(state, discretization):
    return (
        sample_position_from_discretized(state[0], discretization[0]),
        sample_velocity_from_discretized(state[1], discretization[1]),
    )

def compute_new_velocity(position, velocity, action):
    return np.clip(velocity + 0.001 * (action - 1) - 0.0025 * np.cos(3 * position), -0.07, 0.07)

def compute_new_position(position, velocity):
    return np.clip(position + velocity, -1.2, 0.6)

class MDP:
    def __init__(self, discretization=(DISCRETIZATION_POSITION, DISCRETIZATION_VELOCITY), num_samples=NUMBER_OF_SAMPLES, gamma=GAMMA):
        self.gamma = gamma
        self.discretization = discretization
        self.number_of_samples = num_samples
        self.states = {(i, j) for i in range(discretization[0]) for j in range(discretization[1])}
        self.actions = [0, 1, 2]
        self.transition_probabilities = self.compute_transition_probabilities()
        self.rewards = self.compute_rewards()

    def compute_transition_probabilities(self):
        transition_probabilities = defaultdict(float)
        for s in self.states:
            for a in self.actions:
                counts = defaultdict(int)
                for _ in range(self.number_of_samples):
                    pos, vel = map_state_to_continuous(s, self.discretization)
                    new_vel = compute_new_velocity(pos, vel, a)
                    new_pos = compute_new_position(pos, new_vel)
                    new_state = discretize(new_pos, new_vel, self.discretization)
                    counts[new_state] += 1
                for new_state, count in counts.items():
                    transition_probabilities[s, a, new_state] = count / self.number_of_samples
        return transition_probabilities

    def compute_rewards(self):
        rewards = defaultdict(lambda: -1)
        for s in self.states:
            for a in self.actions:
                for _ in range(self.number_of_samples):
                    pos, vel = map_state_to_continuous(s, self.discretization)
                    new_vel = compute_new_velocity(pos, vel, a)
                    new_pos = compute_new_position(pos, new_vel)
                    if new_pos >= 0.5:
                        new_state = discretize(new_pos, new_vel, self.discretization)
                        rewards[s, a, new_state] = 0
        return rewards

def value_iteration(mdp, num_iterations=NUM_ITERATIONS):
    V = {s: 0 for s in mdp.states}
    for _ in tqdm.tqdm(range(num_iterations)):
        new_V = {}
        for s in mdp.states:
            max_value = -float('inf')
            for a in mdp.actions:
                expected_value = 0
                for next_s in mdp.states:
                    prob = mdp.transition_probabilities.get((s, a, next_s), 0)
                    reward = mdp.rewards.get((s, a, next_s), -1)
                    expected_value += prob * (reward + mdp.gamma * V[next_s])
                if expected_value > max_value:
                    max_value = expected_value
            new_V[s] = max_value
        if max(abs(new_V[s] - V[s]) for s in mdp.states) < 1e-6:
            break
        V = new_V
    return V

def get_policy(mdp, V):
    policy = {}
    for s in mdp.states:
        best_action = None
        best_value = -float('inf')
        for a in mdp.actions:
            expected_value = 0
            for next_s in mdp.states:
                prob = mdp.transition_probabilities.get((s, a, next_s), 0)
                reward = mdp.rewards.get((s, a, next_s), -1)
                expected_value += prob * (reward + mdp.gamma * V[next_s])
            if expected_value > best_value:
                best_value = expected_value
                best_action = a
        policy[s] = best_action
    return policy

if __name__ == "__main__":
    mdp = MDP()
    V = value_iteration(mdp)
    policy_mountain_car = get_policy(mdp, V)
    with open("test.pkl", "wb") as f:
        pickle.dump(policy_mountain_car, f)
