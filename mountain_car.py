import pickle
import gymnasium as gym
import tqdm
from mdp_mountain_car import (
    DISCRETIZATION_POSITION,
    DISCRETIZATION_VELOCITY,
    discretize,
)

env = gym.make("MountainCar-v0", render_mode="human")
agent = "optimal"  # or "stupid"

with open("test.pkl", "rb") as f:
    policy_mountain_car = pickle.load(f)

class StupidAgent:
    def __init__(self, env):
        self.env = env

    def act(self, observation):
        return 2  # Always push right

class OptimalAgent:
    def __init__(self, env):
        self.env = env

    def act(self, observation):
        position, velocity = observation
        state = discretize(
            position, velocity, (DISCRETIZATION_POSITION, DISCRETIZATION_VELOCITY)
        )
        return policy_mountain_car[state]

if agent == "stupid":
    agent = StupidAgent(env)
else:
    agent = OptimalAgent(env)

for i in range(10):
    observation, info = env.reset()
    for _ in tqdm.tqdm(range(1000)):
        action = agent.act(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break




