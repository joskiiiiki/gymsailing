import gymnasium as gym
import gym_sailing
import numpy as np
values = []

env = gym.make("SailboatDiscrete-v0")
obs, _ = env.reset()
for _ in range(2000):
    obs, *_ = env.step(env.action_space.sample())
    values.append(obs[2])
values = np.array(values)
print(np.percentile(values, [1, 5, 50, 95, 99]), values.min(), values.max())
