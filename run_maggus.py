import dill
import gymnasium as gym
import gym_sailing
import numpy as np
import sys

model_path = sys.argv[1]

with open(model_path, "rb") as f:
    model = dill.load(f)

env = gym.make("SailboatDiscrete-v0", render_mode="human")
model.env = env

observation, info = env.reset(seed=43)

try:
    while True:
        action = model.predict(model.r(observation), in_training=False)
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            observation, info = env.reset()
except KeyboardInterrupt:
    pass
finally:
    env.close()
