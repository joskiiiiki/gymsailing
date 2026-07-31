import csv
from collections import defaultdict
import random
from typing import Any

import dill
import gymnasium as gym
import gym_sailing
import numpy.typing as npt
import numpy as np


class Model:
    env: gym.Env
    q_table: defaultdict
    epsilon: float
    epsilon_decay: float

    visits: defaultdict
    lr0: float
    lr_min: float
    scales: npt.NDArray = 1.0 / np.array(
            [
                2,
                3.14159265 / 6,
                # 1 / 16,
                3.14159265 / 6,
                5,
            ]
        )

    def r(self, i: npt.NDArray) -> tuple:
        return tuple(self.rescale(i).astype(np.int64).tolist())

    def rescale(self, i: npt.NDArray) -> npt.NDArray:
        i = np.delete(i, 2)
        return i * self.scales

    def __init__(
        self,
        env: gym.Env,
        learning_rate: float,
        discount_factor: float,
        initial_epsilon: float,
        final_epsilon: float,
        epsilon_decay: float,
    ) -> None:
        self.env = env
        self.n_actions = env.action_space.n
        self.action_start = env.action_space.start
        self.q_table = defaultdict(lambda: [0.0] * self.n_actions)
        self.epsilon = initial_epsilon
        self.final_epsilon = final_epsilon
        self.epsilon_decay = epsilon_decay
        self.lr = learning_rate
        self.discount_factor = discount_factor

        self.visits = defaultdict(lambda: [0] * self.n_actions)
        self.lr0 = learning_rate
        self.lr_min = 0.02


    def predict(self, state: tuple, in_training: bool = False) -> Any:
        if in_training and random.random() < self.epsilon:
            return self.env.action_space.sample()

        q_values = self.q_table[state]
        return q_values.index(max(q_values))

    def learn(
        self, state: tuple, action: Any, reward: float, done: bool, next_state: tuple
    ) -> None:
        idx = int(action) - self.action_start

        target = reward + self.discount_factor * max(self.q_table[next_state]) * (
            not done
        )
        q_values = self.q_table[state]
        current_q = q_values[idx]
        q_values[idx] = current_q + self.lr * (target - current_q)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.final_epsilon, self.epsilon * self.epsilon_decay)


def main() -> None:
    env = gym.make("SailboatDiscrete-v0")
    observation, info = env.reset(seed=42)

    epochs = 6000

    model = Model(
        env,
        learning_rate=0.15,
        discount_factor=0.99,
        initial_epsilon=0.75,
        final_epsilon=0.005,
        # decayed once per epoch (see decay_epsilon()), not per step, so it
        # reliably hits final_epsilon by the end of training regardless of
        # how long episodes run: (final/initial)**(1/epochs)
        epsilon_decay=(0.005 / 0.75) ** (1 / epochs),
    )

    last_state = None
    epoch = 0

    with open("training_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "epsilon", "q_table_size", "avg_reward"])

        while epoch < epochs:
            done = False
            steps = 0
            total_reward = 0
            epoch += 1

            while not done:
                steps += 1
                action = (
                    model.predict(last_state, True)
                    if last_state is not None
                    else env.action_space.sample()
                )

                new_observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                total_reward += reward

                new_state = model.r(new_observation)

                if last_state is not None:
                    model.learn(last_state, action, reward, done, new_state)

                last_state = new_state

                if done:
                    observation, info = env.reset()

            model.decay_epsilon()

            avg_reward = total_reward / steps

            print(
                f"epoch={epoch}\te={model.epsilon:.3f}\tocc={len(model.q_table)}\tew={avg_reward:.2f}"
            )

            writer.writerow([epoch, model.epsilon, len(model.q_table), avg_reward])
            f.flush()

    env.close()

    with open("model_tuned.dill", "wb") as f:
        dill.dump(model, f)


if __name__ == "__main__":
    main()
