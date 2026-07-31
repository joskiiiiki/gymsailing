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
        # floor (rather than truncate-toward-zero) so every bin has the
        # same width, including the one straddling zero
        return np.floor(i * self.scales)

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

        # visit-based learning-rate decay: converges Q-values in a
        # stochastic env instead of letting a flat lr keep them oscillating
        self.visits[state][idx] += 1
        lr = max(self.lr_min, self.lr0 / (1 + 0.001 * self.visits[state][idx]))

        target = reward + self.discount_factor * max(self.q_table[next_state]) * (
            not done
        )
        q_values = self.q_table[state]
        current_q = q_values[idx]
        q_values[idx] = current_q + lr * (target - current_q)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.final_epsilon, self.epsilon * self.epsilon_decay)


def main() -> None:
    env = gym.make("SailboatDiscrete-v0")
    observation, info = env.reset(seed=42)

    epochs = 4000

    model = Model(
        env,
        learning_rate=0.15,
        discount_factor=0.99,
        initial_epsilon=0.9,
        final_epsilon=0.03,
        # decayed once per epoch (see decay_epsilon()), not per step, so it
        # reliably hits final_epsilon by the end of training regardless of
        # how long episodes run: (final/initial)**(1/epochs)
        epsilon_decay=(0.03 / 0.9) ** (1 / epochs),
    )

    # discretize the true initial state instead of leaving last_state as
    # None until the first random action has already been taken
    last_state = model.r(observation)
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
                action = model.predict(last_state, True)

                new_observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                total_reward += reward

                new_state = model.r(new_observation)

                model.learn(last_state, action, reward, done, new_state)

                last_state = new_state

                if done:
                    # re-sync last_state to the new episode's actual first
                    # observation -- otherwise the next episode's first
                    # action/learn() call would be based on the terminal
                    # state of the episode that just ended
                    observation, info = env.reset()
                    last_state = model.r(observation)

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
