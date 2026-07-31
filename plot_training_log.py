import csv
import numpy as np
import matplotlib.pyplot as plt

epoch, epsilon, q_table_size, avg_reward = [], [], [], []
with open("training_log.csv") as f:
    for row in csv.DictReader(f):
        epoch.append(int(row["epoch"]))
        epsilon.append(float(row["epsilon"]))
        q_table_size.append(int(row["q_table_size"]))
        avg_reward.append(float(row["avg_reward"]))

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

axes[0].plot(epoch, avg_reward, linewidth=0.8, alpha=0.4)
window = max(1, len(avg_reward) // 20)
if window > 1:
    kernel = np.ones(window) / window
    trend = np.convolve(avg_reward, kernel, mode="valid")
    trend_epoch = epoch[window - 1:]
    axes[0].plot(trend_epoch, trend, linewidth=1.8, color="tab:blue")
axes[0].set_ylabel("avg_reward")

axes[1].plot(epoch, epsilon, linewidth=0.8, color="tab:orange")
axes[1].set_ylabel("epsilon")

axes[2].plot(epoch, q_table_size, linewidth=0.8, color="tab:green")
axes[2].set_ylabel("q_table_size")
axes[2].set_xlabel("epoch")

for ax in axes:
    ax.grid(alpha=0.3)

fig.suptitle("Training log")
fig.tight_layout()
fig.savefig("training_log.png", dpi=150)
plt.show()
