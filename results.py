"""Plot the latest federated training run from training_results.json."""

import json

import matplotlib.pyplot as plt

with open("training_results.json") as f:
    results = json.load(f)

if not results:
    raise SystemExit("training_results.json is empty. Run a training first.")

rounds = [r["round"] for r in results]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(rounds, [r["loss"] for r in results], marker="o", color="steelblue", linewidth=2)
ax1.set_title("Loss per Round")
ax1.set_xlabel("Round")
ax1.set_ylabel("Loss")
ax1.set_xticks(rounds)
ax1.grid(True)

for key, color in [("accuracy", "green"), ("auc", "purple"), ("recall", "orange")]:
    if key in results[0]:
        ax2.plot(rounds, [r[key] for r in results], marker="o", linewidth=2, color=color, label=key.upper() if key == "auc" else key.capitalize())
ax2.set_title("Test Metrics per Round")
ax2.set_xlabel("Round")
ax2.set_ylabel("Score")
ax2.set_ylim(0, 1)
ax2.set_xticks(rounds)
ax2.legend()
ax2.grid(True)

plt.suptitle("PrivaMed - Federated Learning Results")
plt.tight_layout()
plt.savefig("results.png")
print("Chart saved as results.png")
