"""Task #4 extension: replay saved classifier states on one fixed probe grid.

Question answered: how do the predicted regions move as training progresses?
Outputs: outputs/extension_replay.png and outputs/extension_accuracy.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tasks import draw_frame

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# Same data pipeline as main.py, so the comparison stays fair.
iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                              stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])

# One probe grid in centimetres for drawing, and its standardized copy for W,b.
xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
probe = scaler.transform(np.c_[xx.ravel(), yy.ravel()])

states = np.load("data/learning_states.npz")
weights, biases = states["weights"], states["biases"]
history = np.loadtxt("data/learning_history.csv", delimiter=",", skiprows=1)

epochs = [0, 15, 75, 300]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), layout="constrained")
for ax, e in zip(axes, epochs):
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)
    draw_frame(ax, (weights[e], biases[e]), probe, xx.shape, X, y)
    ax.set_title("epoch %d" % e)
fig.suptitle("Saved-state replay: one probe grid at four training epochs")
fig.savefig(OUT / "extension_replay.png", dpi=160)
plt.close(fig)

fig2, ax2 = plt.subplots(figsize=(7, 4), layout="constrained")
ax2.plot(history[:, 0], history[:, 1], label="train")
ax2.plot(history[:, 0], history[:, 2], label="validation")
for e in epochs:
    ax2.axvline(e, color="#9AA5B1", linewidth=0.9, linestyle="--")
ax2.set_xlabel("epoch")
ax2.set_ylabel("accuracy")
ax2.set_ylim(0, 1.05)
ax2.set_title("Accuracy across the saved states")
ax2.legend()
ax2.grid(alpha=0.3)
fig2.savefig(OUT / "extension_accuracy.png", dpi=160)
plt.close(fig2)

print("SAVED extension_replay.png extension_accuracy.png")
