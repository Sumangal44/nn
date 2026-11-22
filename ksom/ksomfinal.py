
import numpy as np

# Input data
X = np.array([
    [1, 0, 1, 0],
    [1, 0, 0, 0],
    [1, 1, 1, 1],
    [0, 1, 1, 0]
], dtype=float)

# Initial weights
W = np.array([
    [0.3, 0.5, 0.7, 0.2],
    [0.6, 0.5, 0.4, 0.2]
])

lr = 0.6
epsilon = 0.0001

# Training
for epoch in range(100):
    old_W = W.copy()

    for x in X:
        d1 = np.sqrt(np.sum((x - W[0])**2))
        d2 = np.sqrt(np.sum((x - W[1])**2))

        winner = 0 if d1 < d2 else 1

        W[winner] = W[winner] + lr * (x - W[winner])

    if np.max(np.abs(W - old_W)) < epsilon:
        break

# Parameters
print("Learning Rate:", lr)
print("Epsilon:", epsilon)
print("Total Epochs:", epoch + 1)

# Final weights
print("\nFinal Weight Matrix:")
print("       x1        x2        x3        x4")

for i, row in enumerate(W):
    print(f"y{i+1}  " + "  ".join(f"{v:.6f}" for v in row))

# Cluster assignment
print("\nCluster Assignment:")

for i, x in enumerate(X):
    d1 = np.sqrt(np.sum((x - W[0])**2))
    d2 = np.sqrt(np.sum((x - W[1])**2))

    cluster = "y1" if d1 < d2 else "y2"

    print("\nInput:", x.astype(int))
    print("Distance C1:", round(d1, 5))
    print("Distance C2:", round(d2, 5))
    print("Cluster:", cluster)
