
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

        # Calculate Euclidean distance
        d1 = np.sqrt(np.sum((x - W[0])**2))
        d2 = np.sqrt(np.sum((x - W[1])**2))

        # Find winner neuron
        winner = 0 if d1 < d2 else 1

        # Update winner weight
        W[winner] = W[winner] + lr * (x - W[winner])

    # Stop condition
    if np.max(np.abs(W - old_W)) < epsilon:
        break

#print learning rate, epsilon, and max iterations
print("Learning Rate:", lr)
print("Epsilon:", epsilon)

# Final weights
print("Final Weights:")
print(np.set_printoptions(precision=5))

# Cluster assignment
print("\nCluster Assignment:")

for i, x in enumerate(X):
    d1 = np.sqrt(np.sum((x - W[0])**2))
    d2 = np.sqrt(np.sum((x - W[1])**2))

    cluster = "y1" if d1 < d2 else "y2"

    print(x.astype(int), "->", cluster)

print("\nTotal Epochs:", epoch + 1)
