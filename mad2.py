
import numpy as np

# XOR input and target
X = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
T = np.array([-1,1,1,-1])

# Initial weights and biases
W = np.array([[0.05,0.2], [0.1,0.2]])
b = np.array([0.3,0.15])

V = np.array([0.5,0.5])
b3 = 0.5

lr = 0.5
epochs = 100

# Activation function
def activation(x):
    return 1 if x >= 0 else -1

# Training
for epoch in range(epochs):
    errors = 0

    for x, t in zip(X, T):
        zin = np.dot(W, x) + b
        z = np.array([activation(i) for i in zin])

        y = activation(np.dot(V, z) + b3)

        if y != t:
            errors += 1

            if t == -1:
                indices = np.where(zin >= 0)[0]
            else:
                c = np.where(zin < 0)[0]
                indices = [c[np.argmin(abs(zin[c]))]] if len(c) else []

            for j in indices:
                W[j] += lr * (t - zin[j]) * x
                b[j] += lr * (t - zin[j])
    print("Epoch:", epoch + 1, "Errors:", errors)            

    if errors == 0:
        break

# Print final weights
print("Final Weights:")
print(W)
print("Final Bias:", b)
print("Output Weights:", V)
print("Output Bias:", b3)

# Testing
print("\nMADALINE XOR OUTPUT")

for x, t in zip(X, T):
    z = np.array([activation(i) for i in np.dot(W, x) + b])
    y = activation(np.dot(V, z) + b3)
    print("Input:", x, "Target:", t, "Output:", y)
