
import numpy as np

# XOR Input
X = np.array([
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1]
])

T = np.array([-1, 1, 1, -1])

# Initial hidden layer weights
W = np.array([
    [0.05, 0.2],
    [0.1, 0.2]
])

b = np.array([0.3, 0.15])

# Fixed output layer weights and bias
V = np.array([0.5, 0.5])
b3 = 0.5

# Learning parameters
lr = 0.5
epochs = 100

# Bipolar activation function
def activation(x):
    return 1 if x >= 0 else -1

# MADALINE Training (Rule II)
for epoch in range(epochs):

    errors = 0

    for x, t in zip(X, T):

        # Hidden layer calculation
        zin = np.dot(W, x) + b
        z = np.array([activation(i) for i in zin])

        # Output layer calculation
        yin = np.dot(V, z) + b3
        y = activation(yin)

        # Weight updation
        if y != t:
            errors += 1

            if t == -1:
                # Update all hidden neurons with positive net input
                indices = np.where(zin >= 0)[0]

            else:
                # Update the negative net input closest to zero
                candidates = np.where(zin < 0)[0]

                if len(candidates) > 0:
                    j = candidates[np.argmin(np.abs(zin[candidates]))]
                    indices = [j]
                else:
                    indices = []

            for j in indices:
                W[j] += lr * (t - zin[j]) * x
                b[j] += lr * (t - zin[j])

    print("Epoch", epoch + 1, "Errors:", errors)

    if errors == 0:
        break

# Print final weights and biases
print("\nFINAL WEIGHTS AND BIASES")
print("------------------------")

print("Hidden Neuron 1:")
print("w11 =", W[0][0])
print("w21 =", W[0][1])
print("b1  =", b[0])

print("\nHidden Neuron 2:")
print("w12 =", W[1][0])
print("w22 =", W[1][1])
print("b2  =", b[1])

print("\nOutput Neuron (Fixed):")
print("v1 =", V[0])
print("v2 =", V[1])
print("b3 =", b3)

# Testing
print("\nMADALINE XOR OUTPUT")
print("-------------------")

for x, t in zip(X, T):

    zin = np.dot(W, x) + b
    z = np.array([activation(i) for i in zin])

    yin = np.dot(V, z) + b3
    y = activation(yin)

    print("Input:", x,
          "Target:", t,
          "Hidden:", z,
          "Output:", y)
