
import numpy as np

# Input and output
X = np.array([[-1,-1], [-1,1], [1,-1], [1,1]])
Y = np.array([-1, -1, -1, 1])

# Initial values
w = np.array([0.1, 0.1])
b = 0.1
lr = 0.1
epoch = 10

# Training
for i in range(epoch):
    mse = 0

    for j in range(len(X)):
        net = np.dot(X[j], w) + b
        error = Y[j] - net

        w += lr * error * X[j]
        b += lr * error
        mse += error ** 2

    mse = mse / len(X)
    print("Epoch:", i+1, "MSE:", mse)

    if mse < 2:
        print("Training stopped: MSE is less than 2")
        break

print("Final Weight:", w)
print("Final Bias:", b)
