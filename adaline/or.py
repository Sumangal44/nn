
import numpy as np

# Input and output
X = np.array([[-1,-1], [-1,1], [1,-1], [1,1]])
Y = np.array([-1, 1, 1, 1])

# Initial values
w = np.array([0.5, 0.5])
b = 0.1
lr = 0.2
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

    print("Epoch:", i+1, "MSE:", mse/len(X))

print("Final Weight:", w)
print("Final Bias:", b)
