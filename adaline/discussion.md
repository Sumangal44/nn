
# **AND Gate Using ADALINE Network – Code Discussion**

**Program Name:** Implementation of AND Gate Using ADALINE Network with LSE Stopping Condition.



## **3. Line-by-Line Code Discussion**

### **Step 1: Import NumPy**

```
import numpy as np
```

- Imports the NumPy library.
- Used for numerical calculations and array operations.
- `np` is the alias of NumPy.

### **Step 2: Input and Output**

```
X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
Y = np.array([-1, -1, -1, 1])
```

- `X` represents the four possible input combinations.
- `Y` represents the expected output of the AND gate.
- Here, bipolar representation is used.

| Input X1 | Input X2 | Target Y |
| -------- | -------- | -------- |
| -1       | -1       | -1       |
| -1       | 1        | -1       |
| 1        | -1       | -1       |
| 1        | 1        | 1        |

### **Step 3: Initialize Values**

```
w = np.array([0.1, 0.1])
b = 0.1
lr = 0.1
epoch = 10
```

- `w`: Initial weights of two inputs.
- `b`: Initial bias value.
- `lr`: Learning rate (0.1).
- `epoch`: Maximum number of training iterations (10).

### **Step 4: Training Loop**

```
for i in range(epoch):
    lse = 0
```

- Repeats the training process for each epoch.
- `lse = 0` initializes the Least Square Error for every epoch.

### **Step 5: Process Each Input**

```
for j in range(len(X)):
```

- Iterates through all four input patterns.
- `len(X)` returns 4.

### **Step 6: Calculate Net Input**

```
net = np.dot(X[j], w) + b
```

Calculates the weighted sum of inputs and bias.

Mathematical formula:

\\[ net = x_1w_1+x_2w_2+b \\]

Here, `np.dot()` calculates the dot product.

### **Step 7: Calculate Error**

```
e = Y[j] - net
```

- Calculates the difference between the target output and net input.
- `e` represents the error.

\\[ e = Target - Net \\]

### **Step 8: Update Weights**

```
w += lr * e * X[j]
```

- Updates the weights using the Delta Learning Rule.
- Reduces the error during training.

Mathematical formula:

\\[ w\_{new}=w\_{old}+\alpha e x \\]

Where:

- \\(\alpha\\) = Learning rate
- \\(e\\) = Error
- \\(x\\) = Input

### **Step 9: Update Bias**

```
b += lr * e
```

Updates the bias using the error and learning rate.

\\[ b\_{new}=b\_{old}+\alpha e \\]

### **Step 10: Calculate LSE**

```
lse += e ** 2
```

- Calculates the square of the error.
- Adds it to the total LSE.

\\[ LSE = \sum e^2 \\]

### **Step 11: Display Epoch and LSE**

```
print("Epoch:", i+1, "LSE:", lse)
```

- Displays the current epoch number.
- Displays the total Least Square Error.

### **Step 12: Stopping Condition**

```
if lse < 2:
    print("Training Stopped")
    break
```

- Checks whether LSE is less than 2.
- If the condition is true, training stops.
- `break` terminates the training loop.

### **Step 13: Display Final Weights and Bias**

```
print("Final Weight:", w)
print("Final Bias:", b)
```

Displays the updated weights and bias after training.

### **Step 14: Test AND Gate**

```
for x in X:
    net = np.dot(x, w) + b
    output = 1 if net >= 0 else -1
    print(x, "=", output)
```

- Tests all four input combinations.
- Calculates the net input.
- Applies the threshold function.
- Displays the final predicted output.

Threshold function:

\\[ f(net)= \begin{cases} 1 & net\geq 0\\\ -1 & net<0 \end{cases} \\]

## **4. Important Mathematical Formulas**

| Concept       | Formula                       |
| ------------- | ----------------------------- |
| Net Input     | \\(net=xw+b\\)                |
| Error         | \\(e=Y-net\\)                 |
| Weight Update | \\(w=w+\alpha ex\\)           |
| Bias Update   | \\(b=b+\alpha e\\)            |
| LSE           | \\(\sum e^2\\)                |
| Threshold     | \\(net\geq 0 \Rightarrow 1\\) |

