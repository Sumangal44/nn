
### **AND Gate Using ADALINE Network – Code Discussion**


```
import numpy as np
```

- Imports the NumPy library.
- Used for numerical calculations and array operations.
- `np` is the alias of NumPy.


```
X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])Y = np.array([-1, -1, -1, 1])
```

- X represents the four possible input combinations.
- Y represents the expected output of the AND gate.
- Bipolar representation (-1 and +1) is used.

| Input X1 | Input X2 | Target Y |
| -------- | -------- | -------- |
| -1       | -1       | -1       |
| -1       | 1        | -1       |
| 1        | -1       | -1       |
| 1        | 1        | 1        |


```
w = np.array([0.1, 0.1])b = 0.1lr = 0.1epoch = 10
```

- w: Initial weights.
- b: Initial bias.
- lr: Learning rate (0.1).
- epoch: Maximum training iterations (10).


```
for i in range(epoch):    lse = 0
```

- Repeats the training process for each epoch.
- Initializes LSE to zero for every epoch.


```
for j in range(len(X)):
```

- Iterates through all four input patterns.
- len(X) returns 4.


```
net = np.dot(X[j], w) + b
```

Calculates the weighted sum of inputs and bias.

**Formula:**

`net = (x1 × w1) + (x2 × w2) + b`


```
e = Y[j] - net
```

- Calculates the difference between the target output and net input.
- e represents the error.

**Formula:**

`Error = Target - Net`


```
w += lr * e * X[j]
```

- Updates weights using the Delta Learning Rule.
- Reduces the error during training.

**Formula:**

`New Weight = Old Weight + (Learning Rate × Error × Input)`


```
b += lr * e
```

Updates the bias using the error and learning rate.

**Formula:**

`New Bias = Old Bias + (Learning Rate × Error)`


```
lse += e ** 2
```

- Calculates the square of the error.
- Adds it to the total LSE.

**Formula:**

`LSE = Error1² + Error2² + ... + ErrorN²`


```
print("Epoch:", i+1, "LSE:", lse)
```

- Displays the current epoch number.
- Displays the total Least Square Error.


```
if lse < 2:    print("Training Stopped")    break
```

- Checks whether LSE is less than 2.
- If the condition is true, training stops.
- break terminates the training loop.

**Condition:**

`LSE < 2`

### **13. Display Final Weights and Bias**

```
print("Final Weight:", w)print("Final Bias:", b)
```

Displays the updated weights and bias after training.


```
for x in X:    net = np.dot(x, w) + b    output = 1 if net >= 0 else -1    print(x, "=", output)
```

- Tests all four input combinations.
- Calculates the net input.
- Applies the threshold function.
- Displays the final predicted output.

**Threshold Function:**

- If Net ≥ 0, Output = +1
- If Net < 0, Output = -1


### **OR Gate Using ADALINE Network – Code Discussion**

**Program Name:** Implementation of OR Gate Using ADALINE Network with LSE Stopping Condition.


```
import numpy as np
```

- Imports the NumPy library.
- Used for numerical calculations and array operations.
- `np` is the alias of NumPy.


```
X = np.array([[-1,-1], [-1,1], [1,-1], [1,1]])Y = np.array([-1, 1, 1, 1])
```

- `X` represents the four possible input combinations.
- `Y` represents the expected output of the OR gate.
- Bipolar representation (-1 and +1) is used.

| Input X1 | Input X2 | Target Y |
| -------- | -------- | -------- |
| -1       | -1       | -1       |
| -1       | +1       | +1       |
| +1       | -1       | +1       |
| +1       | +1       | +1       |


```
w = np.array([0.1, 0.1])b = 0.1lr = 0.1epoch = 10
```

- `w`: Initial weights of two inputs.
- `b`: Initial bias value.
- `lr`: Learning rate (0.1).
- `epoch`: Maximum training iterations (10).


```
for i in range(epoch):    lse = 0
```

- Repeats the training process for each epoch.
- Initializes LSE to zero for every epoch.


```
for j in range(len(X)):
```

- Iterates through all four input patterns.
- `len(X)` returns 4.


```
net = np.dot(X[j], w) + b
```

- Calculates the weighted sum of inputs and bias.
- `np.dot()` calculates the dot product.

**Formula:**

`net = (x1 × w1) + (x2 × w2) + b`


```
error = Y[j] - net
```

- Calculates the difference between the target output and net input.
- `error` represents the difference between expected and actual net values.

**Formula:**

`Error = Target - Net`


```
w += lr * error * X[j]
```

- Updates the weights using the Delta Learning Rule.
- Helps reduce the error during training.

**Formula:**

`New Weight = Old Weight + (Learning Rate × Error × Input)`


```
b += lr * error
```

\- Updates the bias using the error and learning rate.

**Formula:**

`New Bias = Old Bias + (Learning Rate × Error)`


```
lse += error ** 2
```

- Calculates the square of the error.
- Adds it to the total Least Square Error.

**Formula:**

`LSE = Error1² + Error2² + Error3² + Error4²`


```
print("Epoch:", i+1, "LSE:", lse)
```

- Displays the current epoch number.
- Displays the total Least Square Error.


```
if lse < 2:    print("Training Stopped")    break
```

- Checks whether LSE is less than 2.
- If the condition is true, training stops.
- `break` terminates the training loop.

**Stopping Condition:**

`LSE < 2`


```
print("Final Weight:", w)print("Final Bias:", b)
```

- Displays the final updated weights.
- Displays the final bias after training.


```
print("\nOR Gate Output:")for x in X:    net = np.dot(x, w) + b    output = 1 if net >= 0 else -1    print(x, "=", output)
```

- Tests all four input combinations.
- Calculates the net input.
- Applies the threshold function.
- Displays the predicted output.

**Threshold Function:**

- If Net ≥ 0, Output = +1
- If Net < 0, Output = -1

### **AND Gate Using ADALINE Network – Lab Mathematical Explanation**



## **2. Input and Expected Output**

The AND gate uses bipolar input and output values (-1 and +1).

| X1 | X2 | Target Output (Y) |
| -- | -- | ----------------- |
| -1 | -1 | -1                |
| -1 | +1 | -1                |
| +1 | -1 | -1                |
| +1 | +1 | +1                |

## **3. Initial Values**

- Initial weights: `w = [0.1, 0.1]`
- Initial bias: `b = 0.1`
- Learning rate: `lr = 0.1`
- Maximum epochs: `10`

## **4. Mathematical Explanation**

**Step 1: Calculate Net Input**

Net input is calculated using input values, weights, and bias.

Formula:

`Net = (X1 × W1) + (X2 × W2) + b`

For the first input (-1, -1):

`Net = (-1 × 0.1) + (-1 × 0.1) + 0.1`

`Net = -0.1`

**Step 2: Calculate Error**

Error is the difference between the target output and net input.

Formula:

`Error = Target Output - Net Input`

For the first input:

`Error = -1 - (-0.1)`

`Error = -0.9`

**Step 3: Update Weights**

Weights are updated using the Delta Learning Rule.

Formula:

`New Weight = Old Weight + (Learning Rate × Error × Input)`

For W1:

`W1 = 0.1 + (0.1 × -0.9 × -1)`

`W1 = 0.19`

For W2:

`W2 = 0.1 + (0.1 × -0.9 × -1)`

`W2 = 0.19`

Updated weights:

`w = [0.19, 0.19]`

**Step 4: Update Bias**

Formula:

`New Bias = Old Bias + (Learning Rate × Error)`

`b = 0.1 + (0.1 × -0.9)`

`b = 0.01`

**Step 5: Calculate LSE**

LSE means Least Square Error. It is calculated by adding the squares of the errors for all four input patterns.

Formula:

`LSE = Error1² + Error2² + Error3² + Error4²`

**Step 6: Check Stopping Condition**

The program checks the following condition:

`LSE < 2`

- If LSE is less than 2, training stops.
- Otherwise, the next epoch starts.

**Step 7: Apply Threshold Function**

After training, the network predicts the output using the threshold function.

- If Net >= 0, Output = +1
- If Net < 0, Output = -1

### **OR Gate Using ADALINE Network – Lab Mathematical Explanation**


## **2. Input and Expected Output**

The OR gate uses bipolar input and output values (-1 and +1).

| X1 | X2 | Target Output (Y) |
| -- | -- | ----------------- |
| -1 | -1 | -1                |
| -1 | +1 | +1                |
| +1 | -1 | +1                |
| +1 | +1 | +1                |

## **3. Initial Values**

- Initial weights: `w = [0.1, 0.1]`
- Initial bias: `b = 0.1`
- Learning rate: `lr = 0.1`
- Maximum epochs: `10`

## **4. Mathematical Explanation**

**Step 1: Calculate Net Input**

Net input is calculated using input values, weights, and bias.

Formula:

`Net = (X1 × W1) + (X2 × W2) + b`

For the first input (-1, -1):

`Net = (-1 × 0.1) + (-1 × 0.1) + 0.1`

`Net = -0.1`

**Step 2: Calculate Error**

Error is the difference between the target output and net input.

Formula:

`Error = Target Output - Net Input`

For the first input:

`Error = -1 - (-0.1)`

`Error = -0.9`

**Step 3: Update Weights**

Weights are updated using the Delta Learning Rule.

Formula:

`New Weight = Old Weight + (Learning Rate × Error × Input)`

For W1:

`W1 = 0.1 + (0.1 × -0.9 × -1)`

`W1 = 0.19`

For W2:

`W2 = 0.1 + (0.1 × -0.9 × -1)`

`W2 = 0.19`

Updated weights:

`w = [0.19, 0.19]`

**Step 4: Update Bias**

Formula:

`New Bias = Old Bias + (Learning Rate × Error)`

`b = 0.1 + (0.1 × -0.9)`

`b = 0.01`

**Step 5: Calculate LSE**

LSE means Least Square Error. It is calculated by adding the squares of the errors for all four input patterns.

Formula:

`LSE = Error1² + Error2² + Error3² + Error4²`

**Step 6: Check Stopping Condition**

The program checks the following condition:

`LSE < 2`

- If LSE is less than 2, training stops.
- Otherwise, the next epoch starts.

**Step 7: Apply Threshold Function**

After training, the network predicts the output using the threshold function.

- If Net >= 0, Output = +1
- If Net < 0, Output = -1

