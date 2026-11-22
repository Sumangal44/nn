

---

### 2.1 File: `and.py`

#### Complete Source Code
```python
# AND 
import numpy as np


def step(x):
    return 1 if x >= 0 else 0


def neuron(x, w, b):
    return step(np.dot(w, x) + b)


def AND(x):
    w = np.array([1, 1])
    b = -1.5
    return neuron(x, w, b)


inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

for x in inputs:
    print(f"AND({x[0]}, {x[1]}) = {AND(np.array(x))}")
```

#### Line-by-Line Code Explanation
- **Line 1 (`# AND`)**: Header comment describing the target boolean gate.
- **Line 2 (`import numpy as np`)**: Imports the NumPy numerical computing library under alias `np` to enable high-performance vector arithmetic and dot products.
- **Line 5–6 (`def step(x): ... return 1 if x >= 0 else 0`)**: Defines the Heaviside step activation function. Accepts a scalar float `x` representing the net weighted sum $z$. If $x \ge 0$, returns integer `1`; otherwise returns `0`.
- **Line 9–10 (`def neuron(x, w, b): ... return step(np.dot(w, x) + b)`)**: Implements the generic artificial neuron equation. `np.dot(w, x)` calculates the inner product $\sum_{i} w_i x_i$. The scalar bias `b` is added to produce $z$, which is then evaluated by `step(z)`.
- **Line 13 (`def AND(x):`)**: Function encapsulating the AND logic gate perceptron. Takes input vector `x`.
- **Line 14 (`w = np.array([1, 1])`)**: Defines the synaptic weights $w_1 = 1, w_2 = 1$. Both inputs contribute equally and positively to activation.
- **Line 15 (`b = -1.5`)**: Sets the negative bias $b = -1.5$. This sets the firing threshold at $\theta = 1.5$. The neuron will fire if and only if $w_1 x_1 + w_2 x_2 \ge 1.5$.
- **Line 16 (`return neuron(x, w, b)`)**: Computes the perceptron response for vector `x` with weights `w` and bias `b`.
- **Line 19–24 (`inputs = [...]`)**: Defines the complete truth table domain of all 4 two-variable binary permutations: $[0, 0], [0, 1], [1, 0], [1, 1]$.
- **Line 26–27 (`for x in inputs: print(...)`)**: Iterates through each input pair, casts the Python list `x` into a NumPy array `np.array(x)`, calls `AND()`, and prints the formatted equation and result.

#### Mathematical Model
$$z = 1 \cdot x_1 + 1 \cdot x_2 - 1.5 = x_1 + x_2 - 1.5$$

$$\text{Decision Boundary Line: } x_1 + x_2 - 1.5 = 0 \implies x_2 = -x_1 + 1.5$$

#### Step-by-Step Dry Run Table

| Step | Input $\mathbf{x} = [x_1, x_2]$ | Weights $\mathbf{w}$ | Dot Product $\mathbf{w} \cdot \mathbf{x} = w_1 x_1 + w_2 x_2$ | Bias $b$ | Net Input $z = \mathbf{w} \cdot \mathbf{x} + b$ | Condition $z \ge 0$ | Output $y = \text{step}(z)$ | Expected Target | Match? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | $[0, 0]$ | $[1, 1]$ | $(1)(0) + (1)(0) = 0.0$ | $-1.5$ | $0.0 - 1.5 = -1.5$ | False ($-1.5 < 0$) | **0** | 0 | Yes |
| 2 | $[0, 1]$ | $[1, 1]$ | $(1)(0) + (1)(1) = 1.0$ | $-1.5$ | $1.0 - 1.5 = -0.5$ | False ($-0.5 < 0$) | **0** | 0 | Yes |
| 3 | $[1, 0]$ | $[1, 1]$ | $(1)(1) + (1)(0) = 1.0$ | $-1.5$ | $1.0 - 1.5 = -0.5$ | False ($-0.5 < 0$) | **0** | 0 | Yes |
| 4 | $[1, 1]$ | $[1, 1]$ | $(1)(1) + (1)(1) = 2.0$ | $-1.5$ | $2.0 - 1.5 = +0.5$ | True ($+0.5 \ge 0$) | **1** | 1 | Yes |

---

### 2.2 File: `or.py`

#### Complete Source Code
```python
# OR 

import numpy as np


def step(x):
    return 1 if x >= 0 else 0


def neuron(x, w, b):
    return step(np.dot(w, x) + b)



def OR(x):
    w = np.array([1, 1])
    b = -0.5
    return neuron(x, w, b)



inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

for x in inputs:
    print(f"OR({x[0]}, {x[1]}) = { OR(np.array(x))}")
```

#### Line-by-Line Code Explanation
- **Line 1 (`# OR`)**: Header comment.
- **Line 3 (`import numpy as np`)**: Imports NumPy for matrix operations.
- **Line 6–7 (`def step(x): ...`)**: Step activation returning `1` for $x \ge 0$, else `0`.
- **Line 10–11 (`def neuron(x, w, b): ...`)**: Computes $y = \text{step}(\mathbf{w} \cdot \mathbf{x} + b)$.
- **Line 15 (`def OR(x):`)**: Encapsulates OR gate perceptron logic.
- **Line 16 (`w = np.array([1, 1])`)**: Symmetric weights $w_1 = 1, w_2 = 1$.
- **Line 17 (`b = -0.5`)**: Crucial difference from AND gate: bias is $-0.5$ (threshold $\theta = 0.5$). Thus, having even one single input active ($x_1 = 1$ or $x_2 = 1$) yields $1.0 - 0.5 = +0.5 \ge 0$, causing the neuron to fire.
- **Line 18 (`return neuron(x, w, b)`)**: Evaluates neuron and returns binary output.
- **Line 22–27 (`inputs = [...]`)**: Test cases $[0,0], [0,1], [1,0], [1,1]$.
- **Line 29–30 (`for x in inputs: print(...)`)**: Evaluates each test vector and outputs results.

#### Mathematical Model
$$z = 1 \cdot x_1 + 1 \cdot x_2 - 0.5 = x_1 + x_2 - 0.5$$

$$\text{Decision Boundary Line: } x_1 + x_2 - 0.5 = 0 \implies x_2 = -x_1 + 0.5$$

#### Step-by-Step Dry Run Table

| Step | Input $\mathbf{x} = [x_1, x_2]$ | Weights $\mathbf{w}$ | Dot Product $\mathbf{w} \cdot \mathbf{x} = w_1 x_1 + w_2 x_2$ | Bias $b$ | Net Input $z = \mathbf{w} \cdot \mathbf{x} + b$ | Condition $z \ge 0$ | Output $y = \text{step}(z)$ | Expected Target | Match? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | $[0, 0]$ | $[1, 1]$ | $(1)(0) + (1)(0) = 0.0$ | $-0.5$ | $0.0 - 0.5 = -0.5$ | False ($-0.5 < 0$) | **0** | 0 | Yes |
| 2 | $[0, 1]$ | $[1, 1]$ | $(1)(0) + (1)(1) = 1.0$ | $-0.5$ | $1.0 - 0.5 = +0.5$ | True ($+0.5 \ge 0$) | **1** | 1 | Yes |
| 3 | $[1, 0]$ | $[1, 1]$ | $(1)(1) + (1)(0) = 1.0$ | $-0.5$ | $1.0 - 0.5 = +0.5$ | True ($+0.5 \ge 0$) | **1** | 1 | Yes |
| 4 | $[1, 1]$ | $[1, 1]$ | $(1)(1) + (1)(1) = 2.0$ | $-0.5$ | $2.0 - 0.5 = +1.5$ | True ($+1.5 \ge 0$) | **1** | 1 | Yes |

---

### 2.3 File: `not.py`

#### Complete Source Code
```python
# NOT
import numpy as np



# Unit Step Function
def step(x):
    return 1 if x >= 0 else 0


# Perceptron
def neuron(x, w, b):
    return step(np.dot(w, x) + b)


# NOT Gate
def NOT(x):
    w = -1
    b = 0.5

    return neuron(x, w, b)


# Test NOT Gate
inputs = [0, 1]

for x in inputs:
    print(f"NOT({x}) = {NOT(x)}")
```

#### Line-by-Line Code Explanation
- **Line 1–2 (`# NOT`, `import numpy as np`)**: Header and NumPy library import.
- **Line 7–8 (`def step(x): ...`)**: Unit step activation function.
- **Line 12–13 (`def neuron(x, w, b): ...`)**: Generic neuron computation. Note that for scalar inputs, `np.dot(w, x)` simplifies to standard scalar product $w \cdot x$.
- **Line 17 (`def NOT(x):`)**: Function implementing single-input logical negation.
- **Line 18 (`w = -1`)**: Negative weight creates an inhibitory synapse. A high input ($x = 1$) inhibits neuron activation.
- **Line 19 (`b = 0.5`)**: Positive bias ensures that when the input is low ($x = 0$), the net input is positive ($+0.5$), allowing the neuron to fire spontaneously.
- **Line 21 (`return neuron(x, w, b)`)**: Executes neuron logic.
- **Line 25 (`inputs = [0, 1]`)**: Unary input space consisting of single binary digits $0$ and $1$.
- **Line 27–28 (`for x in inputs: print(...)`)**: Loops over inputs and displays the inverted outputs.

#### Mathematical Model
$$z = -1 \cdot x + 0.5 = -x + 0.5$$

$$\text{Decision Boundary Point: } -x + 0.5 = 0 \implies x = 0.5$$

#### Step-by-Step Dry Run Table

| Step | Input $x$ | Weight $w$ | Product $w \cdot x$ | Bias $b$ | Net Input $z = w \cdot x + b$ | Condition $z \ge 0$ | Output $y = \text{step}(z)$ | Expected Target | Match? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | $0$ | $-1$ | $(-1)(0) = 0.0$ | $+0.5$ | $0.0 + 0.5 = +0.5$ | True ($+0.5 \ge 0$) | **1** | 1 | Yes |
| 2 | $1$ | $-1$ | $(-1)(1) = -1.0$ | $+0.5$ | $-1.0 + 0.5 = -0.5$ | False ($-0.5 < 0$) | **0** | 0 | Yes |

---

### 2.4 File: `nand.py`

#### Complete Source Code
```python
#NAND
import numpy as np


def step(x):
    return 1 if x >= 0 else 0


def neuron(x, w, b):
    return step(np.dot(w, x) + b)



def NAND(x):
    w = np.array([-1, -1])
    b = 1.5
    return neuron(x, w, b)


inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

for x in inputs:
    print(f"NAND({x[0]}, {x[1]}) = {NAND(np.array(x))}")
```

#### Line-by-Line Code Explanation
- **Line 1–2 (`#NAND`, `import numpy as np`)**: Header and NumPy import.
- **Line 5–10 (`def step(x): ... def neuron(x, w, b): ...`)**: Activation and neuron helper functions.
- **Line 14 (`def NAND(x):`)**: NAND (NOT-AND) gate perceptron.
- **Line 15 (`w = np.array([-1, -1])`)**: Negative weights $w_1 = -1, w_2 = -1$. This flips the sign of the input space relative to the AND gate.
- **Line 16 (`b = 1.5`)**: Positive bias $b = 1.5$. This guarantees that the neuron only drops below zero when BOTH inputs are active ($x_1 = 1, x_2 = 1 \implies -1 - 1 + 1.5 = -0.5$).
- **Line 17 (`return neuron(x, w, b)`)**: Calculates and returns the output.
- **Line 20–28 (`inputs = ... for x in inputs: print(...)`)**: Iterates through all binary pairs and outputs results.

#### Mathematical Model
$$z = -1 \cdot x_1 - 1 \cdot x_2 + 1.5 = -x_1 - x_2 + 1.5$$

$$\text{Decision Boundary Line: } -x_1 - x_2 + 1.5 = 0 \implies x_2 = -x_1 + 1.5$$
*(Note: Identical boundary line to AND, but with the active half-plane inverted!)*

#### Step-by-Step Dry Run Table

| Step | Input $\mathbf{x} = [x_1, x_2]$ | Weights $\mathbf{w}$ | Dot Product $\mathbf{w} \cdot \mathbf{x} = w_1 x_1 + w_2 x_2$ | Bias $b$ | Net Input $z = \mathbf{w} \cdot \mathbf{x} + b$ | Condition $z \ge 0$ | Output $y = \text{step}(z)$ | Expected Target | Match? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | $[0, 0]$ | $[-1, -1]$ | $(-1)(0) + (-1)(0) = 0.0$ | $+1.5$ | $0.0 + 1.5 = +1.5$ | True ($+1.5 \ge 0$) | **1** | 1 | Yes |
| 2 | $[0, 1]$ | $[-1, -1]$ | $(-1)(0) + (-1)(1) = -1.0$ | $+1.5$ | $-1.0 + 1.5 = +0.5$ | True ($+0.5 \ge 0$) | **1** | 1 | Yes |
| 3 | $[1, 0]$ | $[-1, -1]$ | $(-1)(1) + (-1)(0) = -1.0$ | $+1.5$ | $-1.0 + 1.5 = +0.5$ | True ($+0.5 \ge 0$) | **1** | 1 | Yes |
| 4 | $[1, 1]$ | $[-1, -1]$ | $(-1)(1) + (-1)(1) = -2.0$ | $+1.5$ | $-2.0 + 1.5 = -0.5$ | False ($-0.5 < 0$) | **0** | 0 | Yes |

---

### 2.5 File: `nor.py`

#### Complete Source Code
```python
# NOR

import numpy as np


def step(x):
    return 1 if x >= 0 else 0


def neuron(x, w, b):
    return step(np.dot(w, x) + b)



def NOR(x):
    w = np.array([-1, -1])
    b = 0.5
    return neuron(x, w, b)


inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

for x in inputs:
    print(f"NOR({x[0]}, {x[1]}) = {NOR(np.array(x))}")
```

#### Line-by-Line Code Explanation
- **Line 1–3 (`# NOR`, `import numpy as np`)**: Header and NumPy import.
- **Line 6–11 (`def step(x): ... def neuron(x, w, b): ...`)**: Activation and neuron helper functions.
- **Line 15 (`def NOR(x):`)**: NOR (NOT-OR) gate perceptron.
- **Line 16 (`w = np.array([-1, -1])`)**: Inverted weights $w_1 = -1, w_2 = -1$.
- **Line 17 (`b = 0.5`)**: Bias set to $+0.5$. If any input is $1$, the dot product becomes $\le -1.0$, rendering the net sum $\le -0.5 < 0$, keeping the neuron inactive. Only when both inputs are $0$ does $z = 0.5 \ge 0$.
- **Line 18 (`return neuron(x, w, b)`)**: Evaluates neuron and returns result.
- **Line 21–29 (`inputs = ... for x in inputs: print(...)`)**: Truth table evaluation loop.

#### Mathematical Model
$$z = -1 \cdot x_1 - 1 \cdot x_2 + 0.5 = -x_1 - x_2 + 0.5$$

$$\text{Decision Boundary Line: } -x_1 - x_2 + 0.5 = 0 \implies x_2 = -x_1 + 0.5$$

#### Step-by-Step Dry Run Table

| Step | Input $\mathbf{x} = [x_1, x_2]$ | Weights $\mathbf{w}$ | Dot Product $\mathbf{w} \cdot \mathbf{x} = w_1 x_1 + w_2 x_2$ | Bias $b$ | Net Input $z = \mathbf{w} \cdot \mathbf{x} + b$ | Condition $z \ge 0$ | Output $y = \text{step}(z)$ | Expected Target | Match? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | $[0, 0]$ | $[-1, -1]$ | $(-1)(0) + (-1)(0) = 0.0$ | $+0.5$ | $0.0 + 0.5 = +0.5$ | True ($+0.5 \ge 0$) | **1** | 1 | Yes |
| 2 | $[0, 1]$ | $[-1, -1]$ | $(-1)(0) + (-1)(1) = -1.0$ | $+0.5$ | $-1.0 + 0.5 = -0.5$ | False ($-0.5 < 0$) | **0** | 0 | Yes |
| 3 | $[1, 0]$ | $[-1, -1]$ | $(-1)(1) + (-1)(0) = -1.0$ | $+0.5$ | $-1.0 + 0.5 = -0.5$ | False ($-0.5 < 0$) | **0** | 0 | Yes |
| 4 | $[1, 1]$ | $[-1, -1]$ | $(-1)(1) + (-1)(1) = -2.0$ | $+0.5$ | $-2.0 + 0.5 = -1.5$ | False ($-1.5 < 0$) | **0** | 0 | Yes |

---

### 2.6 File: `xor.py` (Compact Multi-Layer Perceptron)

#### Complete Source Code
```python
#XOR
import numpy as np


def step(x):
    return 1 if x >= 0 else 0


def XOR(x):
    # Hidden layer
    h1 = step(np.dot([1, 1], x) - 0.5)
    h2 = step(np.dot([-1, -1], x) + 1.5)

    # Output layer
    return step(np.dot([1, 1], [h1, h2]) - 1.5)


input_data = np.array([
        [0, 0],
        [0, 1], 
        [1, 0], 
        [1, 1]
        ])

# Test XOR
for x in input_data:
    print(f"XOR({x[0]}, {x[1]}) = {XOR(np.array(x))}")
```

#### Line-by-Line Code Explanation
- **Line 1–2 (`#XOR`, `import numpy as np`)**: Header and NumPy library import.
- **Line 5–6 (`def step(x): ...`)**: Unit step activation function.
- **Line 9 (`def XOR(x):`)**: Defines the 2-layer Multi-Layer Perceptron (MLP) function to solve XOR.
- **Line 10–11 (`# Hidden layer`, `h1 = step(np.dot([1, 1], x) - 0.5)`)**: Computes the activation of Hidden Neuron 1 ($h_1$).
  - Weight vector $\mathbf{w}^{(1)}_1 = [1, 1]$, bias $b^{(1)}_1 = -0.5$.
  - Notice this is mathematically identical to an **OR** gate: $h_1 = x_1 \lor x_2$.
- **Line 12 (`h2 = step(np.dot([-1, -1], x) + 1.5)`)**: Computes the activation of Hidden Neuron 2 ($h_2$).
  - Weight vector $\mathbf{w}^{(1)}_2 = [-1, -1]$, bias $b^{(1)}_2 = +1.5$.
  - Notice this is mathematically identical to a **NAND** gate: $h_2 = \neg(x_1 \land x_2)$.
- **Line 14–15 (`# Output layer`, `return step(np.dot([1, 1], [h1, h2]) - 1.5)`)**:
  - Treats the hidden activation vector $\mathbf{h} = [h_1, h_2]$ as input to the output layer neuron.
  - Output weights $\mathbf{w}^{(2)} = [1, 1]$, output bias $b^{(2)} = -1.5$.
  - Notice this is mathematically an **AND** gate operating on $(h_1, h_2)$!
  - Therefore, the network implements: $y = h_1 \land h_2 = (x_1 \lor x_2) \land \neg(x_1 \land x_2) \equiv x_1 \oplus x_2$.
- **Line 18–23 (`input_data = np.array([...])`)**: 2D NumPy array containing the 4 binary input combinations.
- **Line 26–27 (`for x in input_data: print(...)`)**: Loops over the rows and prints the evaluated XOR results.

#### Mathematical Architecture
```
Layer 0 (Input)         Layer 1 (Hidden)               Layer 2 (Output)
   x1 -----------\ /--------> h1 (OR: w=[1,1], b=-0.5) -------\
                  X                                            +--> y (AND: w=[1,1], b=-1.5)
   x2 -----------/ \--------> h2 (NAND: w=[-1,-1], b=1.5) ----/
```

- **Hidden Layer Equations**:
  $$z_{h1} = x_1 + x_2 - 0.5 \implies h_1 = \text{step}(z_{h1})$$
  $$z_{h2} = -x_1 - x_2 + 1.5 \implies h_2 = \text{step}(z_{h2})$$
- **Output Layer Equation**:
  $$z_{out} = 1 \cdot h_1 + 1 \cdot h_2 - 1.5 \implies y = \text{step}(z_{out})$$

#### Comprehensive Step-by-Step Dry Run Table

| Step | Input $\mathbf{x}$ | $z_{h1} = x_1 + x_2 - 0.5$ | $h_1$ (OR) | $z_{h2} = -x_1 - x_2 + 1.5$ | $h_2$ (NAND) | Hidden Vector $[h_1, h_2]$ | $z_{out} = h_1 + h_2 - 1.5$ | Output $y$ | Expected Target | Match? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | $[0, 0]$ | $0 + 0 - 0.5 = -0.5$ | **0** | $0 + 0 + 1.5 = +1.5$ | **1** | $[0, 1]$ | $0 + 1 - 1.5 = -0.5$ | **0** | 0 | Yes |
| 2 | $[0, 1]$ | $0 + 1 - 0.5 = +0.5$ | **1** | $0 - 1 + 1.5 = +0.5$ | **1** | $[1, 1]$ | $1 + 1 - 1.5 = +0.5$ | **1** | 1 | Yes |
| 3 | $[1, 0]$ | $1 + 0 - 0.5 = +0.5$ | **1** | $-1 + 0 + 1.5 = +0.5$ | **1** | $[1, 1]$ | $1 + 1 - 1.5 = +0.5$ | **1** | 1 | Yes |
| 4 | $[1, 1]$ | $1 + 1 - 0.5 = +1.5$ | **1** | $-1 - 1 + 1.5 = -0.5$ | **0** | $[1, 0]$ | $1 + 0 - 1.5 = -0.5$ | **0** | 0 | Yes |

---

### 2.7 File: `xor2.py` (Modular Multi-Layer Perceptron)

#### Complete Source Code
```python
import numpy as np


# Activation function
def step(x):
    return 1 if x >= 0 else 0


# Hidden neuron 1
def hidden_neuron1(x):
    w = np.array([1, 1])
    b = -0.5
    return step(np.dot(w, x) + b)


# Hidden neuron 2
def hidden_neuron2(x):
    w = np.array([-1, -1])
    b = 1.5
    return step(np.dot(w, x) + b)


# Output neuron
def output_neuron(h1, h2):
    w = np.array([1, 1])
    b = -1.5
    return step(np.dot(w, [h1, h2]) + b)


# XOR Neural Network
def XOR(x):
    h1 = hidden_neuron1(x)
    h2 = hidden_neuron2(x)

    return output_neuron(h1, h2)


# Test
inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

for x in inputs:
    result = XOR(np.array(x))
    print(f"XOR({x[0]}, {x[1]}) = {result}")
```

#### Line-by-Line Code Explanation
- **Line 1 (`import numpy as np`)**: Imports NumPy.
- **Line 5–6 (`def step(x): ...`)**: Activation thresholding function.
- **Line 10–13 (`def hidden_neuron1(x): ...`)**:
  - Explicit function for the 1st hidden neuron.
  - Weights `w = [1, 1]`, bias `b = -0.5`.
  - Performs OR functionality on the input space.
- **Line 17–20 (`def hidden_neuron2(x): ...`)**:
  - Explicit function for the 2nd hidden neuron.
  - Weights `w = [-1, -1]`, bias `b = 1.5`.
  - Performs NAND functionality on the input space.
- **Line 24–27 (`def output_neuron(h1, h2): ...`)**:
  - Explicit function representing the output layer neuron.
  - Takes activations `h1` and `h2` from the hidden neurons.
  - Weights `w = [1, 1]`, bias `b = -1.5`.
  - Performs AND functionality on the hidden representation space.
- **Line 31–35 (`def XOR(x): ...`)**:
  - Master orchestration function:
    - Line 32: Computes intermediate feature $h_1 = \text{hidden\_neuron1}(x)$.
    - Line 33: Computes intermediate feature $h_2 = \text{hidden\_neuron2}(x)$.
    - Line 35: Feeds $(h_1, h_2)$ to `output_neuron(h1, h2)` and returns the network decision.
- **Line 39–44 (`inputs = [...]`)**: List of 4 input patterns.
- **Line 46–48 (`for x in inputs: ...`)**: Iterates through patterns, executes `XOR(np.array(x))`, stores in `result`, and prints.

#### Design Philosophy & Comparison to `xor.py`
While `xor.py` evaluates all calculations inline inside a single function, `xor2.py` employs **software engineering best practices (modularity and encapsulation)**. Each biological/computational neuron is modeled as an independent, testable Python function, making it ideal for pedagogical demonstration in lab reports.

#### Step-by-Step Dry Run Table

| Input $\mathbf{x}$ | Call `hidden_neuron1(x)` (OR) | Call `hidden_neuron2(x)` (NAND) | Call `output_neuron(h1, h2)` (AND) | Final Return Value |
|:---:|:---:|:---:|:---:|:---:|
| $[0, 0]$ | $\text{step}([1,1]\cdot[0,0] - 0.5) = \text{step}(-0.5) = \mathbf{0}$ | $\text{step}([-1,-1]\cdot[0,0] + 1.5) = \text{step}(1.5) = \mathbf{1}$ | $\text{step}([1,1]\cdot[0,1] - 1.5) = \text{step}(-0.5) = \mathbf{0}$ | **0** |
| $[0, 1]$ | $\text{step}([1,1]\cdot[0,1] - 0.5) = \text{step}(0.5) = \mathbf{1}$ | $\text{step}([-1,-1]\cdot[0,1] + 1.5) = \text{step}(0.5) = \mathbf{1}$ | $\text{step}([1,1]\cdot[1,1] - 1.5) = \text{step}(0.5) = \mathbf{1}$ | **1** |
| $[1, 0]$ | $\text{step}([1,1]\cdot[1,0] - 0.5) = \text{step}(0.5) = \mathbf{1}$ | $\text{step}([-1,-1]\cdot[1,0] + 1.5) = \text{step}(0.5) = \mathbf{1}$ | $\text{step}([1,1]\cdot[1,1] - 1.5) = \text{step}(0.5) = \mathbf{1}$ | **1** |
| $[1, 1]$ | $\text{step}([1,1]\cdot[1,1] - 0.5) = \text{step}(1.5) = \mathbf{1}$ | $\text{step}([-1,-1]\cdot[1,1] + 1.5) = \text{step}(-0.5) = \mathbf{0}$ | $\text{step}([1,1]\cdot[1,0] - 1.5) = \text{step}(-0.5) = \mathbf{0}$ | **0** |

-