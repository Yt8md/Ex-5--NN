# EX. NO. 5 – Implementation of XOR Using RBF

- **Name:** MATHESH S
- **Register Number:** 212223230123
- **Experiment Number:** 5
- **Date:** 02-12-2026

## Aim

To implement an XOR gate classification using a Radial Basis Function (RBF) Neural Network.

## Theory

Exclusive OR (XOR) is a logical operation that outputs TRUE (1) when the two binary inputs are different and FALSE (0) when both inputs are the same.

### XOR Truth Table

| Input X1 | Input X2 | Output Y |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

XOR is a classification problem because it produces two distinct binary outputs. The XOR problem is **linearly inseparable**, meaning that the two output classes cannot be separated using a single straight line.

A Radial Basis Function Network (RBFN) is a type of artificial neural network that performs classification by measuring the similarity between input data and predefined prototype points.

Each RBF neuron stores a prototype (centre). When a new input is given, the neuron calculates the Euclidean distance between the input and its prototype.

A Gaussian Radial Basis Function is used to transform the input data into a higher-dimensional feature space, where the XOR classes become linearly separable.

An RBF Neural Network consists of:
1. Input Layer
2. Hidden Layer with Radial Basis Functions
3. Output Layer

This network can successfully classify binary data according to the XOR truth table.

## Algorithm

1. Initialize the input vectors for the two-bit binary data.
2. Initialize the centres for the two hidden neurons in the hidden layer.
3. Define the nonlinear activation function using the Gaussian Radial Basis Function.
4. Calculate the activation values of the hidden neurons.
5. Initialize and calculate the output weights using the least squares method.
6. Determine the output function:

   `Y = W1 * φ1 + W2 * φ2 + b`

7. Test the network using the XOR input combinations.
8. Calculate the predicted outputs and verify the classification accuracy.
9. Plot the original input space and transformed hidden feature space.

## Program

```python
import numpy as np
import matplotlib.pyplot as plt

def gaussian_rbf(x, landmark, gamma=1):
    return np.exp(-gamma * np.linalg.norm(x - landmark)**2)

def end_to_end(X1, X2, ys, mu1, mu2):
    from_1 = [gaussian_rbf(i, mu1) for i in zip(X1, X2)]
    from_2 = [gaussian_rbf(i, mu2) for i in zip(X1, X2)]

    plt.figure(figsize=(13, 5))

    plt.subplot(1, 2, 1)
    plt.scatter((x1[0], x1[3]), (x2[0], x2[3]), label="Class_0")
    plt.scatter((x1[1], x1[2]), (x2[1], x2[2]), label="Class_1")
    plt.xlabel("$X1$", fontsize=15)
    plt.ylabel("$X2$", fontsize=15)
    plt.title("Xor: Linearly Inseparable", fontsize=15)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(from_1[0], from_2[0], label="Class_0")
    plt.scatter(from_1[1], from_2[1], label="Class_1")
    plt.scatter(from_1[2], from_2[2], label="Class_1")
    plt.scatter(from_1[3], from_2[3], label="Class_0")

    plt.plot([0, 0.95], [0.95, 0], "k--")
    plt.annotate(
        "Separating hyperplane",
        xy=(0.4, 0.55),
        xytext=(0.55, 0.66),
        arrowprops=dict(facecolor='black', shrink=0.05)
    )

    plt.xlabel(f"$mu1$: {(mu1)}", fontsize=15)
    plt.ylabel(f"$mu2$: {(mu2)}", fontsize=15)
    plt.title("Transformed Inputs: Linearly Separable", fontsize=15)
    plt.legend()

    A = []
    for i, j in zip(from_1, from_2):
        temp = [i, j, 1]
        A.append(temp)

    A = np.array(A)

    W = np.linalg.inv(A.T.dot(A)).dot(A.T).dot(ys)

    print(np.round(A.dot(W)))
    print(ys)
    print(f"Weights: {W}")

    return W

def predict_matrix(point, weights):
    gaussian_rbf_0 = gaussian_rbf(np.array(point), mu1)
    gaussian_rbf_1 = gaussian_rbf(np.array(point), mu2)

    A = np.array([gaussian_rbf_0, gaussian_rbf_1, 1])

    return np.round(A.dot(weights))

x1 = np.array([0, 0, 1, 1])
x2 = np.array([0, 1, 0, 1])
ys = np.array([0, 1, 1, 0])

mu1 = np.array([0, 1])
mu2 = np.array([1, 0])

w = end_to_end(x1, x2, ys, mu1, mu2)

print(f"Input: {np.array([0, 0])}, Predicted: {predict_matrix(np.array([0, 0]), w)}")
print(f"Input: {np.array([0, 1])}, Predicted: {predict_matrix(np.array([0, 1]), w)}")
print(f"Input: {np.array([1, 0])}, Predicted: {predict_matrix(np.array([1, 0]), w)}")
print(f"Input: {np.array([1, 1])}, Predicted: {predict_matrix(np.array([1, 1]), w)}")

print("Name: MATHESH S")
print("Reg.no: 212223230123")

plt.show()
```

## Output

### Expected XOR Classification

| Input | Actual Output | Predicted Output |
|:---:|:---:|:---:|
| (0, 0) | 0 | 0 |
| (0, 1) | 1 | 1 |
| (1, 0) | 1 | 1 |
| (1, 1) | 0 | 0 |

### Graphical Output

The graph illustrates:
- **Left Plot:** Original XOR input space, showing that the classes are linearly inseparable.
- **Right Plot:** Transformed feature space using Gaussian RBF, showing that the classes become linearly separable.

## Result

Thus, the Radial Basis Function Neural Network (RBFN) was successfully implemented to classify XOR data. The network transforms the linearly inseparable XOR inputs into a feature space where they can be separated and correctly classified.

---

**Technologies Used:** Python, NumPy, Matplotlib

**Libraries Required:**
```bash
pip install numpy matplotlib
```
