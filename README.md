# Handwritten Digit Classifier - PyTorch

A multi-layer perceptron classifying handwritten digits (0–9), built in **PyTorch**.

This is the framework rebuild of my [from-scratch NumPy version](https://github.com/LucaMcAtarsney/MLP-from-Scratch) -
**same network, ~95% accuracy and a fraction of the code.** Having first derived backpropagation by hand,
the goal here was to see exactly what PyTorch automates.

---

## The data

1,797 handwritten digits, each an 8×8 grayscale image (64 pixels):

![Sample digits](images/sample_digits.png)

---

## Network architecture

```
  64 pixels  ──►  hidden layer (16 neurons, ReLU)  ──►  10 outputs (logits)
```

Defined in three lines with `nn.Sequential`. No softmax layer - it's bundled into the loss function.

---

## From scratch → PyTorch

The whole point of this project: every component I built by hand has a one-line PyTorch equivalent.

| Built by hand (NumPy) | PyTorch |
|------------------------|---------|
| `W1, b1, W2, b2` + manual init | `nn.Sequential(nn.Linear(...), ...)` |
| `forward()` | `model(X)` |
| `cce_loss()` | `nn.CrossEntropyLoss()` |
| **entire hand-derived `backward()`** | **`loss.backward()`** |
| `update()` (`W -= lr * dW`) | `optimizer.step()` |

Full backpropagation derivation collapses into a single `loss.backward()` call,
handled automatically by autograd.

---

## Results

**Training loss** falling steadily from the 10-class random baseline:

![Training loss](images/training_loss.png)

**Per-digit accuracy** - strong across all classes:

![Per-digit accuracy](images/per_digit_accuracy.png)

**Test accuracy: ~95%** - matching the from-scratch version, confirming both implementations do the same thing.

---

## Setup

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

Then open `torch_digit_detection.ipynb` and select the `.venv` kernel.

---

## What I learnt

- **What PyTorch automates** - having manually coded backprop first, I understand exactly what
  `loss.backward()` and `optimizer.step()` compute. Doing it by hand is redundant in practice.
- **Tensors vs NumPy arrays** - converting data to tensors with the right dtypes (`float32` for
  inputs, `long` for labels) and why `CrossEntropyLoss` takes integer class indices, not one-hot.
- **`nn.Sequential` and the model abstraction** - how `nn.Linear` bundles weights, biases and the
  forward pass into one object.
- **The training loop in PyTorch** - `zero_grad → backward → step` and why gradients must be
  cleared each epoch.

---

## Built with

PyTorch · NumPy · Matplotlib · scikit-learn (dataset only) · Python 3.12
