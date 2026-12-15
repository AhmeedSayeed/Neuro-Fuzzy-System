# Neuro-Fuzzy System

A modular **Hybrid Soft Computing System** combining a **from-scratch Feedforward Neural Network (FFNN)** with **Fuzzy Logic** to solve real-world decision-making and classification problems under uncertainty.

---

## Project Overview

This repository is organized into two core parts:

1. **Part 1 — Neural Network Framework (`nn_framework/`)**:
   A reusable, object-oriented Feedforward Neural Network implemented from scratch in Python (using NumPy for matrix operations) without external ML/NN libraries.
2. **Part 2 — Hybrid Neuro-Fuzzy System**:
   Integrates the custom neural network with a Fuzzy Logic system (via `scikit-fuzzy`) in a sequential pipeline to handle both complex non-linear pattern learning and uncertain/linguistic domain knowledge.

---

## Repository Structure

```text
Neuro-Fuzzy-System/
├── nn_framework/               # From-scratch modular FFNN package
│   ├── __init__.py             # Public package exports
│   ├── activations.py          # Activation ABC + Sigmoid, Tanh, ReLU, Softmax, Linear
│   ├── losses.py               # Loss ABC + MSE, Binary Cross-Entropy, Categorical Cross-Entropy
│   ├── config.py               # TrainingConfig (hyperparameter container)
│   ├── layer.py                # DenseLayer (weights, biases, cached states, forward/backward)
│   └── network.py              # NeuralNetwork orchestrator (fit, evaluate, predict, save, load)
├── problems_description.md     # Candidate hybrid problem definitions
└── README.md                   # Project documentation
```

---

## Part 1: Neural Network Architecture

The neural network follows a decoupled, object-oriented design using the **Strategy Pattern** for activations and loss functions, separating network topology from training hyperparameters:

| Module | Class(es) | Responsibility |
| :--- | :--- | :--- |
| `activations.py` | `Activation`, `Sigmoid`, `Tanh`, `ReLU`, `Softmax`, `Linear` | Elementwise forward activation $f(\text{net})$ and derivative $f'(\text{net})$. |
| `losses.py` | `Loss`, `MSELoss`, `BinaryCrossEntropyLoss`, `CategoricalCrossEntropyLoss` | Scalar loss computation and output-layer gradient $\frac{\partial E}{\partial a^o}$. |
| `config.py` | `TrainingConfig` | Holds training hyperparameters (`learning_rate`, `epochs`, `batch_size`, `loss`, `error_threshold`, `random_seed`). |
| `layer.py` | `DenseLayer` | Owns layer parameters ($W^h$, $b^h$), caches forward activations ($A^{h-1}$, $\text{net}^h$, $A^h$), computes local $\delta^h$ and gradients (`dW`, `db`), and updates weights. |
| `network.py` | `NeuralNetwork` | Maintains `layers: list[DenseLayer]`, coordinates `forward`/`backward`, manages training (`fit`), `evaluate`, `predict`, and model persistence (`save`/`load`). |

### Key Capabilities
- **Flexible Architecture:** Arbitrary number of hidden layers, neurons per layer, activation functions, bias toggles, and weight initializers (`uniform`, `xavier`, `he`).
- **Training Modes:** Supports vanilla stochastic gradient descent (`batch_size=1`), mini-batch, and full-batch gradient descent, with optional early stopping via `error_threshold` and epoch callbacks.
- **Persistence:** Saves and restores full architecture, hyperparameters, and learned weights/biases.

### Intended Usage

```python
from nn_framework import NeuralNetwork, TrainingConfig

config = TrainingConfig(
    learning_rate=0.05,
    epochs=200,
    batch_size=16,
    loss="bce",
    error_threshold=1e-4,
    random_seed=42,
)

model = NeuralNetwork(input_dim=8, config=config)
model.add_layer(16, activation="relu", weight_init="he")
model.add_layer(8, activation="relu", weight_init="he")
model.add_layer(1, activation="sigmoid", weight_init="xavier")

history = model.fit(X_train, y_train, x_val=X_val, y_val=y_val)
metrics = model.evaluate(X_test, y_test)
model.save("saved_model.json")

loaded_model = NeuralNetwork.load("saved_model.json")
predictions = loaded_model.predict(X_new)
```

---

## Part 2: Hybrid Neuro-Fuzzy Integration

The custom NN is designed to integrate cleanly with a Fuzzy Logic module in either sequential direction:

- **NN → Fuzzy (Neuro-Fuzzy):** Uses the neural network to predict risk/failure probabilities from raw data, then passes those predictions with domain variables into a Fuzzy Inference System for an interpretable decision score — see [`problems_description.md`](problems_description.md).

---

## Requirements

- **Python** 3.10+
- **NumPy** (matrix operations for the from-scratch NN)
- **scikit-fuzzy** (fuzzy logic component)
