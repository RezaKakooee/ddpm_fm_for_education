# DDPM & Flow Matching for Education

This repository contains clean, self-contained, and **heavily commented** PyTorch implementations of two modern generative modeling paradigms: **Denoising Diffusion Probabilistic Models (DDPM)** and **Flow Matching (FM)**.

The goal of this project is educational. Each file is designed to be read top-to-bottom alongside the original papers or tutorials, with every major equation mapped directly to its implementation.

## 🚀 Contents

- **[`ddpm.py`](./ddpm.py)**: A step-by-step implementation of the classic DDPM ([Ho et al., 2020](https://arxiv.org/abs/2006.11239)).
  - Includes the linear noise schedule, closed-form forward noising (`q_sample`), and the stochastic reverse sampling loop.
- **[`flow_matching.py`](./flow_matching.py)**: A modern approach to generative modeling using Conditional Flow Matching ([Lipman et al., 2023](https://arxiv.org/abs/2210.02747)).
  - Implements straight-line probability paths and ODE-based sampling (Euler and Heun solvers).

## 💡 Key Features

- **Math-First Walkthrough**: The code prioritizes clarity by using notation that matches the literature (e.g., $\alpha_t$, $\beta_t$, $x_t$, $v_\theta$).
- **In-Depth Documentation**: Every component—from Sinusoidal Time Embeddings to GroupNorm choices—includes comments explaining *why* it is used.
- **Shared Architecture**: Both methods use a similar U-Net architecture, highlighting that the fundamental difference lies in the **loss function** and **sampling procedure**, not the network itself.
- **Self-Contained**: Each script handles data loading (MNIST), model definition, training, and sampling in a single file.

## 🛠️ Requirements

```bash
pip install torch torchvision
```

## 🏃 Getting Started

To train a model on MNIST and watch it generate samples:

```bash
# Run DDPM training
python ddpm.py

# Run Flow Matching training
python flow_matching.py
```


## 📊 Quick Comparison

| Feature | DDPM | Flow Matching |
| :--- | :--- | :--- |
| **Training Target** | Predict the noise ($\epsilon$) | Predict the velocity ($v$) |
| **Trajectory** | Stochastic (jagged) | Deterministic (smooth) |
| **Time Steps** | Discrete integers (e.g., 1000) | Continuous floats in $[0, 1]$ |
| **Sampling** | Stochastic Langevin-like steps | ODE Integration (Euler/Heun) |
| **Complexity** | Requires noise schedule math | Simple linear interpolation |

---
*Created for education. Feel free to use this as a starting point for your own diffusion/flow experiments!*