# Black-Scholes Option Pricing: Parametric vs. Non-Parametric ML Suite

A modular Python framework that models European call option prices generated via the **Black-Scholes analytical formula** using custom-built machine learning algorithms implemented from scratch in NumPy.

This project evaluates the trade-offs, diagnostic behavior, and edge-case limitations of non-parametric ($k$-Nearest Neighbors) vs. parametric (Multiple Linear Regression) algorithms when approximating non-linear financial derivatives.

---

## Key Highlights & Architectural Features

* **Zero Heavy ML Dependencies:** All estimators ($k\text{NN}$, Ordinary Least Squares Linear Regression, and Feature Scalers) are implemented using pure **NumPy** and linear algebra.
* **Synthetic Options Data Generator:** Simulates $N$ options across diverse parameter spaces ($S \in [50, 150]$, $K \in [60, 140]$, $T \in [0.1, 3.0]$, $r \in [0.01, 0.10]$, $\sigma \in [0.05, 0.80]$).
* **Full Diagnostic Suite:** Evaluates model performance using 7 dedicated diagnostic windows covering step-function fits, $k$-tuning curves, feature-level residual distributions, heteroscedasticity funnel tests, and standardized feature importances.

---

## Repository Structure

```text
.
├── data/
│   ├── generator.py      # Black-Scholes analytical option price generator
│   └── preprocessor.py   # Custom Train/Test Split & Standard Scaler (Z-Score)
├── models/
│   ├── knn.py            # Custom k-Nearest Neighbors Regressor (p-norm distances)
│   └── linear.py         # Custom Ordinary Least Squares (Normal Equation: (X^T X)^-1 X^T y)
├── main.py               # Orchestrator & 7-Window Diagnostic Suite
├── .gitignore            # Excludes virtual environments and cache
└── README.md             # Documentation
