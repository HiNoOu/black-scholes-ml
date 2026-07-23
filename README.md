# Black-Scholes Option Pricing: Parametric vs. Non-Parametric ML Suite

A modular Python framework that models European call option prices generated via the **Black-Scholes analytical formula** using custom-built machine learning algorithms implemented from scratch using pure **NumPy**.

This project evaluates the trade-offs, diagnostic behavior, bias-variance tradeoffs, and edge-case limitations of non-parametric ($k$-Nearest Neighbors) vs. parametric linear and polynomial models when approximating highly non-linear financial derivatives.

---

## Key Highlights & Architectural Features

* **Zero Heavy ML Dependencies:** All algorithms ($k\text{NN}$, Ordinary Least Squares Linear Regression, Polynomial Feature Transformers up to Degree 6, and Z-score Scalers) are written from scratch using standard linear algebra and NumPy operations.
* **Synthetic Options Data Generator:** Simulates options across realistic parameter spaces:
  $$\text{Stock Price } (S) \in [50, 150], \quad \text{Strike Price } (K) \in [60, 140], \quad \text{Time to Expiry } (T) \in [0.1, 3.0], \quad \text{Rate } (r) \in [0.01, 0.10], \quad \text{Volatility } (\sigma) \in [0.05, 0.80]$$
* **13-Window Visual Diagnostic Suite:** A comprehensive execution pipeline featuring step-function fits, $k$-tuning curves, feature-level residual distributions, variance funnel tests, coefficient stability tracking across polynomial degrees, and side-by-side benchmark bar charts.
* **Model Comparison:** Direct evaluation showing how adding quadratic interaction terms ($d=2$) drastically reduces non-linear approximation errors compared to standard linear regression and non-parametric $k\text{NN}$.

---

## Repository Structure

```text
.
├── data/
│   ├── generator.py            # Black-Scholes analytical option price generator
│   └── preprocessor.py         # Custom Train/Test Split & Standard Scaler (Z-score)
├── models/
│   ├── knn.py                  # Custom k-Nearest Neighbors Regressor (Minkowski distance)
│   ├── linear.py               # Custom OLS Linear Regression via Normal Equations: (X^T X)^-1 X^T y
│   └── polynomial.py           # Custom Polynomial Feature Expander (Combinatorial degree combinations)
├── main.py                     # Orchestrator & 13-Window Visual Diagnostic Suite
├── Black Scholes Model Report.pdf # Comprehensive analysis report & insights
├── .gitignore                  # Excludes virtual environments, cache, and OS artifacts
└── README.md                   # Documentation
