import numpy as np
import matplotlib.pyplot as plt
from data.generator import Generate_OptionData
from data.preprocessor import train_test_split, Std_Scaler
from models.knn import KNNRegressor
from models.linear import LinearRegression

def calculate_rmse(y_true, y_pred):
    """CS109a RMSE Formula: sqrt( mean( (y - y_hat)^2 ) )"""
    return np.sqrt(np.mean((y_true - y_pred)**2))

def main():
    # -------------------------------------------------------------
    # 1. SETUP MAIN DATASET & PREPROCESSING
    # -------------------------------------------------------------
    X, y = Generate_OptionData(n=3000, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_ratio=0.8)

    scaler = Std_Scaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # =============================================================
    # SECTION A: kNN REGRESSION PIPELINE & WINDOWS
    # =============================================================

    # 1. Compute Test RMSE vs K Curve (Finding Optimal K)
    k_range = range(1, 30)
    test_rmse_list = []

    for k in k_range:
        knn = KNNRegressor(k=k, p=2, weights='uniform')
        knn.fit(X_train_scaled, y_train)
        
        y_test_pred = knn.predict(X_test_scaled)
        test_rmse_list.append(calculate_rmse(y_test, y_test_pred))

    best_k = k_range[np.argmin(test_rmse_list)]
    min_rmse = min(test_rmse_list)

    # 2. Prepare 1D Data Grid for CS109a Step-Functions
    X_1d_train = X_train[:, 0:1]  # Column 0: Stock Price (S)
    X_1d_scaler = Std_Scaler()
    X_1d_scaled = X_1d_scaler.fit_transform(X_1d_train)

    x_grid = np.linspace(X_1d_train.min(), X_1d_train.max(), 500).reshape(-1, 1)
    x_grid_scaled = X_1d_scaler.transform(x_grid)

    models_to_compare = {
        'k=1 (Overfit)': (1, 'gray', '--'),
        f'k={best_k} (Optimal)': (best_k, 'green', '-'),
        'k=70 (Underfit)': (70, 'red', '-')
    }

    # --- kNN WINDOW 1: 3 CS109a CONCEPT PANELS ---
    fig1, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: RMSE vs. K Curve
    ax1.plot(k_range, test_rmse_list, marker='o', color='black', linewidth=1.5, markersize=4)
    ax1.axvline(x=best_k, color='green', linestyle='--', linewidth=2, 
                label=f'Optimal k={best_k}\n(RMSE=${min_rmse:.2f})')
    ax1.scatter([best_k], [min_rmse], color='green', s=100, zorder=5)
    ax1.set_title('1. Test RMSE vs. K', fontsize=11, fontweight='bold')
    ax1.set_xlabel('k (Neighbors)', fontsize=10)
    ax1.set_ylabel('Test RMSE ($)', fontsize=10)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel 2: CS109a Multi-Model Comparison
    ax2.scatter(X_1d_train[:120], y_train[:120], color='black', marker='x', alpha=0.4, label='Data Points')
    for label, (k, color, style) in models_to_compare.items():
        m = KNNRegressor(k=k, p=2, weights='uniform')
        m.fit(X_1d_scaled, y_train)
        y_grid_pred = m.predict(x_grid_scaled)
        lw = 2.5 if k == best_k else 1.5
        ax2.plot(x_grid, y_grid_pred, label=label, color=color, linestyle=style, linewidth=lw)

    ax2.set_title('2. Model Comparison (k=1 vs 7 vs 70)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Stock Price ($)', fontsize=10)
    ax2.set_ylabel('Option Price ($)', fontsize=10)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Panel 3: Isolated Optimal Fit (k=7)
    optimal_knn_1d = KNNRegressor(k=best_k, p=2, weights='uniform')
    optimal_knn_1d.fit(X_1d_scaled, y_train)
    y_optimal_pred_1d = optimal_knn_1d.predict(x_grid_scaled)

    ax3.scatter(X_1d_train[:120], y_train[:120], color='black', marker='x', alpha=0.5, label='Actual Data')
    ax3.plot(x_grid, y_optimal_pred_1d, color='green', linewidth=2.5, label=f'Optimal Fit (k={best_k})')
    ax3.set_title(f'3. Isolated Optimal Model (k={best_k})', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Stock Price ($)', fontsize=10)
    ax3.set_ylabel('Option Price ($)', fontsize=10)
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    fig1.tight_layout()

    # --- kNN WINDOW 2: 4 RESIDUAL DIAGNOSTIC PANELS ---
    full_knn = KNNRegressor(k=best_k, p=2, weights='uniform')
    full_knn.fit(X_train_scaled, y_train)
    
    y_test_pred_knn = full_knn.predict(X_test_scaled)
    residuals_knn = y_test - y_test_pred_knn

    feature_indices = [0, 1, 2, 4]  # S, K, T, sigma (Col 4)
    feature_names = ['Stock Price (S)', 'Strike Price (K)', 'Time to Expiry (T)', 'Volatility (sigma)']

    fig2, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for plot_idx, col_idx in enumerate(feature_indices):
        ax = axes[plot_idx]
        feature_vals = X_test[:, col_idx]

        ax.scatter(feature_vals, residuals_knn, alpha=0.4, color='purple', edgecolors='k', linewidth=0.2)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')

        ax.set_title(f'Residuals vs. {feature_names[plot_idx]}', fontsize=11, fontweight='bold')
        ax.set_xlabel(feature_names[plot_idx], fontsize=10)
        ax.set_ylabel(r'Residual ($Actual - Predicted$)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig2.suptitle(f'Window 2: kNN Residual Analysis for Optimal k={best_k} (Test Set)', fontsize=13, fontweight='bold')
    fig2.tight_layout()

    # --- kNN WINDOW 3: CURSE OF DIMENSIONALITY ---
    sample_sizes = [500, 1500, 4000]
    colors = ['crimson', 'darkorange', 'dodgerblue']
    
    fig3, ax_curse = plt.subplots(figsize=(10, 6))

    print("Running Curse of Dimensionality experiment across sample sizes...")
    for n_samples, col in zip(sample_sizes, colors):
        X_sub, y_sub = Generate_OptionData(n=n_samples, seed=42)
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, train_ratio=0.8)

        sc = Std_Scaler()
        X_tr_sc = sc.fit_transform(X_tr)
        X_te_sc = sc.transform(X_te)

        rmse_sub = []
        for k in k_range:
            m_sub = KNNRegressor(k=k, p=2, weights='uniform')
            m_sub.fit(X_tr_sc, y_tr)
            y_te_pred = m_sub.predict(X_te_sc)
            rmse_sub.append(calculate_rmse(y_te, y_te_pred))

        best_k_sub = k_range[np.argmin(rmse_sub)]
        min_rmse_sub = min(rmse_sub)

        ax_curse.plot(k_range, rmse_sub, color=col, linewidth=2, 
                      label=f'N={n_samples} (Optimal k={best_k_sub}, RMSE=${min_rmse_sub:.2f})')
        ax_curse.scatter([best_k_sub], [min_rmse_sub], color=col, s=80, zorder=5)

    ax_curse.set_title('Window 3: Curse of Dimensionality (How Sample Size Shifts Optimal K)', 
                       fontsize=12, fontweight='bold')
    ax_curse.set_xlabel('k (Neighbors)', fontsize=11)
    ax_curse.set_ylabel('Test RMSE ($)', fontsize=11)
    ax_curse.legend(fontsize=10)
    ax_curse.grid(True, alpha=0.3)

    fig3.tight_layout()

    # =============================================================
    # SECTION B: LINEAR REGRESSION PIPELINE & WINDOWS
    # =============================================================

    # 1. Train OLS Model
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)

    # 2. Evaluate on Test Set
    y_test_pred_lr = lr.predict(X_test_scaled)
    residuals_lr = y_test - y_test_pred_lr
    test_rmse_lr = calculate_rmse(y_test, y_test_pred_lr)

    feature_names_all = [
        'Stock Price (S)', 
        'Strike Price (K)', 
        'Time to Expiry (T)', 
        'Interest Rate (r)', 
        'Volatility (sigma)'
    ]

    # --- LINEAR REGRESSION WINDOW 4: PREDICTED VS ACTUAL ---
    fig4, ax_fit = plt.subplots(figsize=(7, 6))

    ax_fit.scatter(y_test_pred_lr, y_test, alpha=0.4, color='dodgerblue', edgecolors='k', linewidth=0.2)
    
    min_val = min(y_test.min(), y_test_pred_lr.min())
    max_val = max(y_test.max(), y_test_pred_lr.max())
    ax_fit.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Fit Line (y = x)')

    ax_fit.set_title(f'Window 4: Linear Regression Predicted vs. Actual (Test RMSE = ${test_rmse_lr:.2f})', 
                     fontsize=11, fontweight='bold')
    ax_fit.set_xlabel('Predicted Option Price ($)', fontsize=10)
    ax_fit.set_ylabel('Actual Option Price ($)', fontsize=10)
    ax_fit.grid(True, alpha=0.3)
    ax_fit.legend()
    fig4.tight_layout()

    # --- LINEAR REGRESSION WINDOW 5: 4-FEATURE RESIDUAL GRID ---
    fig5, axes_lr = plt.subplots(2, 2, figsize=(14, 9))
    axes_lr = axes_lr.flatten()

    for plot_idx, col_idx in enumerate(feature_indices):
        ax = axes_lr[plot_idx]
        feature_vals = X_test[:, col_idx]

        ax.scatter(feature_vals, residuals_lr, alpha=0.4, color='dodgerblue', edgecolors='k', linewidth=0.2)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')

        ax.set_title(f'Residuals vs. {feature_names[plot_idx]}', fontsize=11, fontweight='bold')
        ax.set_xlabel(feature_names[plot_idx], fontsize=10)
        ax.set_ylabel(r'Residual ($Actual - Predicted$)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig5.suptitle('Window 5: Linear Regression Residual Diagnostics across Option Features', 
                  fontsize=13, fontweight='bold')
    fig5.tight_layout()

    # --- LINEAR REGRESSION WINDOW 6: HOMOSCEDASTICITY FUNNEL TEST ---
    fig6, ax_homo = plt.subplots(figsize=(8, 6))

    ax_homo.scatter(y_test_pred_lr, residuals_lr, alpha=0.4, color='purple', edgecolors='k', linewidth=0.2)
    ax_homo.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')

    ax_homo.set_title('Window 6: Residuals vs. Predicted Option Price (Variance Funnel Test)', 
                      fontsize=11, fontweight='bold')
    ax_homo.set_xlabel('Predicted Option Price ($)', fontsize=10)
    ax_homo.set_ylabel(r'Residual ($Actual - Predicted$)', fontsize=10)
    ax_homo.grid(True, alpha=0.3)
    ax_homo.legend()
    fig6.tight_layout()

    # --- LINEAR REGRESSION WINDOW 7: STANDARDIZED FEATURE IMPORTANCE ---
    fig7, ax_bar = plt.subplots(figsize=(9, 5))

    weights = lr.weights.flatten()
    bars = ax_bar.bar(feature_names_all, weights, color='teal', edgecolor='black', alpha=0.7)
    ax_bar.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

    for bar in bars:
        height = bar.get_height()
        va = 'bottom' if height >= 0 else 'top'
        ax_bar.annotate(f'${height:.2f}$',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3 if height >= 0 else -10),
                        textcoords="offset points",
                        ha='center', va=va, fontsize=9, fontweight='bold')

    ax_bar.set_title(r'Window 7: Standardized Feature Importance ($\beta$ Coefficients)', 
                     fontsize=11, fontweight='bold')
    ax_bar.set_ylabel(r'Coefficient Weight ($\beta$ per 1-SD change)', fontsize=10)
    ax_bar.grid(True, alpha=0.3, axis='y')
    fig7.tight_layout()

    # Render all 7 figure windows
    plt.show()

if __name__ == "__main__":
    main()