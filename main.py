import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations_with_replacement

from data.generator import Generate_OptionData
from data.preprocessor import train_test_split, Std_Scaler
from models.knn import KNNRegressor
from models.linear import LinearRegression
from models.polynomial import PolynomialFeatures

def calculate_rmse(y_true, y_pred):
    """CS109a RMSE Formula: sqrt( mean( (y - y_hat)^2 ) )"""
    return np.sqrt(np.mean((y_true - y_pred)**2))

def calculate_r2(y_true, y_pred):
    """Calculates Coefficient of Determination (R^2 Score)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

def get_poly_feature_names(feature_names, degree=2):
    """Generates human-readable names for polynomial expanded terms (e.g., 'S*sigma', 'S^2')."""
    names = []
    n_features = len(feature_names)
    for d in range(1, degree + 1):
        for combos in combinations_with_replacement(range(n_features), d):
            if len(combos) == 1:
                names.append(feature_names[combos[0]])
            elif len(combos) == 2 and combos[0] == combos[1]:
                names.append(f"{feature_names[combos[0]]}^2")
            else:
                names.append("*".join([feature_names[i] for i in combos]))
    return names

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

    short_feature_names = ['S', 'K', 'T', 'r', 'σ']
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

    # =============================================================
    # SECTION C: POLYNOMIAL REGRESSION PIPELINE & WINDOWS
    # =============================================================
    print("\nFitting Polynomial Regression across degrees 1 through 6...")

    degrees = [1, 2, 3, 4, 5, 6]
    poly_train_rmse = []
    poly_test_rmse = []
    poly_feature_counts = []

    poly_models = {}
    poly_predictions = {}
    poly_residuals = {}

    key_terms = ['S^2', 'S*K', 'K^2']
    term_coef_history = {term: [] for term in key_terms}

    for d in degrees:
        poly_transformer = PolynomialFeatures(degree=d, include_bias=False)
        X_train_poly = poly_transformer.fit_transform(X_train)
        X_test_poly = poly_transformer.transform(X_test)

        n_expanded = X_train_poly.shape[1]
        poly_feature_counts.append(n_expanded)

        scaler_poly = Std_Scaler()
        X_train_poly_scaled = scaler_poly.fit_transform(X_train_poly)
        X_test_poly_scaled = scaler_poly.transform(X_test_poly)

        model = LinearRegression()
        model.fit(X_train_poly_scaled, y_train)

        y_train_pred = model.predict(X_train_poly_scaled)
        y_test_pred = model.predict(X_test_poly_scaled)

        train_rmse = calculate_rmse(y_train, y_train_pred)
        test_rmse = calculate_rmse(y_test, y_test_pred)

        poly_train_rmse.append(train_rmse)
        poly_test_rmse.append(test_rmse)

        poly_models[d] = model
        poly_predictions[d] = y_test_pred
        poly_residuals[d] = y_test - y_test_pred

        feature_names_d = get_poly_feature_names(short_feature_names, degree=d)
        weights_d = model.weights.flatten()
        
        for term in key_terms:
            if term in feature_names_d:
                idx = feature_names_d.index(term)
                term_coef_history[term].append(weights_d[idx])
            else:
                term_coef_history[term].append(np.nan)

        print(f" -> Degree {d}: Features={n_expanded:3d} | Train RMSE=${train_rmse:.2f} | Test RMSE=${test_rmse:.2f}")

    # --- POLYNOMIAL WINDOW 8: BIAS-VARIANCE TRADEOFF & FEATURE EXPLOSION ---
    fig8, (ax_p_rmse, ax_p_feat) = plt.subplots(1, 2, figsize=(15, 5))

    x_indices = np.arange(len(degrees))
    width = 0.35

    rects1 = ax_p_rmse.bar(x_indices - width/2, poly_train_rmse, width, label='Train RMSE', color='dodgerblue', alpha=0.85, edgecolor='black')
    rects2 = ax_p_rmse.bar(x_indices + width/2, poly_test_rmse, width, label='Test RMSE', color='crimson', alpha=0.85, edgecolor='black')

    for rect in rects1 + rects2:
        h = rect.get_height()
        ax_p_rmse.annotate(f'${h:.2f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                           xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax_p_rmse.set_xticks(x_indices)
    ax_p_rmse.set_xticklabels([f'Degree {d}' for d in degrees])
    ax_p_rmse.set_title('1. Train vs. Test RMSE Gap (Degrees 1 to 6)', fontsize=11, fontweight='bold')
    ax_p_rmse.set_ylabel('RMSE ($)', fontsize=10)
    ax_p_rmse.legend()
    ax_p_rmse.grid(True, alpha=0.3, axis='y')

    bars_feat = ax_p_feat.bar([f'Degree {d}' for d in degrees], poly_feature_counts, color='darkorange', edgecolor='black', alpha=0.8, width=0.4)
    for bar in bars_feat:
        h = bar.get_height()
        ax_p_feat.annotate(f'{h}', xy=(bar.get_x() + bar.get_width() / 2, h),
                           xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax_p_feat.set_title('2. Combinatorial Feature Count Growth', fontsize=11, fontweight='bold')
    ax_p_feat.set_ylabel('Expanded Feature Count ($d$)', fontsize=10)
    ax_p_feat.grid(True, alpha=0.3, axis='y')

    fig8.suptitle('Window 8: Polynomial Degree Tradeoffs (Overfitting Gap & Combinatorial Expansion)', fontsize=13, fontweight='bold')
    fig8.tight_layout()

    # --- POLYNOMIAL WINDOW 9: DEGREE 2 RESIDUAL ANALYSIS GRID ---
    fig9, axes_poly_res = plt.subplots(2, 2, figsize=(14, 9))
    axes_poly_res = axes_poly_res.flatten()

    residuals_deg2 = poly_residuals[2]

    for plot_idx, col_idx in enumerate(feature_indices):
        ax = axes_poly_res[plot_idx]
        feature_vals = X_test[:, col_idx]

        ax.scatter(feature_vals, residuals_deg2, alpha=0.4, color='forestgreen', edgecolors='k', linewidth=0.2)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')

        ax.set_title(f'Degree 2 Residuals vs. {feature_names[plot_idx]}', fontsize=11, fontweight='bold')
        ax.set_xlabel(feature_names[plot_idx], fontsize=10)
        ax.set_ylabel(r'Residual ($Actual - Predicted$)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig9.suptitle('Window 9: Quadratic Polynomial (Degree 2) Residual Diagnostics', fontsize=13, fontweight='bold')
    fig9.tight_layout()

    # --- POLYNOMIAL WINDOW 10: PREDICTED VS ACTUAL & FUNNEL TEST (DEGREE 2) ---
    fig10, (ax_p_fit, ax_p_funnel) = plt.subplots(1, 2, figsize=(15, 6))

    y_pred_deg2 = poly_predictions[2]

    ax_p_fit.scatter(y_pred_deg2, y_test, alpha=0.4, color='forestgreen', edgecolors='k', linewidth=0.2)
    min_val_p = min(y_test.min(), y_pred_deg2.min())
    max_val_p = max(y_test.max(), y_pred_deg2.max())
    ax_p_fit.plot([min_val_p, max_val_p], [min_val_p, max_val_p], 'r--', linewidth=2, label='Perfect Fit Line (y = x)')
    ax_p_fit.set_title(f'Predicted vs. Actual (Degree 2, Test RMSE = ${poly_test_rmse[1]:.2f})', fontsize=11, fontweight='bold')
    ax_p_fit.set_xlabel('Predicted Option Price ($)', fontsize=10)
    ax_p_fit.set_ylabel('Actual Option Price ($)', fontsize=10)
    ax_p_fit.grid(True, alpha=0.3)
    ax_p_fit.legend()

    ax_p_funnel.scatter(y_pred_deg2, residuals_deg2, alpha=0.4, color='darkmagenta', edgecolors='k', linewidth=0.2)
    ax_p_funnel.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')
    ax_p_funnel.set_title('Residuals vs. Predicted Price (Variance Funnel Test)', fontsize=11, fontweight='bold')
    ax_p_funnel.set_xlabel('Predicted Option Price ($)', fontsize=10)
    ax_p_funnel.set_ylabel(r'Residual ($Actual - Predicted$)', fontsize=10)
    ax_p_funnel.grid(True, alpha=0.3)
    ax_p_funnel.legend()

    fig10.suptitle('Window 10: Quadratic Polynomial (Degree 2) Performance & Variance Diagnostics', fontsize=13, fontweight='bold')
    fig10.tight_layout()

    # --- POLYNOMIAL WINDOW 11: DEGREE-2 STANDARDIZED FEATURE IMPORTANCE ---
    fig11, ax_deg2_importance = plt.subplots(figsize=(14, 6))

    poly2_weights = poly_models[2].weights.flatten()
    poly2_names = get_poly_feature_names(short_feature_names, degree=2)

    bars_deg2 = ax_deg2_importance.bar(poly2_names, poly2_weights, color='teal', edgecolor='black', alpha=0.75)
    ax_deg2_importance.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

    for bar in bars_deg2:
        height = bar.get_height()
        va = 'bottom' if height >= 0 else 'top'
        ax_deg2_importance.annotate(f'${height:.2f}$',
                                    xy=(bar.get_x() + bar.get_width() / 2, height),
                                    xytext=(0, 3 if height >= 0 else -10),
                                    textcoords="offset points",
                                    ha='center', va=va, fontsize=8, fontweight='bold', rotation=45 if abs(height) > 10 else 0)

    ax_deg2_importance.set_title(r'Window 11: Quadratic Polynomial (Degree 2) Standardized Feature Importance ($\beta$ Coefficients)', 
                                 fontsize=12, fontweight='bold')
    ax_deg2_importance.set_ylabel(r'Coefficient Weight ($\beta$ per 1-SD change)', fontsize=10)
    ax_deg2_importance.set_xlabel('Expanded Term (Powers & Interactions)', fontsize=10)
    ax_deg2_importance.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right', fontsize=9)
    fig11.tight_layout()

    # --- POLYNOMIAL WINDOW 12: COEFFICIENT STABILITY DIAGNOSTIC ACROSS DEGREES ---
    fig12, ax_stability = plt.subplots(figsize=(10, 6))

    line_styles = {'S^2': 'o-', 'S*K': 's--', 'K^2': '^:'}
    line_colors = {'S^2': 'crimson', 'S*K': 'dodgerblue', 'K^2': 'forestgreen'}

    for term in key_terms:
        ax_stability.plot(degrees[1:], term_coef_history[term][1:], line_styles[term], 
                          color=line_colors[term], linewidth=2.5, markersize=8, label=f'Term: {term}')

    ax_stability.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax_stability.set_title(r'Window 12: Multicollinearity Check — Stability of Key Moneyness Terms ($S^2, S \cdot K, K^2$)', 
                           fontsize=12, fontweight='bold')
    ax_stability.set_xlabel('Polynomial Degree ($d$)', fontsize=11)
    ax_stability.set_ylabel(r'Standardized Coefficient Weight ($\beta$)', fontsize=11)
    ax_stability.set_xticks(degrees[1:])
    ax_stability.set_xticklabels([f'Degree {d}' for d in degrees[1:]])
    ax_stability.grid(True, alpha=0.3)
    ax_stability.legend(fontsize=11)

    fig12.tight_layout()

    # =============================================================
    # SECTION D: WINDOW 13 - SIDE-BY-SIDE MODEL COMPARISON
    # =============================================================

    # 1. Gather Predictions on Identical Test Set
    rmse_knn = y_test_pred_knn_rmse = calculate_rmse(y_test, y_test_pred_knn)
    rmse_lr = test_rmse_lr
    rmse_poly2 = poly_test_rmse[1]  # Index 1 = Degree 2

    r2_knn = calculate_r2(y_test, y_test_pred_knn)
    r2_lr = calculate_r2(y_test, y_test_pred_lr)
    r2_poly2 = calculate_r2(y_test, y_pred_deg2)

    model_names = [f'kNN\n(k={best_k})', 'Multi-Linear\n(Degree 1)', 'Poly Linear\n(Degree 2)']
    rmse_scores = [rmse_knn, rmse_lr, rmse_poly2]
    r2_scores = [r2_knn, r2_lr, r2_poly2]
    bar_colors = ['purple', 'dodgerblue', 'forestgreen']

    # --- WINDOW 13: STANDALONE SIDE-BY-SIDE COMPARISON FIGURE ---
    fig13, (ax_comp_rmse, ax_comp_r2) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: Test RMSE Comparison
    bars_rmse = ax_comp_rmse.bar(model_names, rmse_scores, color=bar_colors, edgecolor='black', alpha=0.85, width=0.45)
    for bar in bars_rmse:
        h = bar.get_height()
        ax_comp_rmse.annotate(f'${h:.2f}',
                              xy=(bar.get_x() + bar.get_width() / 2, h),
                              xytext=(0, 4), textcoords="offset points",
                              ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax_comp_rmse.set_title('1. Test RMSE ($) Comparison (Lower is Better)', fontsize=11, fontweight='bold')
    ax_comp_rmse.set_ylabel('Test RMSE ($)', fontsize=10)
    ax_comp_rmse.grid(True, alpha=0.3, axis='y')

    # Panel 2: Test R^2 Score Comparison
    bars_r2 = ax_comp_r2.bar(model_names, r2_scores, color=bar_colors, edgecolor='black', alpha=0.85, width=0.45)
    for bar in bars_r2:
        h = bar.get_height()
        ax_comp_r2.annotate(f'{h:.4f}',
                            xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 4), textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax_comp_r2.set_title('2. Test $R^2$ Score Comparison (Higher is Better)', fontsize=11, fontweight='bold')
    ax_comp_r2.set_ylabel(r'Coefficient of Determination ($R^2$)', fontsize=10)
    ax_comp_r2.set_ylim(min(r2_scores) - 0.05, 1.02)
    ax_comp_r2.grid(True, alpha=0.3, axis='y')

    fig13.suptitle('Window 13: Model Benchmark Comparison on Identical Test Set (kNN vs Linear vs Quadratic)', 
                   fontsize=13, fontweight='bold')
    fig13.tight_layout()

    # Render all 13 figure windows
    plt.show()

if __name__ == "__main__":
    main()