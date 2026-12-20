import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from rf_utils import (
    DEFAULT_DATA_PATH,
    ensure_dirs,
    get_suffix,
    load_dataset,
    get_train_cal_test_split,
    load_best_rf_params,
    build_rf_model,
)


def run_permutation_importance(data_path: str, out_dir: str, include_cultivar: bool, n_repeats: int):
    results_dir, plots_dir = ensure_dirs(out_dir)
    suffix = get_suffix(include_cultivar)

    clean_df, X, y = load_dataset(data_path, include_cultivar=include_cultivar)
    splits = get_train_cal_test_split(X, y, random_state=42)

    X_tr, y_tr = splits["X_tr"], splits["y_tr"]
    X_te, y_te = splits["X_te"], splits["y_te"]

    best_params = load_best_rf_params(results_dir, include_cultivar=include_cultivar)
    rf_model = build_rf_model(best_params, oob_score=False, random_state=42, n_jobs=-1)
    rf_model.fit(X_tr, y_tr)

    y_te_pred = rf_model.predict(X_te)
    te_r2 = r2_score(y_te, y_te_pred)
    te_rmse = float(np.sqrt(mean_squared_error(y_te, y_te_pred)))
    te_mae = float(mean_absolute_error(y_te, y_te_pred))

    print(f"Split sizes -> Train: {len(X_tr)} | Cal: {len(splits['X_cal'])} | Held-out Test: {len(X_te)}")
    print(f"Held-out Test Metrics -> R^2: {te_r2:.4f} | RMSE: {te_rmse:.3f} | MAE: {te_mae:.3f} ton/ha")
    print(f"Computing Permutation Importance on Held-out Test Set (n_repeats={n_repeats})...")

    perm_result = permutation_importance(
        rf_model, X_te, y_te, n_repeats=n_repeats, random_state=42, n_jobs=-1
    )

    df_imp = pd.DataFrame({
        "Feature": X.columns,
        "MDI_Importance": rf_model.feature_importances_,
        "MDI_Std": np.std([t.feature_importances_ for t in rf_model.estimators_], axis=0),
        "Permutation_Importance": perm_result.importances_mean,
        "Permutation_Std": perm_result.importances_std,
    }).sort_values("Permutation_Importance", ascending=False).reset_index(drop=True)

    imp_csv = os.path.join(results_dir, f"RF_Feature_Importance_HoldoutTest{suffix}.csv")
    df_imp.to_csv(imp_csv, index=False)
    print(f"Saved importance table -> {imp_csv}")
    print(df_imp.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Plot horizontal bar chart
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    df_plot = df_imp.sort_values("Permutation_Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, max(8, len(df_plot) * 0.33)), dpi=300)

    colors = [
        "#d9534f" if f.startswith("cultivar_") else
        "#2ca02c" if any(f.startswith(w) for w in ["sun_", "rain", "temp"]) else
        "#1f77b4"
        for f in df_plot["Feature"]
    ]

    bars = ax.barh(
        df_plot["Feature"],
        df_plot["Permutation_Importance"],
        xerr=df_plot["Permutation_Std"],
        color=colors,
        alpha=0.85,
        capsize=3,
        edgecolor="#333333",
        lw=0.6,
    )

    for bar, val in zip(bars, df_plot["Permutation_Importance"]):
        if val > 0:
            ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                    va="center", ha="left", fontsize=8.5, color="#333333")

    leg_elems = [
        Patch(facecolor="#1f77b4", edgecolor="#333333", label="Soil / Fertilizer"),
        Patch(facecolor="#2ca02c", edgecolor="#333333", label="Seasonal Weather"),
    ]
    if include_cultivar:
        leg_elems.append(Patch(facecolor="#d9534f", edgecolor="#333333", label="Cultivar Indicator"))

    ax.legend(handles=leg_elems, loc="lower right", frameon=True, fontsize=9.5)
    ax.set_title(
        f"Held-Out Test Permutation Importance (N_test={len(X_te)}, d={X.shape[1]}, repeats={n_repeats})\n"
        f"Test R² = {te_r2:.4f} | Test RMSE = {te_rmse:.3f} ton/ha",
        fontsize=12.5, fontweight="bold", pad=12
    )
    ax.set_xlabel("Mean Decrease in R² (Permutation Importance)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    imp_plot = os.path.join(plots_dir, f"RF_Permutation_Importance_HoldoutTest{suffix}.png")
    fig.savefig(imp_plot, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved importance plot  -> {imp_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute & Plot Permutation Importance on Held-Out Test Set")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--include-cultivar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-repeats", type=int, default=15)
    args = parser.parse_args()
    run_permutation_importance(args.data, args.out_dir, args.include_cultivar, args.n_repeats)