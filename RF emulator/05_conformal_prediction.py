import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def rf_pred_with_tree_std(rf_model, X_df):
    X_np = X_df.to_numpy()
    tree_preds = np.column_stack([t.predict(X_np) for t in rf_model.estimators_])
    return np.mean(tree_preds, axis=1), np.std(tree_preds, axis=1)


def run_conformal_prediction(data_path: str, out_dir: str, include_cultivar: bool, alpha: float):
    results_dir, plots_dir = ensure_dirs(out_dir)
    conf_res_dir = os.path.join(results_dir, "conformal")
    conf_plot_dir = os.path.join(plots_dir, "conformal")
    os.makedirs(conf_res_dir, exist_ok=True)
    os.makedirs(conf_plot_dir, exist_ok=True)
    suffix = get_suffix(include_cultivar)

    _, X, y = load_dataset(data_path, include_cultivar=include_cultivar)
    splits = get_train_cal_test_split(X, y, random_state=42)

    X_tr, y_tr = splits["X_tr"], splits["y_tr"]
    X_cal, y_cal = splits["X_cal"], splits["y_cal"]
    X_te, y_te = splits["X_te"], splits["y_te"]

    best_params = load_best_rf_params(results_dir, include_cultivar=include_cultivar)
    rf_eval = build_rf_model(best_params, oob_score=False, random_state=42, n_jobs=-1)
    rf_eval.fit(X_tr, y_tr)

    pred_cal, std_cal = rf_pred_with_tree_std(rf_eval, X_cal)
    pred_te, std_te = rf_pred_with_tree_std(rf_eval, X_te)

    n_cal = len(y_cal)
    k_idx = min(max(int(np.ceil((n_cal + 1) * (1.0 - alpha))) - 1, 0), n_cal - 1)

    # 1) Standard Split Conformal (clipped >= 0)
    scores_std = np.abs(y_cal - pred_cal)
    q_std = float(np.sort(scores_std)[k_idx])
    lo_std = np.maximum(0.0, pred_te - q_std)
    hi_std = pred_te + q_std
    cov_std = float(np.mean((y_te >= lo_std) & (y_te <= hi_std)))
    width_std = hi_std - lo_std

    # 2) Adaptive Split Conformal (clipped >= 0)
    eps_std = 1e-3
    scores_adap = np.abs(y_cal - pred_cal) / (std_cal + eps_std)
    q_adap = float(np.sort(scores_adap)[k_idx])
    half_width_adap = q_adap * (std_te + eps_std)
    lo_adap = np.maximum(0.0, pred_te - half_width_adap)
    hi_adap = pred_te + half_width_adap
    cov_adap = float(np.mean((y_te >= lo_adap) & (y_te <= hi_adap)))
    width_adap = hi_adap - lo_adap

    te_r2 = float(r2_score(y_te, pred_te))
    te_rmse = float(np.sqrt(mean_squared_error(y_te, pred_te)))
    te_mae = float(mean_absolute_error(y_te, pred_te))
    cov_pct = int(round((1.0 - alpha) * 100))

    print(f"Split sizes -> Train: {len(X_tr)} | Cal: {len(X_cal)} | Held-out Test: {len(X_te)}")
    print(f"Held-out Test Metrics -> R^2: {te_r2:.4f} | RMSE: {te_rmse:.3f} | MAE: {te_mae:.3f} ton/ha")
    print(f"Standard {cov_pct}% Conformal -> Quantile: {q_std:.3f} | Coverage: {cov_std*100:.2f}% | Mean Width: {np.mean(width_std):.3f} ton/ha")
    print(f"Adaptive {cov_pct}% Conformal -> Coverage: {cov_adap*100:.2f}% | Mean Width: {np.mean(width_adap):.3f} | Median Width: {np.median(width_adap):.3f} ton/ha")

    conf_df = pd.DataFrame({
        "test_row_index": splits["idx_te"],
        "y_true": y_te,
        "y_pred": pred_te,
        "rf_tree_std": std_te,
        f"std_lower_{cov_pct}": lo_std,
        f"std_upper_{cov_pct}": hi_std,
        "std_width": width_std,
        "std_covered": (y_te >= lo_std) & (y_te <= hi_std),
        f"adap_lower_{cov_pct}": lo_adap,
        f"adap_upper_{cov_pct}": hi_adap,
        "adap_width": width_adap,
        "adap_covered": (y_te >= lo_adap) & (y_te <= hi_adap),
    })
    conf_csv = os.path.join(conf_res_dir, f"RF_Conformal_{cov_pct}_Test_Predictions{suffix}.csv")
    conf_df.to_csv(conf_csv, index=False)

    with open(os.path.join(conf_res_dir, f"RF_Conformal_{cov_pct}_Summary{suffix}.json"), "w") as f:
        json.dump({
            "alpha": alpha,
            "target_coverage": 1.0 - alpha,
            "n_train": int(len(X_tr)),
            "n_cal": int(len(X_cal)),
            "n_test": int(len(X_te)),
            "test_r2": te_r2,
            "test_rmse": te_rmse,
            "test_mae": te_mae,
            "q_standard": q_std,
            "std_coverage": cov_std,
            "std_mean_width": float(np.mean(width_std)),
            "q_adaptive": q_adap,
            "adap_coverage": cov_adap,
            "adap_mean_width": float(np.mean(width_adap)),
            "adap_median_width": float(np.median(width_adap)),
        }, f, indent=4)

    # Reliability diagnostic plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    yerr_adap = np.vstack([np.maximum(0.0, pred_te - lo_adap), np.maximum(0.0, hi_adap - pred_te)])
    covered_mask = conf_df["adap_covered"].values

    axes[0].errorbar(
        pred_te[covered_mask], y_te[covered_mask], yerr=yerr_adap[:, covered_mask],
        fmt="o", markersize=3.5, color="#1f77b4", ecolor="#1f77b4", elinewidth=0.7, alpha=0.35,
        label=f"Covered ({cov_adap*100:.1f}%)"
    )
    axes[0].errorbar(
        pred_te[~covered_mask], y_te[~covered_mask], yerr=yerr_adap[:, ~covered_mask],
        fmt="o", markersize=4.5, color="#d62728", ecolor="#d62728", elinewidth=1.0, alpha=0.75,
        label=f"Uncovered ({(1-cov_adap)*100:.1f}%)"
    )
    lims = [0.0, max(y_te.max(), pred_te.max())]
    axes[0].plot(lims, lims, "k--", linewidth=1.3)
    axes[0].set_xlabel("RF Predicted Grain Yield (ton/ha)")
    axes[0].set_ylabel("Observed Grain Yield (ton/ha)")
    axes[0].set_title(f"Held-Out Test: Observed vs Predicted\n(Test R² = {te_r2:.3f}, RMSE = {te_rmse:.3f} ton/ha)", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    order = np.argsort(pred_te)
    x_ord = np.arange(len(order))
    axes[1].fill_between(
        x_ord, lo_adap[order], hi_adap[order],
        color="#2ca02c", alpha=0.22, label=f"Adaptive {cov_pct}% PI (mean width {np.mean(width_adap):.2f})"
    )
    axes[1].plot(x_ord, lo_std[order], color="#ff7f0e", linestyle="--", linewidth=1.0, alpha=0.8,
                 label=f"Standard {cov_pct}% PI (mean width {np.mean(width_std):.2f})")
    axes[1].plot(x_ord, hi_std[order], color="#ff7f0e", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[1].scatter(x_ord, y_te[order], s=8, color="black", alpha=0.4, label="Observed Test Grain Yield")
    axes[1].plot(x_ord, pred_te[order], color="#1f77b4", linewidth=1.8, label="RF Prediction")
    axes[1].set_xlabel("Test Samples (sorted by RF prediction)")
    axes[1].set_ylabel("Grain Yield Yield (ton/ha)")
    axes[1].set_title(f"{cov_pct}% Split Conformal Bands (Clipped ≥ 0)", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    conf_plot = os.path.join(conf_plot_dir, f"RF_Conformal_{cov_pct}_Reliability{suffix}.png")
    fig.savefig(conf_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved conformal CSV  -> {conf_csv}")
    print(f"Saved conformal plot -> {conf_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute & Plot Split Conformal Prediction Intervals")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--include-cultivar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()
    run_conformal_prediction(args.data, args.out_dir, args.include_cultivar, args.alpha)