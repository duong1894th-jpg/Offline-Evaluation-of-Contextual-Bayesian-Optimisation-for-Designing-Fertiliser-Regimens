import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from rf_utils import (
    DEFAULT_DATA_PATH,
    ensure_dirs,
    get_suffix,
    load_dataset,
    load_best_rf_params,
    build_rf_model,
)


def plot_best_rf(data_path: str, out_dir: str, include_cultivar: bool):
    results_dir, plots_dir = ensure_dirs(out_dir)
    suffix = get_suffix(include_cultivar)

    clean_df, X, y = load_dataset(data_path, include_cultivar=include_cultivar)
    best_params = load_best_rf_params(results_dir, include_cultivar=include_cultivar)

    best_rf = build_rf_model(best_params, oob_score=False, random_state=42, n_jobs=-1)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # 1) 5-Fold OOF metrics
    oof_preds = cross_val_predict(best_rf, X, y, cv=cv, n_jobs=1)
    oof_rmse = float(np.sqrt(mean_squared_error(y, oof_preds)))
    oof_r2 = float(r2_score(y, oof_preds))
    oof_mae = float(mean_absolute_error(y, oof_preds))

    # 2) Full-data fit metrics
    best_rf.fit(X, y)
    train_preds = best_rf.predict(X)
    train_rmse = float(np.sqrt(mean_squared_error(y, train_preds)))
    train_mae = float(mean_absolute_error(y, train_preds))
    train_r2 = float(r2_score(y, train_preds))

    print(f"Best RF (d={X.shape[1]}, Cultivar={include_cultivar}):")
    print(f"  OOF   -> RMSE = {oof_rmse:.4f} | MAE = {oof_mae:.4f} | R^2 = {oof_r2:.4f}")
    print(f"  Train -> RMSE = {train_rmse:.4f} | MAE = {train_mae:.4f} | R^2 = {train_r2:.4f}")

    # Save OOF predictions
    pred_df = pd.DataFrame({
        "Observed_Grain": y,
        "OOF_Predicted": oof_preds,
        "OOF_Residual": y - oof_preds,
        "Cultivar": clean_df["cultivar"],
    })
    pred_df.to_csv(os.path.join(results_dir, f"RF_Predictions_OOF{suffix}.csv"), index=False)

    # Save summary JSON & CSV
    summary = {
        "include_cultivar": include_cultivar,
        "n_observations": int(len(clean_df)),
        "n_features": int(X.shape[1]),
        "optimal_config": best_params,
        "validation_metrics": {
            "oof_rmse": oof_rmse,
            "oof_mae": oof_mae,
            "oof_r2": oof_r2,
            "train_rmse": train_rmse,
            "train_mae": train_mae,
            "train_r2": train_r2,
        },
    }
    with open(os.path.join(results_dir, f"RF_Final_Config_and_RMSE{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=4)

    pd.DataFrame([{
        "Include_Cultivar": include_cultivar,
        "N_Observations": len(clean_df),
        "N_Features": X.shape[1],
        "n_estimators": best_params["n_estimators"],
        "max_depth": best_params["max_depth"],
        "max_features": best_params["max_features"],
        "min_samples_split": best_params["min_samples_split"],
        "min_samples_leaf": best_params["min_samples_leaf"],
        "criterion": best_params["criterion"],
        "OOF_RMSE": oof_rmse,
        "OOF_MAE": oof_mae,
        "OOF_R2": oof_r2,
        "Train_RMSE": train_rmse,
        "Train_MAE": train_mae,
        "Train_R2": train_r2,
    }]).to_csv(os.path.join(results_dir, f"RF_Final_Config_and_RMSE{suffix}.csv"), index=False)

    # 4-Panel Best Model Diagnostic Dashboard
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=300)

    # Panel A: Ranked CV RMSE across configurations
    ax_a = axes[0, 0]
    tuning_csv = os.path.join(results_dir, f"RF_Tuning_Results_CV_RMSE{suffix}.csv")
    if os.path.exists(tuning_csv):
        df_tuning = pd.read_csv(tuning_csv).sort_values("CV_RMSE_mean").reset_index(drop=True)
        ranks = range(1, len(df_tuning) + 1)
        ax_a.plot(ranks, df_tuning["CV_RMSE_mean"], color="#1f77b4", lw=1.6, label="5-Fold CV RMSE")

        best_cv_rmse = df_tuning["CV_RMSE_mean"].iloc[0]
        ax_a.axhline(best_cv_rmse, color="r", linestyle="--", lw=1.3, label=f"Best CV RMSE: {best_cv_rmse:.3f}")
        ax_a.scatter([1], [best_cv_rmse], color="#2ca02c", marker="*", s=220, zorder=5)
        ax_a.legend(loc="upper left", fontsize=9)
    else:
        ax_a.text(0.5, 0.5, "Run 01_tune_rf.py to populate tuning curve", ha="center", va="center", transform=ax_a.transAxes)
    ax_a.set_title("A. Ranked CV RMSE across Configurations", fontsize=11.5, fontweight="bold")
    ax_a.set_xlabel("Ranked Configuration (Sorted by CV RMSE)", fontsize=10, fontweight="bold")
    ax_a.set_ylabel("RMSE (ton/ha)", fontsize=10, fontweight="bold")
    ax_a.grid(True, linestyle=":", alpha=0.6)

    # Panel B: 1:1 Observed vs OOF Predicted
    ax_b = axes[0, 1]
    min_v = min(y.min(), oof_preds.min()) - 0.5
    max_v = max(y.max(), oof_preds.max()) + 0.5
    ax_b.scatter(y, oof_preds, color="#2c7bb6", alpha=0.55, edgecolors="white", s=40, lw=0.5, label=f"OOF (N={len(y)})")
    ax_b.plot([min_v, max_v], [min_v, max_v], "r--", lw=1.8, label="1:1 Line")
    ax_b.set_xlim(min_v, max_v)
    ax_b.set_ylim(min_v, max_v)
    ax_b.text(
        0.04, 0.80,
        f"OOF R²  = {oof_r2:.4f} | RMSE = {oof_rmse:.3f} | MAE = {oof_mae:.3f}\n"
        f"Train R²= {train_r2:.4f} | RMSE = {train_rmse:.3f}",
        transform=ax_b.transAxes, fontsize=8.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax_b.set_title("B. Observed vs. Predicted Yield (5-Fold OOF)", fontsize=11.5, fontweight="bold")
    ax_b.set_xlabel("Observed Grain Yield (ton/ha)", fontsize=10, fontweight="bold")
    ax_b.set_ylabel("Predicted Grain Yield (ton/ha)", fontsize=10, fontweight="bold")
    ax_b.legend(loc="lower right", fontsize=9)
    ax_b.grid(True, linestyle=":", alpha=0.6)

    # Panel C: Residuals vs Fitted
    ax_c = axes[1, 0]
    oof_res = y - oof_preds
    s_oof = np.std(oof_res)
    ax_c.scatter(oof_preds, oof_res, color="#2c7bb6", alpha=0.55, edgecolors="white", s=40, lw=0.5, label="OOF Residuals")
    ax_c.axhline(0, color="r", linestyle="--", lw=1.5)
    ax_c.axhline(2 * s_oof, color="#888888", linestyle=":", lw=1.2, label=r"$\pm 2\sigma_{\mathrm{OOF}}$")
    ax_c.axhline(-2 * s_oof, color="#888888", linestyle=":", lw=1.2)
    ax_c.set_title("C. Residuals vs. Fitted Yield (OOF)", fontsize=11.5, fontweight="bold")
    ax_c.set_xlabel("Fitted Yield (ton/ha)", fontsize=10, fontweight="bold")
    ax_c.set_ylabel("Residual (Observed - Predicted, ton/ha)", fontsize=10, fontweight="bold")
    ax_c.legend(loc="upper right", fontsize=8.5)
    ax_c.grid(True, linestyle=":", alpha=0.6)

    # Panel D: OOF Residual Distribution
    ax_d = axes[1, 1]
    bins = np.linspace(oof_res.min(), oof_res.max(), 32)
    ax_d.hist(oof_res, bins=bins, color="#2c7bb6", edgecolor="white", alpha=0.70,
              label=f"OOF (RMSE={oof_rmse:.3f}, MAE={oof_mae:.3f}, std={s_oof:.3f})")
    ax_d.axvline(0, color="r", linestyle="--", lw=1.5)
    ax_d.set_title("D. OOF Residual Distribution", fontsize=11.5, fontweight="bold")
    ax_d.set_xlabel("Residual (ton/ha)", fontsize=10, fontweight="bold")
    ax_d.set_ylabel("Count", fontsize=10, fontweight="bold")
    ax_d.legend(loc="upper right", fontsize=8.5)
    ax_d.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(f"Best Random Forest Diagnostics (Cultivar={include_cultivar}, N={len(y)}, d={X.shape[1]})",
                 fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    dash_path = os.path.join(plots_dir, f"RF_Best_Model_Dashboard{suffix}.png")
    fig.savefig(dash_path, bbox_inches="tight")
    plt.close(fig)

    # Standalone Observed vs Predicted (OOF metrics)
    fig_ovp, ax_ovp = plt.subplots(figsize=(8.8, 7.6), dpi=300)
    ax_ovp.scatter(y, oof_preds, color="#1f77b4", alpha=0.60, edgecolors="white", s=52, lw=0.7,
                   label=f"5-Fold OOF Predictions (N={len(y)})")
    ax_ovp.plot([min_v, max_v], [min_v, max_v], "r--", lw=2, label="1:1 Perfect Agreement")
    ax_ovp.set_xlim(min_v, max_v)
    ax_ovp.set_ylim(min_v, max_v)
    ax_ovp.text(
        0.04, 0.80,
        f"OOF  : R²={oof_r2:.4f} | RMSE={oof_rmse:.3f} | MAE={oof_mae:.3f}\n"
        f"Train: R²={train_r2:.4f} | RMSE={train_rmse:.3f} | MAE={train_mae:.3f}",
        transform=ax_ovp.transAxes, fontsize=9.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="#f8f9fa", ec="#b0bec5", alpha=0.95),
    )
    ax_ovp.set_title(f"Observed vs. Predicted Grain Yield: 5-Fold OOF (d={X.shape[1]}, Cultivar={include_cultivar})",
                     fontsize=12.5, fontweight="bold", pad=12)
    ax_ovp.set_xlabel("Observed Wheat Grain Yield (ton/ha)", fontsize=11, fontweight="bold")
    ax_ovp.set_ylabel("Predicted Wheat Grain Yield (ton/ha)", fontsize=11, fontweight="bold")
    ax_ovp.legend(loc="lower right", fontsize=9.5)
    ax_ovp.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    ovp_path = os.path.join(plots_dir, f"RF_Observed_vs_Predicted{suffix}.png")
    fig_ovp.savefig(ovp_path, bbox_inches="tight")
    plt.close(fig_ovp)

    print(f"Saved dashboard -> {dash_path}")
    print(f"Saved 1:1 plot  -> {ovp_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit and Plot Best Random Forest Model (with 5-Fold OOF metrics)")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--include-cultivar", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    plot_best_rf(args.data, args.out_dir, args.include_cultivar)