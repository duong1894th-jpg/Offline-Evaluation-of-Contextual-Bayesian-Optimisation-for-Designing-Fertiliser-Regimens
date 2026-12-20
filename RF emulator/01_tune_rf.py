import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, ParameterSampler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from rf_utils import (
    DEFAULT_DATA_PATH,
    ensure_dirs,
    get_suffix,
    load_dataset,
    build_rf_model,
)


def tune_rf(data_path: str, out_dir: str, include_cultivar: bool):
    results_dir, plots_dir = ensure_dirs(out_dir)
    suffix = get_suffix(include_cultivar)

    clean_df, X, y = load_dataset(data_path, include_cultivar=include_cultivar)
    print(f"Loaded {len(clean_df)} observations | d = {X.shape[1]} features | Cultivar = {include_cultivar}")

    param_10_choices = {
        "n_estimators": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        "max_depth": [6, 8, 10, 12, 15, 18, 22, 26, 30, None],
        "max_features": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, "sqrt", "log2"],
        "min_samples_split": [2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
        "min_samples_leaf": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "criterion": ["squared_error", "friedman_mse"],
    }

    sampler = ParameterSampler(param_10_choices, n_iter=150, random_state=42)
    sample_configs = list(sampler)

    anchors = []
    for ne in param_10_choices["n_estimators"]:
        anchors.append({"n_estimators": ne, "max_depth": 15, "max_features": 0.6, "min_samples_split": 4, "min_samples_leaf": 1, "criterion": "friedman_mse"})
    for md in param_10_choices["max_depth"]:
        anchors.append({"n_estimators": 500, "max_depth": md, "max_features": 0.6, "min_samples_split": 4, "min_samples_leaf": 1, "criterion": "friedman_mse"})
    for mf in param_10_choices["max_features"]:
        anchors.append({"n_estimators": 500, "max_depth": 15, "max_features": mf, "min_samples_split": 4, "min_samples_leaf": 1, "criterion": "friedman_mse"})
    for mss in param_10_choices["min_samples_split"]:
        anchors.append({"n_estimators": 500, "max_depth": 15, "max_features": 0.6, "min_samples_split": mss, "min_samples_leaf": 1, "criterion": "friedman_mse"})
    for msl in param_10_choices["min_samples_leaf"]:
        anchors.append({"n_estimators": 500, "max_depth": 15, "max_features": 0.6, "min_samples_split": 4, "min_samples_leaf": msl, "criterion": "friedman_mse"})

    all_configs_dict = {}
    for cfg in anchors + sample_configs:
        key = (cfg["n_estimators"], str(cfg["max_depth"]), str(cfg["max_features"]), cfg["min_samples_split"], cfg["min_samples_leaf"], cfg["criterion"])
        if key not in all_configs_dict:
            all_configs_dict[key] = cfg

    eval_configs = list(all_configs_dict.values())
    print(f"Evaluating {len(eval_configs)} unique hyperparameter configurations (5-fold CV + OOB)...")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    tuning_records = []
    start_t = time.time()

    for idx, params in enumerate(eval_configs, 1):
        # 5-Fold Cross-Validation
        rf_cv = build_rf_model(params, oob_score=False, random_state=42, n_jobs=-1)
        fold_rmses, fold_r2s, fold_maes = [], [], []

        for tr_idx, val_idx in cv.split(X, y):
            rf_cv.fit(X.iloc[tr_idx], y[tr_idx])
            preds = rf_cv.predict(X.iloc[val_idx])
            fold_rmses.append(np.sqrt(mean_squared_error(y[val_idx], preds)))
            fold_r2s.append(r2_score(y[val_idx], preds))
            fold_maes.append(mean_absolute_error(y[val_idx], preds))

        # Full-data OOB Evaluation
        rf_oob = build_rf_model(params, oob_score=True, random_state=42, n_jobs=-1)
        rf_oob.fit(X, y)
        oob_preds = rf_oob.oob_prediction_
        valid_oob = ~np.isnan(oob_preds)
        oob_rmse = float(np.sqrt(mean_squared_error(y[valid_oob], oob_preds[valid_oob])))
        oob_mae = float(mean_absolute_error(y[valid_oob], oob_preds[valid_oob]))
        oob_r2 = float(rf_oob.oob_score_)

        tuning_records.append({
            "Config_ID": idx,
            "n_estimators": params["n_estimators"],
            "max_depth": str(params["max_depth"]),
            "max_features": str(params["max_features"]),
            "min_samples_split": params["min_samples_split"],
            "min_samples_leaf": params["min_samples_leaf"],
            "criterion": params["criterion"],
            "CV_RMSE_mean": float(np.mean(fold_rmses)),
            "CV_RMSE_std": float(np.std(fold_rmses)),
            "CV_R2_mean": float(np.mean(fold_r2s)),
            "CV_R2_std": float(np.std(fold_r2s)),
            "CV_MAE_mean": float(np.mean(fold_maes)),
            "OOB_RMSE": oob_rmse,
            "OOB_MAE": oob_mae,
            "OOB_R2": oob_r2,
        })

        if idx % 20 == 0 or idx == len(eval_configs):
            print(
                f"[{idx:03d}/{len(eval_configs)}] CV RMSE: {tuning_records[-1]['CV_RMSE_mean']:.4f} | "
                f"OOB RMSE: {oob_rmse:.4f} | OOB MAE: {oob_mae:.4f} ton/ha",
                flush=True,
            )

    df_tuning = pd.DataFrame(tuning_records).sort_values("CV_RMSE_mean", ascending=True).reset_index(drop=True)
    tuning_csv_path = os.path.join(results_dir, f"RF_Tuning_Results_CV_RMSE{suffix}.csv")
    df_tuning.to_csv(tuning_csv_path, index=False)

    best_cfg = df_tuning.iloc[0]
    best_params = {
        "n_estimators": int(best_cfg["n_estimators"]),
        "max_depth": None if best_cfg["max_depth"] == "None" else int(best_cfg["max_depth"]),
        "max_features": best_cfg["max_features"] if best_cfg["max_features"] in ["sqrt", "log2"] else float(best_cfg["max_features"]),
        "min_samples_split": int(best_cfg["min_samples_split"]),
        "min_samples_leaf": int(best_cfg["min_samples_leaf"]),
        "criterion": str(best_cfg["criterion"]),
        "CV_RMSE_mean": float(best_cfg["CV_RMSE_mean"]),
        "CV_RMSE_std": float(best_cfg["CV_RMSE_std"]),
        "CV_R2_mean": float(best_cfg["CV_R2_mean"]),
        "CV_R2_std": float(best_cfg["CV_R2_std"]),
        "CV_MAE_mean": float(best_cfg["CV_MAE_mean"]),
        "OOB_RMSE": float(best_cfg["OOB_RMSE"]),
        "OOB_MAE": float(best_cfg["OOB_MAE"]),
        "OOB_R2": float(best_cfg["OOB_R2"]),
        "Config_ID": int(best_cfg["Config_ID"]),
    }

    best_params_path = os.path.join(results_dir, f"RF_Best_Params{suffix}.json")
    with open(best_params_path, "w") as f:
        json.dump(best_params, f, indent=4)

    print(f"\nTuning finished in {time.time() - start_t:.2f}s")
    print(f"Best Config (by CV RMSE): {best_params}")
    print(f"Saved results -> {tuning_csv_path}")
    print(f"Saved best params -> {best_params_path}")

    # Plot 6-panel hyperparameter sensitivity (CV RMSE + Mean OOB RMSE)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), dpi=300)

    def draw_param_panel(ax, param_name, title, xlabel):
        choices = param_10_choices[param_name]
        cv_data, oob_means, labels = [], [], []
        for c in choices:
            str_c = str(c)
            sub = df_tuning[df_tuning[param_name].astype(str) == str_c]
            cv_data.append(sub["CV_RMSE_mean"].values)
            oob_means.append(sub["OOB_RMSE"].mean() if len(sub) > 0 else np.nan)
            labels.append(str_c)

        ax.boxplot(
            cv_data, patch_artist=True, tick_labels=labels,
            boxprops=dict(facecolor="#4a90e2", alpha=0.60, color="#1f497d"),
            medianprops=dict(color="#d9534f", linewidth=2),
            whiskerprops=dict(color="#1f497d", linewidth=1.2),
            capprops=dict(color="#1f497d", linewidth=1.2),
        )
        cv_means = [np.mean(d) if len(d) > 0 else np.nan for d in cv_data]
        vx = [i + 1 for i, m in enumerate(cv_means) if not np.isnan(m)]
        vy_cv = [m for m in cv_means if not np.isnan(m)]
        vy_oob = [oob_means[i - 1] for i in vx]

        ax.plot(vx, vy_cv, "o--", color="#1f497d", lw=1.8, markersize=5.5, label="Mean CV RMSE")
        ax.plot(vx, vy_oob, "s:", color="#ff7f0e", lw=1.8, markersize=5.0, label="Mean OOB RMSE")

        best_val = str(best_cfg[param_name])
        if best_val in labels:
            b_idx = labels.index(best_val) + 1
            ax.scatter([b_idx], [best_cfg["CV_RMSE_mean"]], color="#2ca02c", marker="*", s=250, zorder=6,
                       label=f"Best CV: {best_val} ({best_cfg['CV_RMSE_mean']:.3f})")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold")
        ax.set_ylabel("RMSE (ton/ha)", fontsize=10, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.0)
        ax.grid(True, linestyle=":", alpha=0.6)

    draw_param_panel(axes[0, 0], "n_estimators", "A. Number of Estimators (100 to 1000)", "n_estimators")
    draw_param_panel(axes[0, 1], "max_depth", "B. Maximum Tree Depth (6 to None)", "max_depth")
    draw_param_panel(axes[1, 0], "max_features", "C. Feature Subsampling Ratio", "max_features")
    draw_param_panel(axes[1, 1], "min_samples_split", "D. Minimum Samples to Split", "min_samples_split")
    draw_param_panel(axes[2, 0], "min_samples_leaf", "E. Minimum Samples at Leaf", "min_samples_leaf")

    ax_crit = axes[2, 1]
    crit_cv_f = df_tuning[df_tuning["criterion"] == "friedman_mse"]["CV_RMSE_mean"].values
    crit_cv_s = df_tuning[df_tuning["criterion"] == "squared_error"]["CV_RMSE_mean"].values
    crit_oob_f = df_tuning[df_tuning["criterion"] == "friedman_mse"]["OOB_RMSE"].values
    crit_oob_s = df_tuning[df_tuning["criterion"] == "squared_error"]["OOB_RMSE"].values

    ax_crit.boxplot(
        [crit_cv_f, crit_oob_f, crit_cv_s, crit_oob_s],
        patch_artist=True,
        tick_labels=["friedman\n(CV)", "friedman\n(OOB)", "squared_err\n(CV)", "squared_err\n(OOB)"],
        boxprops=dict(facecolor="#ffbb78", alpha=0.65, color="#d62728"),
        medianprops=dict(color="#d62728", linewidth=2),
    )
    best_x = 1 if best_cfg["criterion"] == "friedman_mse" else 3
    ax_crit.scatter([best_x], [best_cfg["CV_RMSE_mean"]],
                    color="#2ca02c", marker="*", s=250, zorder=6, label=f"Best CV: {best_cfg['criterion']}")
    ax_crit.set_title("F. Splitting Criterion (CV vs. OOB RMSE)", fontsize=11.5, fontweight="bold")
    ax_crit.set_xlabel("Criterion & Validation Type", fontsize=10, fontweight="bold")
    ax_crit.set_ylabel("RMSE (ton/ha)", fontsize=10, fontweight="bold")
    ax_crit.legend(loc="upper right", fontsize=9)
    ax_crit.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        f"Hyperparameter Sensitivity: CV RMSE vs. OOB RMSE (Cultivar={include_cultivar}, N={len(clean_df)}, d={X.shape[1]})",
        fontsize=13.5, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    sens_plot_path = os.path.join(plots_dir, f"RF_Hyperparameter_Sensitivity{suffix}.png")
    fig.savefig(sens_plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sensitivity plot -> {sens_plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune Random Forest Hyperparameters via 5-Fold CV & OOB")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--include-cultivar", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    tune_rf(args.data, args.out_dir, args.include_cultivar)