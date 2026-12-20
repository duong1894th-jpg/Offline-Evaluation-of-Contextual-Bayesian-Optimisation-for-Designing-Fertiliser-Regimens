import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import partial_dependence
from sklearn.metrics import r2_score, mean_squared_error

from rf_utils import (
    DEFAULT_DATA_PATH,
    ACTION_NAMES,
    CONTEXT_NAMES,
    ensure_dirs,
    get_suffix,
    load_dataset,
    load_best_rf_params,
    build_rf_model,
)

FEATURE_LABELS = {
    # Fertilizer Actions
    "n_amount": ("Nitrogen Amount", "kg/ha"),
    "p_amount": ("Phosphorus Amount", "kg/ha"),
    "k_amount": ("Potassium Amount", "kg/ha"),
    "mg_amount": ("Magnesium Amount", "kg/ha"),
    "na_amount": ("Sodium Amount", "kg/ha"),
    # Soil Properties
    "tot_N_pct": ("Total Nitrogen", "%"),
    "total_C_pct": ("Total Carbon", "%"),
    "CaCO3_pct": ("Calcium Carbonate", "%"),
    "pH": ("Soil pH", ""),
    "olsen_P_mg_kg": ("Olsen Phosphorus", "mg/kg"),
    "exch_K_mg_kg": ("Exchangeable Potassium", "mg/kg"),
    "exch_Mg_mg_kg": ("Exchangeable Magnesium", "mg/kg"),
    "exch_Na_mg_kg": ("Exchangeable Sodium", "mg/kg"),
    "bulk_density_g_cm3": ("Bulk Density", "g/cm³"),
    # Weather Conditions
    "sun_hour_oct1_nov1": ("Sunshine Duration (October–November)", "hours"),
    "sun_hour_dec1_mar2": ("Sunshine Duration (December–March)", "hours"),
    "sun_hour_apr2_jun2": ("Sunshine Duration (April–June)", "hours"),
    "sun_hour_jul_2": ("Sunshine Duration (July)", "hours"),
    "rainfall_oct1_nov1": ("Rainfall (October–November)", "mm"),
    "rainfall_dec1_mar2": ("Rainfall (December–March)", "mm"),
    "rainfall_apr2_jun2": ("Rainfall (April–June)", "mm"),
    "rainfall_jul_2": ("Rainfall (July)", "mm"),
    "temperature_oct1_nov1": ("Temperature (October–November)", "°C"),
    "temperature_dec1_mar2": ("Temperature (December–March)", "°C"),
    "temperature_apr2_jun2": ("Temperature (April–June)", "°C"),
    "temperature_jul_2": ("Temperature (July)", "°C"),
}


def format_feature_label(feat, include_unit=True, multiline=False):
    if feat in FEATURE_LABELS:
        name, unit = FEATURE_LABELS[feat]
    elif feat.startswith("cultivar_"):
        name, unit = f"Cultivar: {feat[len('cultivar_'):]}", ""
    else:
        name, unit = feat.replace("_", " ").title(), ""

    label = f"{name} ({unit})" if (include_unit and unit) else name
    if multiline and len(label) > 25 and " (" in label:
        idx = label.find(" (")
        if len(label) - idx <= 28:
            label = label[:idx] + "\n" + label[idx + 1:]
        else:
            last_idx = label.rfind(" (")
            label = label[:last_idx] + "\n" + label[last_idx + 1:]
    return label


def compute_1d_pdp(rf_sim, X_bg, feature_names, action_names, grid_res=40):
    importances = dict(zip(feature_names, rf_sim.feature_importances_))
    pdp_results, summary_rows, curve_rows = {}, [], []

    for feat in feature_names:
        res = partial_dependence(
            rf_sim, X_bg, features=[feat], kind="both",
            grid_resolution=grid_res, percentiles=(0.0, 1.0)
        )
        grid = res["grid_values"][0] if "grid_values" in res else res["values"][0]
        avg = res["average"][0]
        ice = res["individual"][0]

        ice_std = np.std(ice, axis=0)
        ice_p10 = np.percentile(ice, 10, axis=0)
        ice_p90 = np.percentile(ice, 90, axis=0)

        pdp_results[feat] = {"grid": grid, "avg": avg, "ice": ice, "ice_std": ice_std, "ice_p10": ice_p10, "ice_p90": ice_p90}

        min_idx, max_idx = int(np.argmin(avg)), int(np.argmax(avg))
        summary_rows.append({
            "Feature": feat,
            "Group": "Action" if feat in action_names else "Context",
            "RF_Importance": importances[feat],
            "PDP_Min_Yield": float(avg[min_idx]),
            "PDP_Max_Yield": float(avg[max_idx]),
            "PDP_Effect_Range": float(avg[max_idx] - avg[min_idx]),
            "PDP_Std": float(np.std(avg)),
            "Feat_At_Min_PDP": float(grid[min_idx]),
            "Feat_At_Max_PDP": float(grid[max_idx]),
        })

        for g_val, m_val, s_val, p10_val, p90_val in zip(grid, avg, ice_std, ice_p10, ice_p90):
            curve_rows.append({
                "Feature": feat,
                "Group": "Action" if feat in action_names else "Context",
                "Grid_Value": float(g_val),
                "PDP_Mean_Yield": float(m_val),
                "ICE_Std": float(s_val),
                "ICE_P10": float(p10_val),
                "ICE_P90": float(p90_val),
            })

    summary_df = pd.DataFrame(summary_rows).sort_values("PDP_Effect_Range", ascending=False).reset_index(drop=True)
    curves_df = pd.DataFrame(curve_rows)
    return pdp_results, summary_df, curves_df


def plot_1d_panel(ax, X_obs, feat, res, color, title_prefix="", n_ice_lines=60, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)

    grid, avg, ice, p10, p90 = res["grid"], res["avg"], res["ice"], res["ice_p10"], res["ice_p90"]
    n_plot = min(n_ice_lines, ice.shape[0])
    for idx in rng.choice(ice.shape[0], size=n_plot, replace=False):
        ax.plot(grid, ice[idx], color=color, alpha=0.06, linewidth=0.7)

    ax.fill_between(grid, p10, p90, color=color, alpha=0.18, label="10–90% ICE band")
    ax.plot(grid, avg, color=color, linewidth=2.4, label="Mean PDP")

    obs_vals = X_obs[feat].values
    if len(obs_vals) > 500:
        obs_vals = rng.choice(obs_vals, size=500, replace=False)
    y_min, y_max = ax.get_ylim()
    ax.plot(obs_vals, np.full_like(obs_vals, y_min + 0.02 * (y_max - y_min)), "|", color="black", alpha=0.25, markersize=5)

    title_name = format_feature_label(feat, include_unit=False, multiline=True)
    axis_label = format_feature_label(feat, include_unit=True, multiline=True)
    ax.set_title(f"{title_prefix}{title_name}\n(Δŷ = {np.max(avg) - np.min(avg):.2f} ton/ha)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel(axis_label, fontsize=8.5)
    ax.set_ylabel("Predicted Grain Yield (ton/ha)", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)


def plot_1d_actions(X_obs, action_names, pdp_results, out_path):
    fig, axes = plt.subplots(1, len(action_names), figsize=(max(16, 3.0 * len(action_names)), 4.6), sharey=True)
    if len(action_names) == 1:
        axes = [axes]
    rng = np.random.default_rng(42)
    for ax, feat in zip(axes, action_names):
        plot_1d_panel(ax, X_obs, feat, pdp_results[feat], color="#1f77b4", rng=rng)
    axes[0].legend(loc="lower center", fontsize=8)
    fig.suptitle("RF Emulator 1D Partial Dependence: Fertilizer Actions", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_1d_contexts(X_obs, context_names, summary_df, pdp_results, out_path):
    imp_map = dict(zip(summary_df["Feature"], summary_df["RF_Importance"]))
    sorted_contexts = sorted(context_names, key=lambda c: imp_map[c], reverse=True)

    n_cols = 4
    n_rows = int(np.ceil(len(sorted_contexts) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 3.6 * n_rows), sharey=True)
    axes = axes.ravel()

    rng = np.random.default_rng(123)
    for i, feat in enumerate(sorted_contexts):
        plot_1d_panel(axes[i], X_obs, feat, pdp_results[feat], color="#2ca02c",
                      title_prefix=f"[{imp_map[feat]*100:.1f}% imp] ", rng=rng)
    for j in range(len(sorted_contexts), len(axes)):
        axes[j].axis("off")

    axes[0].legend(loc="lower center", fontsize=8)
    fig.suptitle("RF Emulator 1D Partial Dependence: Context Variables (Sorted by RF Importance)",
                 fontsize=14, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_2d_pairs(rf_sim, X_bg, pairs, out_path, suptitle, grid_res_2d=20, n_cols=3, figsize=None):
    n_plots = len(pairs)
    n_rows = int(np.ceil(n_plots / n_cols))

    if figsize is None:
        # Default to A4 portrait (inches: 8.27 x 11.69) when multi-row
        figsize = (8.27, 11.69) if n_rows > 1 else (5.4 * n_plots, 5.0)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize,
        constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    # Compute all 2D PDPs first to get the global shared color scale [vmin, vmax]
    pdp_list, vmin, vmax = [], float("inf"), float("-inf")
    for f1, f2 in pairs:
        res = partial_dependence(
            rf_sim, X_bg, features=[f1, f2], kind="average",
            grid_resolution=grid_res_2d, percentiles=(0.0, 1.0)
        )
        grids = res["grid_values"] if "grid_values" in res else res["values"]
        g1, g2 = grids[0], grids[1]
        Z = res["average"][0]
        pdp_list.append((f1, f2, g1, g2, Z))
        vmin = min(vmin, float(np.min(Z)))
        vmax = max(vmax, float(np.max(Z)))

    levels = np.linspace(vmin, vmax, 18) if vmax > vmin else 10
    last_cf = None

    for idx, (f1, f2, g1, g2, Z) in enumerate(pdp_list):
        ax = axes_flat[idx]
        if len(g1) >= 2 and len(g2) >= 2:
            G1, G2 = np.meshgrid(g1, g2, indexing="ij")
            last_cf = ax.contourf(G1, G2, Z, levels=levels, cmap="viridis", vmin=vmin, vmax=vmax)
            cs = ax.contour(G1, G2, Z, levels=8, colors="white", alpha=0.45, linewidths=0.5)
            ax.clabel(cs, inline=True, fontsize=5.5, fmt="%.2f")
        else:
            ax.text(0.5, 0.5, "Insufficient grid variation", ha="center", va="center", transform=ax.transAxes, fontsize=8)

        xlabel = format_feature_label(f1, include_unit=True, multiline=True)
        ylabel = format_feature_label(f2, include_unit=True, multiline=True)
        title_f1 = format_feature_label(f1, include_unit=False, multiline=False)
        title_f2 = format_feature_label(f2, include_unit=False, multiline=False)

        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.set_title(f"{title_f1} ×\n{title_f2}", fontsize=8, fontweight="bold", pad=4)

    # Hide any unused subplots if len(pairs) is not a multiple of n_cols
    for j in range(n_plots, len(axes_flat)):
        axes_flat[j].axis("off")

    if last_cf is not None:
        cbar = fig.colorbar(
            last_cf,
            ax=axes_flat.tolist(),
            location="bottom",
            orientation="horizontal",
            shrink=0.65,
            aspect=35,
            pad=0.02
        )
        cbar.set_label("Predicted Grain Yield (ton/ha)", fontsize=9, fontweight="bold")
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="1D & 2D Partial Dependence Analysis for Broadbalk RF Model")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--include-cultivar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grid-1d", type=int, default=40)
    parser.add_argument("--grid-2d", type=int, default=20)
    parser.add_argument("--bg-samples", type=int, default=None)
    args = parser.parse_args()

    results_dir, plots_dir = ensure_dirs(args.out_dir)
    pdp_res_dir = os.path.join(results_dir, "pdp")
    pdp_plot_dir = os.path.join(plots_dir, "pdp")
    os.makedirs(pdp_res_dir, exist_ok=True)
    os.makedirs(pdp_plot_dir, exist_ok=True)
    suffix = get_suffix(args.include_cultivar)

    clean_df, X_rf, y_rf = load_dataset(args.data, include_cultivar=args.include_cultivar)
    best_params = load_best_rf_params(results_dir, include_cultivar=args.include_cultivar)
    rf_sim = build_rf_model(best_params, oob_score=False, random_state=42, n_jobs=1)
    rf_sim.fit(X_rf, y_rf)
    rf_sim.set_params(n_jobs=-1)

    y_pred = rf_sim.predict(X_rf)
    print(f"Dataset: {len(clean_df)} rows | Train R^2: {r2_score(y_rf, y_pred):.4f} | Train RMSE: {np.sqrt(mean_squared_error(y_rf, y_pred)):.3f} ton/ha")

    X_bg = X_rf.sample(n=args.bg_samples, random_state=42) if (args.bg_samples and args.bg_samples < len(X_rf)) else X_rf
    target_features = ACTION_NAMES + CONTEXT_NAMES

    pdp_results, summary_df, curves_df = compute_1d_pdp(rf_sim, X_bg, target_features, ACTION_NAMES, grid_res=args.grid_1d)
    summary_df.to_csv(os.path.join(pdp_res_dir, f"PDP_1D_Summary{suffix}.csv"), index=False)
    curves_df.to_csv(os.path.join(pdp_res_dir, f"PDP_1D_Curves{suffix}.csv"), index=False)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_1d_actions(X_bg, ACTION_NAMES, pdp_results, os.path.join(pdp_plot_dir, f"PDP_1D_Actions{suffix}.png"))
    plot_1d_contexts(X_bg, CONTEXT_NAMES, summary_df, pdp_results, os.path.join(pdp_plot_dir, f"PDP_1D_Contexts{suffix}.png"))

    top_contexts = (
        summary_df[summary_df["Group"] == "Context"]
        .sort_values("RF_Importance", ascending=False)["Feature"]
        .head(3)
        .tolist()
    )

    # 15 pairs: 5 rows (each fertilizer in ACTION_NAMES) x 3 columns (top 3 contexts)
    fert_ctx_pairs = [(act, ctx) for act in ACTION_NAMES for ctx in top_contexts]

    plot_2d_pairs(
        rf_sim, X_bg, fert_ctx_pairs,
        os.path.join(pdp_plot_dir, f"PDP_2D_AllActions_x_Top3Contexts_A4{suffix}.png"),
        suptitle="RF Emulator 2D Partial Dependence: Fertilizer Actions × Top 3 Context Features",
        grid_res_2d=args.grid_2d,
        n_cols=3,
        figsize=(8.27, 11.69),  # Standard A4 portrait in inches
    )
    print(f"Saved PDP results -> {pdp_res_dir} | plots -> {pdp_plot_dir}")


if __name__ == "__main__":
    main()