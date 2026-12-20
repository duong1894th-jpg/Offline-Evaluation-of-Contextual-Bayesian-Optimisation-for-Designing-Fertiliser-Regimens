import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_benchmark_plots(liar_strategy="mean", batch_size=1):
    liar_label_map = {
        "mean": "CL-mix (Mean Liar)",
        "max": "CL-max (Max Liar)",
        "min": "CL-min (Min Liar)"
    }
    liar_display = liar_label_map.get(liar_strategy, f"CL-{liar_strategy}")

    print("=" * 75)
    print(f"WHEAT BENCHMARK VISUALIZATION PIPELINE (Constant Liar: {liar_display}, B = {batch_size}, Ton/Ha)")
    print("Layout: Side-by-Side Cumulative (Lowest Left | Avg Right) + 2x2 Per-Model Simple Regret")
    print("=" * 75)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results_sequential_evalution")
    plots_dir = os.path.join(script_dir, "plots_sequential_evalution")
    downloads_dir = "/Users/tranduong/Downloads"
    artifact_dir = "/Users/tranduong/.gemini/antigravity-cli/brain/9f9a32eb-31c7-4561-bf42-6a1f44994ecd"

    os.makedirs(plots_dir, exist_ok=True)
    try:
        os.makedirs(downloads_dir, exist_ok=True)
    except Exception:
        pass
    os.makedirs(artifact_dir, exist_ok=True)

    def safe_save_fig(figure, filename):
        for d in [plots_dir, results_dir, downloads_dir, artifact_dir]:
            try:
                figure.savefig(os.path.join(d, filename), bbox_inches='tight')
            except Exception:
                pass

    # Plot styling configuration
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16

    palette = {
        "Random": "#7f7f7f",
        "Standard_BO": "#1f77b4",
        "Heteroscedastic_Standard_BO": "#ff7f0e",
        "Homoscedastic_CBO": "#2ca02c",
        "Heteroscedastic_CBO": "#d62728"
    }

    labels = {
        "Random": "RP",
        "Standard_BO": "Homoscedastic SBO",
        "Heteroscedastic_Standard_BO": "Heteroscedastic SBO",
        "Homoscedastic_CBO": "Homoscedastic CBO",
        "Heteroscedastic_CBO": "Heteroscedastic CBO"
    }

    line_styles = {
        "Random": ":",
        "Standard_BO": "--",
        "Heteroscedastic_Standard_BO": "-.",
        "Homoscedastic_CBO": "--",
        "Heteroscedastic_CBO": "-"
    }

    methods = [
        "Random",
        "Standard_BO",
        "Heteroscedastic_Standard_BO",
        "Homoscedastic_CBO",
        "Heteroscedastic_CBO"
    ]

    # Load Constant Liar data (natively in ton/ha)
    avg_simple = {}
    lowest_simple = {}
    cum_avg = {}
    cum_lowest = {}

    for m in methods:
        reg_file = os.path.join(results_dir, f"Simulator_Regret_CL_{liar_strategy}_{m}.csv")
        if os.path.exists(reg_file):
            df_reg = pd.read_csv(reg_file)
            avg_simple[m] = df_reg.values
            cum_avg[m] = np.cumsum(df_reg.values, axis=1)

        low_file = os.path.join(results_dir, f"Simulator_Regret_CL_{liar_strategy}_Lowest_{m}.csv")
        if os.path.exists(low_file):
            df_low = pd.read_csv(low_file)
            lowest_simple[m] = df_low.values
            cum_lowest[m] = np.cumsum(df_low.values, axis=1)

    active_methods = [m for m in methods if m in avg_simple or m in lowest_simple]
    if not active_methods:
        print(f"No completed Constant Liar ({liar_strategy}) benchmark data found in {results_dir} yet.")
        return

    first_m = active_methods[0]
    ref_arr = avg_simple[first_m] if first_m in avg_simple else lowest_simple[first_m]
    n_rounds = ref_arr.shape[1]
    rounds = np.arange(1, n_rounds + 1)

    def get_stats(arr):
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        ci95 = 1.96 * std / np.sqrt(arr.shape[0])
        return mean, ci95

    # =========================================================================
    # 1. Side-by-Side Cumulative Regret Plots (Lowest on Left, Average on Right)
    # =========================================================================
    if cum_lowest or cum_avg:
        fig_cum, axes_cum = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

        panels_cum = [
            (axes_cum[0], cum_lowest, "Cumulative Regret (Lowest in Batch)"),
            (axes_cum[1], cum_avg, "Cumulative Regret (Batch Average)"),
        ]

        for ax, data_dict, subtitle in panels_cum:
            for m in methods:
                if m in data_dict:
                    mean, ci = get_stats(data_dict[m])
                    ax.plot(rounds, mean, label=labels[m], color=palette[m], linestyle=line_styles[m], lw=2.2)
                    ax.fill_between(rounds, mean - ci, mean + ci, color=palette[m], alpha=0.15)
            ax.set_title(subtitle, fontsize=14, fontweight='bold', pad=10)
            ax.set_xlabel("Season", fontsize=16, fontweight='bold')
            ax.set_ylabel("R", fontsize=16, fontweight='bold')
            ax.tick_params(axis='both', labelsize=16)
            ax.legend(loc="upper left", frameon=True, fontsize=10)
            ax.grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        cum_filename = f"Wheat_Cumulative_Regret_CL_{liar_strategy}_SideBySide_Batch{batch_size}.png"
        safe_save_fig(fig_cum, cum_filename)
        plt.close(fig_cum)
        print(f"Saved side-by-side cumulative regret plot to: {os.path.join(plots_dir, cum_filename)}")

    # =========================================================================
    # 2. 2x2 Per-Model Regret Plots (4 BO Models, Identical Global Y-Axis)
    # =========================================================================
    bo_methods = [
        "Standard_BO",
        "Heteroscedastic_Standard_BO",
        "Homoscedastic_CBO",
        "Heteroscedastic_CBO"
    ]

    def save_4panel_bo_models(data_dict, ylabel, filename, cumulative=False):
        avail = [m for m in bo_methods if m in data_dict]
        if not avail:
            return

        # Precompute mean & 95% CI, and find global min(lower) / max(upper) across the 4 BO models
        stats = {}
        y_min = float("inf")
        y_max = float("-inf")
        for m in avail:
            arr = np.cumsum(data_dict[m], axis=1) if cumulative else data_dict[m]
            mean, ci = get_stats(arr)
            lower = mean - ci
            upper = mean + ci
            stats[m] = (mean, lower, upper)
            y_min = min(y_min, float(np.nanmin(lower)))
            y_max = max(y_max, float(np.nanmax(upper)))

        y_rng = y_max - y_min
        y_min_pad = y_min - 0.05 * y_rng
        y_max_pad = y_max + 0.05 * y_rng

        f_4, axes_4 = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
        for ax, m in zip(axes_4.ravel(), bo_methods):
            if m in stats:
                mean, lower, upper = stats[m]
                ax.plot(rounds, mean, color=palette[m], linestyle=line_styles.get(m, "-"), lw=2.2, label=labels[m])
                ax.fill_between(rounds, lower, upper, color=palette[m], alpha=0.20, label="95% confidence interval")
            else:
                ax.text(0.5, 0.5, f"No data for {m}", ha="center", va="center", transform=ax.transAxes)

            ax.set_ylim(y_min_pad, y_max_pad)
            ax.set_title(labels[m], fontsize=14, fontweight='bold', pad=8)
            ax.set_xlabel("Season", fontsize=16, fontweight='bold')
            ax.set_ylabel(ylabel, fontsize=16, fontweight='bold')
            ax.tick_params(axis='both', which='both', labelsize=16)
            ax.legend(loc="upper left" if cumulative else "upper right", frameon=True, fontsize=10)
            ax.grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        safe_save_fig(f_4, filename)
        plt.close(f_4)
        print(f"Saved 4-panel BO model plot to: {os.path.join(plots_dir, filename)}")

    if lowest_simple:
        save_4panel_bo_models(
            lowest_simple,
            "r",
            f"Wheat_4BO_Simple_Regret_CL_{liar_strategy}_Lowest_Batch{batch_size}.png",
            cumulative=False
        )
    if avg_simple:
        save_4panel_bo_models(
            avg_simple,
            "r",
            f"Wheat_4BO_Simple_Regret_CL_{liar_strategy}_Avg_Batch{batch_size}.png",
            cumulative=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Constant Liar Wheat Benchmark Results")
    parser.add_argument(
        "--liar", type=str, default="max", choices=["mean", "max", "min"],
        help="Constant Liar strategy used in the benchmark run: mean, max (default), or min"
    )
    parser.add_argument(
        "--batch", type=int, default=3,
        help="Fixed batch size B used in the benchmark run (default: 3)"
    )
    args = parser.parse_args()
    generate_benchmark_plots(liar_strategy=args.liar, batch_size=args.batch)