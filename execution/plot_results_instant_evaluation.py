import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(script_dir, "results_instant_evalution")
plots_dir = os.path.join(script_dir, "plots_instant_evalution")
os.makedirs(plots_dir, exist_ok=True)

METHOD_ORDER = [
    "Random",
    "Standard_BO",
    "Heteroscedastic_Standard_BO",
    "Homoscedastic_CBO",
    "Heteroscedastic_CBO",
]

STYLE_MAP = {
    "Random":                      {"label": "Random Policy",              "color": "#7f8c8d", "ls": "--", "marker": "x"},
    "Standard_BO":                 {"label": "Standard BO (Homosced.)",    "color": "#2980b9", "ls": "-.", "marker": "s"},
    "Heteroscedastic_Standard_BO": {"label": "Standard BO (Heterosced.)",  "color": "#1abc9c", "ls": "-.", "marker": "^"},
    "Homoscedastic_CBO":           {"label": "Contextual BO (Homosced.)",  "color": "#e67e22", "ls": "-",  "marker": "o"},
    "Heteroscedastic_CBO":         {"label": "Contextual BO (Heterosced.)", "color": "#c0392b", "ls": "-",  "marker": "D"},
}


def load_all_raw_results(liar_strategy="mean", batch_size_B=3):
    pattern = os.path.join(results_dir, f"Offline_Scaling_Raw_CL_{liar_strategy}_B{batch_size_B}_*.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def plot_mean_ci95_side_by_side(df_raw):
    # Reset Matplotlib to clean defaults (including font sizes)
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })

    available_methods = [m for m in METHOD_ORDER if m in df_raw["Method"].unique()]

    # Auto-detect unit column ("Context_ID" in new runs, "Seed" in legacy runs)
    unit_col = "Context_ID" if "Context_ID" in df_raw.columns else "Seed"
    unit_label = "Contexts" if unit_col == "Context_ID" else "Seeds"
    n_units = df_raw[unit_col].nunique()

    B = int(df_raw["Batch_Size"].iloc[0])
    liar = str(df_raw["Liar_Strategy"].iloc[0])

    metrics = [
        ("Lowest_Simple_Regret", "Best-in-Batch Simple Regret"),
        ("Batch_Avg_Simple_Regret", "Batch-Average Simple Regret"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, constrained_layout=True)

    for ax, (metric_col, metric_title) in zip(axes, metrics):
        grouped = df_raw.groupby(["Method", "Train_Size_N"])[metric_col]
        stats = grouped.agg(mean="mean", sd="std", count="count").reset_index()
        stats["ci95"] = 1.96 * (stats["sd"] / np.sqrt(stats["count"]))

        for m in available_methods:
            sub = stats[stats["Method"] == m].sort_values("Train_Size_N")
            st = STYLE_MAP[m]
            ax.plot(
                sub["Train_Size_N"], sub["mean"],
                label=st["label"], color=st["color"], linestyle=st["ls"],
                marker=st["marker"], markersize=5.5, linewidth=2.0
            )
            ax.fill_between(
                sub["Train_Size_N"],
                np.maximum(0.0, sub["mean"] - sub["ci95"]),
                sub["mean"] + sub["ci95"],
                color=st["color"], alpha=0.15
            )

        ax.set_title(metric_title, fontweight="bold")
        ax.set_xlabel("Historical Training Observations (N)")
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Simple Regret (ton/ha)")

    # Single shared legend centered at the bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="outside lower center",
        ncol=len(available_methods),
        frameon=True, facecolor="white", framealpha=0.9
    )

    fig.suptitle(
        f"Simple Regret vs. Historical Size N (Mean ± 95% CI | B={B}, CL-{liar}, {n_units} {unit_label})",
        fontweight="bold"
    )

    out_path = os.path.join(plots_dir, f"Simple_Regret_Mean_CI95_SideBySide_CL_{liar}_B{B}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Offline Sample-Size Scaling Results (Mean ± 95% CI)")
    parser.add_argument("--batch", type=int, default=3, help="Batch size B used in benchmark run (default: 3)")
    parser.add_argument("--liar", type=str, default="max", choices=["mean", "max", "min"], help="Liar strategy (default: mean)")
    args = parser.parse_args()

    df_all = load_all_raw_results(liar_strategy=args.liar, batch_size_B=args.batch)
    out_file = plot_mean_ci95_side_by_side(df_all)
    print(f"Saved plot to: {out_file}")