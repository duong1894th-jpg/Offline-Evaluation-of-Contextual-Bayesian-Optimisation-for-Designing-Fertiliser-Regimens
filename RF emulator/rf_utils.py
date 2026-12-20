import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = "/Users/tranduong/Machine Learning/consolidated.csv"

ACTION_NAMES = [
    "n_amount",
    "p_amount",
    "k_amount",
    "mg_amount",
    "na_amount"
]

CONTEXT_NAMES = [
    # Soil Properties (9)
    "tot_N_pct",
    "total_C_pct",
    "CaCO3_pct",
    "pH",
    "olsen_P_mg_kg",
    "exch_K_mg_kg",
    "exch_Mg_mg_kg",
    "exch_Na_mg_kg",
    "bulk_density_g_cm3",
    # Seasonal Climate Stages (12)
    "sun_hour_oct1_nov1",
    "sun_hour_dec1_mar2",
    "sun_hour_apr2_jun2",
    "sun_hour_jul_2",
    "rainfall_oct1_nov1",
    "rainfall_dec1_mar2",
    "rainfall_apr2_jun2",
    "rainfall_jul_2",
    "temperature_oct1_nov1",
    "temperature_dec1_mar2",
    "temperature_apr2_jun2",
    "temperature_jul_2",
]

CONTINUOUS_FEATURES = ACTION_NAMES + CONTEXT_NAMES

DEFAULT_BENCHMARK_PARAMS = {
    "n_estimators": 200,
    "max_depth": 15,
    "max_features": 0.6,
    "min_samples_split": 4,
    "min_samples_leaf": 1,
    "criterion": "friedman_mse",
}


def get_suffix(include_cultivar: bool) -> str:
    return "_WithCultivar" if include_cultivar else ""


def ensure_dirs(base_dir: str):
    results_dir = os.path.join(base_dir, "results")
    plots_dir = os.path.join(base_dir, "plots")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    return results_dir, plots_dir


def load_dataset(data_path: str = DEFAULT_DATA_PATH, include_cultivar: bool = False):
    """Unified cleaning so every script operates on the exact same rows & indices."""
    raw_df = pd.read_csv(data_path)
    raw_df["grain"] = pd.to_numeric(raw_df["grain"], errors="coerce")
    raw_df["CaCO3_pct"] = pd.to_numeric(raw_df["CaCO3_pct"], errors="coerce").fillna(0.0)

    for col in CONTINUOUS_FEATURES:
        if col != "CaCO3_pct":
            raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    required_cols = ["grain"] + CONTINUOUS_FEATURES + (["cultivar"] if include_cultivar else [])
    clean_df = raw_df.dropna(subset=required_cols).copy().reset_index(drop=True)

    X_cont = clean_df[CONTINUOUS_FEATURES].astype(float).copy()
    if include_cultivar:
        cult_dummies = pd.get_dummies(clean_df["cultivar"], prefix="cultivar", drop_first=False, dtype=float)
        X = pd.concat([X_cont, cult_dummies], axis=1)
    else:
        X = X_cont

    y = clean_df["grain"].astype(float).values
    return clean_df, X, y


def get_train_cal_test_split(X: pd.DataFrame, y: np.ndarray, random_state: int = 42):
    """
    Deterministic 60% Train / 20% Calibration / 20% Held-out Test split.
    Shared by 03_permutation_importance.py and 05_conformal_prediction.py
    so permutation importance uses the exact same holdout test set.
    """
    idx = np.arange(len(y))
    idx_tr, idx_temp = train_test_split(idx, test_size=0.40, random_state=random_state)
    idx_cal, idx_te = train_test_split(idx_temp, test_size=0.50, random_state=random_state)

    return {
        "idx_tr": idx_tr,
        "idx_cal": idx_cal,
        "idx_te": idx_te,
        "X_tr": X.iloc[idx_tr],
        "y_tr": y[idx_tr],
        "X_cal": X.iloc[idx_cal],
        "y_cal": y[idx_cal],
        "X_te": X.iloc[idx_te],
        "y_te": y[idx_te],
    }


def load_best_rf_params(results_dir: str, include_cultivar: bool = False) -> dict:
    suffix = get_suffix(include_cultivar)
    json_path = os.path.join(results_dir, f"RF_Best_Params{suffix}.json")
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            params = json.load(f)
        print(f"Loaded tuned hyperparameters from: {json_path}")
        return params

    print(f"[Warning] {json_path} not found. Falling back to DEFAULT_BENCHMARK_PARAMS.")
    return dict(DEFAULT_BENCHMARK_PARAMS)


def build_rf_model(params: dict, oob_score: bool = False, random_state: int = 42, n_jobs: int = -1):
    max_depth = params.get("max_depth", None)
    if max_depth == "None":
        max_depth = None
    elif max_depth is not None:
        max_depth = int(max_depth)

    max_features = params.get("max_features", 0.7)
    if max_features not in ("sqrt", "log2", None):
        max_features = float(max_features)

    return RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=max_depth,
        max_features=max_features,
        min_samples_split=int(params["min_samples_split"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        criterion=str(params["criterion"]),
        bootstrap=True,
        oob_score=oob_score,
        random_state=random_state,
        n_jobs=n_jobs,
    )