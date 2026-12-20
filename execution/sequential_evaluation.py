import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import sys
import time
import gc
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Device config: Apple Silicon CPU with Accelerate multi-threading
torch.set_num_threads(5)
torch.set_default_dtype(torch.float64)
device = torch.device("cpu")
print(f"Using compute device: {device} (threads: {torch.get_num_threads()})")

# ------------------------------------------------------------------------------
# 1. SETUP SIMULATOR & 5D MIN-MAX ACTION GRID
# ------------------------------------------------------------------------------
print("Loading Broadbalk Wheat Dataset & Training Virtual Simulator...")
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = "/Users/tranduong/Machine Learning/consolidated.csv"

raw_df = pd.read_csv(data_path)

# Action variables (Design space, d_s = 5)
action_names = [
    'n_amount',
    'p_amount',
    'k_amount',
    'mg_amount',
    'na_amount'
]
d_s = len(action_names)

# Continuous Context variables (Environmental space, d_z_cont = 21)
continuous_context_names = [
    'tot_N_pct',
    'total_C_pct',
    'CaCO3_pct',
    'pH',
    'olsen_P_mg_kg',
    'exch_K_mg_kg',
    'exch_Mg_mg_kg',
    'exch_Na_mg_kg',
    'bulk_density_g_cm3',
    'sun_hour_oct1_nov1',
    'sun_hour_dec1_mar2',
    'sun_hour_apr2_jun2',
    'sun_hour_jul_2',
    'rainfall_oct1_nov1',
    'rainfall_dec1_mar2',
    'rainfall_apr2_jun2',
    'rainfall_jul_2',
    'temperature_oct1_nov1',
    'temperature_dec1_mar2',
    'temperature_apr2_jun2',
    'temperature_jul_2'
]

# Clean cultivar labels and construct one-hot encodings
cultivar_clean = (
    raw_df['cultivar']
    .astype(str)
    .str.strip()
    .str.title()
    .replace({"Squarehead'S Master": "Squarehead's Master"})
)
cultivar_dummies = pd.get_dummies(cultivar_clean, prefix='cultivar', drop_first=False).astype(float)
cultivar_dummy_names = sorted(cultivar_dummies.columns.tolist())

# All context features (continuous environmental + cultivar dummies)
context_names = continuous_context_names + cultivar_dummy_names
d_z = len(context_names)
feature_names = action_names + context_names
d_tot = len(feature_names)

# Subset of context features visible to the GP policies (e.g., soil properties only)
gp_context_names = [
    # 'temperature_dec1_mar2',
    # 'sun_hour_dec1_mar2',
    # 'sun_hour_oct1_nov1',
    'exch_Mg_mg_kg',
    'exch_K_mg_kg',
    'pH',
    'tot_N_pct',
    'total_C_pct',
    'exch_Na_mg_kg',
    'CaCO3_pct',
    'temperature_oct1_nov1',
    'olsen_P_mg_kg'
]
gp_ctx_indices = [context_names.index(c) for c in gp_context_names]
d_z_gp = len(gp_context_names)

# Merge dummies and clean numeric features
raw_with_dummies = pd.concat([raw_df, cultivar_dummies], axis=1)

# Coerce target and continuous features to numeric
cols_to_clean = ['grain'] + action_names + continuous_context_names
for col in cols_to_clean:
    raw_with_dummies[col] = pd.to_numeric(raw_with_dummies[col], errors='coerce')

clean_df = raw_with_dummies.dropna(subset=cols_to_clean).copy().reset_index(drop=True)

print(f"Dataset size: {len(clean_df)} observations")
print(f"Action dimensions (d_s = {d_s}): {action_names}")
print(f"Context dimensions (d_z = {d_z}): {d_z} ({len(continuous_context_names)} continuous + {len(cultivar_dummy_names)} cultivar dummies)")
print(f"Cultivars included: {cultivar_dummy_names}")

# Train Virtual Ground-Truth Simulator RF
rf_sim = RandomForestRegressor(
    n_estimators=200,
    min_samples_split=4,
    min_samples_leaf=1,
    max_features=0.6,
    max_depth=15,
    bootstrap=True,
    criterion="squared_error",
    random_state=42,
    n_jobs=1
)

X_rf = clean_df[feature_names]
y_rf = clean_df['grain'].values
rf_sim.fit(X_rf, y_rf)

y_pred_train = rf_sim.predict(X_rf)
train_r2 = r2_score(y_rf, y_pred_train)
train_rmse = np.sqrt(mean_squared_error(y_rf, y_pred_train))

importances = rf_sim.feature_importances_
print("\n--- Virtual Wheat Simulator Fit & Metrics ---")
print("Architecture: n_estimators=500, max_features=0.6, max_depth=15, criterion=squared_error")
print(f"Train R^2   : {train_r2:.4f}")
print(f"Train RMSE  : {train_rmse:.3f} ton/ha (Mean Yield: {y_rf.mean():.3f} ton/ha)")
print("------------------------------------------------------------------------------")
print("Simulator Feature Contributions:")
for feat, imp in zip(feature_names, importances):
    print(f"  {feat:24s}: {imp:.4f} ({imp*100:.1f}%)")
print("------------------------------------------------------------------------------\n")

output_dir = os.path.join(script_dir, "results_sequential_evaluation")
plots_dir = os.path.join(script_dir, "plots_sequential_evaluation")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).to_csv(os.path.join(output_dir, 'Simulator_RF_Feature_Importance.csv'), index=False)

# Build 5D Action Grid: 5^5 = 3,125 actions
n_pts_per_dim = 6
grids_1d = [
    np.linspace(clean_df[col].min(), clean_df[col].max(), n_pts_per_dim)
    for col in action_names
]
mesh = np.meshgrid(*grids_1d, indexing='ij')
action_pool = np.column_stack([g.ravel() for g in mesh])
print(f"Discretized 5D Action Pool Size: {action_pool.shape[0]} actions ({n_pts_per_dim}^{d_s})")

# Global Min-Max normalization to [0, 1] for fertilizer features (done once at start)
action_min = np.array([clean_df[col].min() for col in action_names], dtype=float)
action_max = np.array([clean_df[col].max() for col in action_names], dtype=float)
action_range = np.where((action_max - action_min) > 1e-9, action_max - action_min, 1.0)

def minmax_normalize_actions(actions_real):
    return (actions_real - action_min) / action_range

action_pool_norm = minmax_normalize_actions(action_pool)

# Raw dataset arrays (contexts and yields remain raw so they can be standardized round-wise)
df_actions_real = clean_df[action_names].values
df_actions_norm = minmax_normalize_actions(df_actions_real)
df_continuous_contexts_real = clean_df[continuous_context_names].values
df_cultivar_dummies_real = clean_df[cultivar_dummy_names].values
df_contexts_real = clean_df[context_names].values
df_yields = clean_df['grain'].values

# ------------------------------------------------------------------------------
# 2. GP INFERENCE FUNCTIONS (PyTorch, float64)
# ------------------------------------------------------------------------------
def safe_cholesky(K):
    n = K.shape[0]
    eye = torch.eye(n, device=K.device, dtype=K.dtype)
    for jitter in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        try:
            return torch.linalg.cholesky(K + jitter * eye if jitter > 0.0 else K)
        except RuntimeError:
            continue
    diag_scale = torch.clamp(torch.mean(torch.diag(K)), min=1.0)
    return torch.linalg.cholesky(K + (1e-2 * diag_scale) * eye)

def compute_dist_sq_vec(X1, X2):
    return torch.cdist(X1, X2, p=2)**2

def product_rbf_kernel(X1, X2, d_s, l_s, l_z, sigma_p, jitter=1e-6):
    S1, S2 = X1[:, :d_s], X2[:, :d_s]
    dist_s_sq = compute_dist_sq_vec(S1, S2)
    K_s = torch.exp(-0.5 * dist_s_sq / (l_s**2))

    if d_s < X1.shape[1]:
        Z1, Z2 = X1[:, d_s:], X2[:, d_s:]
        dist_z_sq = compute_dist_sq_vec(Z1, Z2)
        K_z = torch.exp(-0.5 * dist_z_sq / (l_z**2))
        K_mat = (sigma_p**2) * K_s * K_z
    else:
        K_mat = (sigma_p**2) * K_s

    if X1.shape[0] == X2.shape[0] and torch.all(X1 == X2):
        K_mat = K_mat + torch.eye(X1.shape[0], device=X1.device, dtype=X1.dtype) * jitter
    return K_mat

def get_init_params(d_s, d_tot, model_type, target_device):
    if model_type == "Standard_BO":
        init_p = [0.0, 0.0, -2.0]
    elif model_type == "Heteroscedastic_Standard_BO":
        init_p = [0.0, 0.0, -2.0] + [0.0] * d_s
    elif model_type == "Homoscedastic_CBO":
        init_p = [0.0, 0.0, 0.0, -2.0]
    else:  # Heteroscedastic_CBO
        init_p = [0.0, 0.0, 0.0, -2.0] + [0.0] * d_tot
    return torch.tensor(init_p, dtype=torch.float64, device=target_device)

def extract_noise_var(u_params, X_tr, d_s, model_type):
    if "Standard" in model_type:
        alpha_n = u_params[2]
        if model_type == "Standard_BO":
            log_sigma2_n = alpha_n.expand(X_tr.shape[0])
        else:  # Heteroscedastic_Standard_BO
            log_sigma2_n = alpha_n + X_tr @ u_params[3:3 + d_s]
    else:
        alpha_n = u_params[3]
        if model_type == "Homoscedastic_CBO":
            log_sigma2_n = alpha_n.expand(X_tr.shape[0])
        else:  # Heteroscedastic_CBO
            log_sigma2_n = alpha_n + X_tr @ u_params[4:4 + X_tr.shape[1]]
    return torch.exp(torch.clamp(log_sigma2_n, min=-11.5, max=5.0))

def neg_lml(u_params, X_train, y_train, d_s, model_type):
    n = X_train.shape[0]
    d_tot = X_train.shape[1]

    sigma_p = torch.exp(torch.clamp(u_params[0], min=-6.0, max=6.0))

    if "Standard" in model_type:
        l_s = torch.exp(torch.clamp(u_params[1], min=-6.0, max=6.0))
        l_z = torch.exp(torch.clamp(u_params[2], min=-6.0, max=6.0))
        alpha_n = u_params[2]
        beta_n = torch.zeros(d_s, device=X_train.device) if model_type == "Standard_BO" else u_params[3:3 + d_s]
        X_tr = X_train[:, :d_s]
        K_train = product_rbf_kernel(X_tr, X_tr, d_s, l_s, l_z, sigma_p)
    else:  # Contextual BO
        l_s = torch.exp(torch.clamp(u_params[1], min=-6.0, max=6.0))
        l_z = torch.exp(torch.clamp(u_params[2], min=-6.0, max=6.0))
        alpha_n = u_params[3]
        beta_n = torch.zeros(d_tot, device=X_train.device) if model_type == "Homoscedastic_CBO" else u_params[
            4:4 + d_tot]
        X_tr = X_train
        K_train = product_rbf_kernel(X_tr, X_tr, d_s, l_s, l_z, sigma_p)

    sigma2_n = extract_noise_var(u_params, X_tr, d_s, model_type)
    K_y = K_train + torch.diag(sigma2_n)

    L = safe_cholesky(K_y)
    alpha_vec = torch.cholesky_solve(y_train.unsqueeze(1), L).squeeze(-1)
    data_fit = 0.5 * torch.dot(y_train, alpha_vec)
    complexity = torch.sum(torch.log(torch.diag(L)))
    lml = -(data_fit + complexity + 0.5 * n * np.log(2 * np.pi))

    # Priors: Standard Gaussian on unconstrained log parameters (standardized y space)
    log_prior_sigma = -0.5 * (u_params[0] / 1.0) ** 2
    log_prior_ls = -0.5 * (u_params[1] / 1.0) ** 2
    log_prior_lz = -0.5 * (u_params[2] / 1.0) ** 2 if "CBO" in model_type else 0.0
    log_prior_alpha = -0.5 * ((alpha_n - (-1.0)) / 1.0) ** 2
    log_prior_beta = -0.5 * torch.sum(beta_n ** 2) if "Heteroscedastic" in model_type else 0.0

    log_posterior = lml + log_prior_sigma + log_prior_ls + log_prior_lz + log_prior_alpha + log_prior_beta
    return -log_posterior

def optimize_gp(X_train, y_train, d_s, model_type, prev_params=None):
    d_tot = X_train.shape[1]
    if prev_params is None or not torch.isfinite(prev_params).all():
        u_params = get_init_params(d_s, d_tot, model_type, X_train.device).clone().detach().requires_grad_(True)
    else:
        u_params = prev_params.clone().detach().requires_grad_(True)

    optimizer = torch.optim.LBFGS([u_params], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = neg_lml(u_params, X_train, y_train, d_s, model_type)
        if not torch.isfinite(loss):
            return loss
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        final_loss = neg_lml(u_params, X_train, y_train, d_s, model_type)

    # Fallback to Adam from fresh initialization if L-BFGS becomes non-finite
    if not torch.isfinite(u_params).all() or not torch.isfinite(final_loss):
        u_params = get_init_params(d_s, d_tot, model_type, X_train.device).clone().detach().requires_grad_(True)
        adam = torch.optim.Adam([u_params], lr=0.05)
        for _ in range(100):
            adam.zero_grad()
            loss = neg_lml(u_params, X_train, y_train, d_s, model_type)
            if not torch.isfinite(loss):
                break
            loss.backward()
            adam.step()

    return u_params.detach()

@torch.no_grad()
def gp_predict(X_train, y_train, X_test, d_s, model_type, opt_params):
    sigma_p = torch.exp(torch.clamp(opt_params[0], min=-6.0, max=6.0))

    if "Standard" in model_type:
        l_s = torch.exp(torch.clamp(opt_params[1], min=-6.0, max=6.0))
        l_z = torch.tensor(1.0, device=X_train.device)
        X_tr = X_train[:, :d_s]
        X_te = X_test[:, :d_s]
    else:
        l_s = torch.exp(torch.clamp(opt_params[1], min=-6.0, max=6.0))
        l_z = torch.exp(torch.clamp(opt_params[2], min=-6.0, max=6.0))
        X_tr = X_train
        X_te = X_test

    sigma2_n = extract_noise_var(opt_params, X_tr, d_s, model_type)

    K = product_rbf_kernel(X_tr, X_tr, d_s, l_s, l_z, sigma_p)
    K = K + torch.diag(sigma2_n)

    K_s = product_rbf_kernel(X_tr, X_te, d_s, l_s, l_z, sigma_p, jitter=0.0)

    L = safe_cholesky(K)
    alpha_vec = torch.cholesky_solve(y_train.unsqueeze(1), L)

    mu = (K_s.T @ alpha_vec).squeeze(-1)

    v = torch.linalg.solve_triangular(L, K_s, upper=False)
    diag_K_s_s = torch.full((X_te.shape[0],), sigma_p ** 2, device=X_te.device)
    var_f = torch.clamp(diag_K_s_s - torch.sum(v ** 2, dim=0), min=1e-9)
    std_f = torch.sqrt(var_f)

    return mu, std_f
def compute_ei(mu, std_f, f_best, xi=0.01):
    # Evaluated directly in standardized target space (xi = 0.01 dimensionless)
    mu_np = mu.cpu().numpy()
    std_np = std_f.cpu().numpy()
    f_best_np = f_best.item() if isinstance(f_best, torch.Tensor) else float(f_best)

    improvement = mu_np - f_best_np - xi
    Z = np.zeros_like(std_np)
    mask = std_np > 0
    Z[mask] = improvement[mask] / std_np[mask]

    ei = np.zeros_like(std_np)
    ei[mask] = improvement[mask] * norm.cdf(Z[mask]) + std_np[mask] * norm.pdf(Z[mask])
    return torch.tensor(ei, dtype=torch.float64, device=mu.device)

# ------------------------------------------------------------------------------
# 2.5 CONSTANT LIAR BATCH SELECTION (Ginsbourger et al., Fixed Batch Size B)
# ------------------------------------------------------------------------------
@torch.no_grad()
def select_sequential_evaluation_batch(X_test, X_train, y_train, d_s, model_type, opt_params, batch_size_B, f_best, liar_strategy="mean"):
    """
    Selects a fixed-size batch of B candidates using the Constant Liar heuristic
    in standardized y space (Ginsbourger et al., 2010).
    """
    if liar_strategy == "max":
        lie_val = torch.max(y_train)
    elif liar_strategy == "min":
        lie_val = torch.min(y_train)
    else:  # "mean" default
        lie_val = torch.mean(y_train)

    n_cands = X_test.shape[0]
    B_target = min(batch_size_B, n_cands)

    # First selection: EI conditioned on actual standardized observations
    mu_true, std_true = gp_predict(X_train, y_train, X_test, d_s, model_type, opt_params)
    ei_true = compute_ei(mu_true, std_true, f_best)

    idx_1 = torch.argmax(ei_true).item()
    selected_indices = [idx_1]

    temp_X_train = torch.cat([X_train, X_test[idx_1].unsqueeze(0)])
    temp_y_train = torch.cat([y_train, lie_val.unsqueeze(0)])
    # Subsequent batch selections (b = 1 ... batch_size - 1)
    for _ in range(1, batch_size_B):
        # Evaluate posterior across the FULL candidate set X_test
        mu_sim, std_sim = gp_predict(temp_X_train, temp_y_train, X_test, d_s, model_type, opt_params)

        if "CBO" in model_type:
            f_best_sim = torch.max(mu_sim)
        else:
            f_best_sim = torch.max(temp_y_train)

        ei_sim = compute_ei(mu_sim, std_sim, f_best_sim)

        # Mask out already-selected batch indices ONLY when choosing the next point
        ei_sim[selected_indices] = -float('inf')
        next_idx = int(torch.argmax(ei_sim).item())

        selected_indices.append(next_idx)
        temp_X_train = torch.cat([temp_X_train, X_test[next_idx].unsqueeze(0)])
        temp_y_train = torch.cat([temp_y_train, lie_val.unsqueeze(0)])

    remaining_mask = torch.ones(n_cands, dtype=torch.bool, device=X_train.device)
    remaining_mask[idx_1] = False

    # Iteratively fill the batch up to fixed batch_size_B using the constant lie
    while len(selected_indices) < B_target and remaining_mask.any():
        X_test_rem = X_test[remaining_mask]
        rem_indices = torch.nonzero(remaining_mask).squeeze(1)

        mu_sim, std_sim = gp_predict(temp_X_train, temp_y_train, X_test_rem, d_s, model_type, opt_params)

        if "Standard" in model_type:
            f_best_inner = f_best
        else:
            f_best_inner = torch.max(mu_sim)

        ei_sim = compute_ei(mu_sim, std_sim, f_best_inner)
        idx_next_in_rem = torch.argmax(ei_sim).item()
        idx_next_global = rem_indices[idx_next_in_rem].item()

        selected_indices.append(idx_next_global)
        temp_X_train = torch.cat([temp_X_train, X_test[idx_next_global].unsqueeze(0)])
        temp_y_train = torch.cat([temp_y_train, lie_val.unsqueeze(0)])
        remaining_mask[idx_next_global] = False

    return selected_indices

# ------------------------------------------------------------------------------
# 3. BENCHMARK LOOP
# ------------------------------------------------------------------------------
def sample_correlated_synthetic(df_real, n_samples=5000, rng=None):
    """Generates synthetic context rows preserving marginal distributions & rank correlations via Gaussian Copula."""
    if rng is None:
        rng = np.random.default_rng(42)

    data = np.asarray(df_real, dtype=float)
    n, d = data.shape

    u = np.column_stack([rankdata(data[:, j]) / (n + 1.0) for j in range(d)])
    z = norm.ppf(u)
    corr_matrix = np.corrcoef(z, rowvar=False)

    z_sim = rng.multivariate_normal(mean=np.zeros(d), cov=corr_matrix, size=n_samples)
    u_sim = norm.cdf(z_sim)

    synthetic = np.column_stack([
        np.quantile(data[:, j], u_sim[:, j]) for j in range(d)
    ])
    return synthetic

def sample_synthetic_contexts_with_cultivar(df_cont_real, df_cult_real, n_samples=5000, rng=None):
    """
    Generates synthetic continuous environmental contexts via Gaussian Copula,
    while sampling valid one-hot cultivar indicators according to the historical cultivar distribution.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    cont_synth = sample_correlated_synthetic(df_cont_real, n_samples=n_samples, rng=rng)
    
    # Sample cultivar indices matching empirical historical proportions
    n_real = len(df_cult_real)
    cult_sample_idx = rng.choice(n_real, size=n_samples, replace=True)
    cult_synth = df_cult_real[cult_sample_idx]

    return np.column_stack([cont_synth, cult_synth])

def run_benchmark(selected_methods=None, n_seeds=50, max_steps=50, batch_size_B=5, liar_strategy="mean", n_init=4):
    all_methods = [
        "Random",
        "Standard_BO",
        "Heteroscedastic_Standard_BO",
        "Homoscedastic_CBO",
        "Heteroscedastic_CBO"
    ]

    if selected_methods is None or len(selected_methods) == 0:
        methods = all_methods
    else:
        methods = [m for m in all_methods if m in selected_methods]

    print("\n=======================================================")
    print("Starting Wheat Broadbalk Benchmark Trial (Constant Liar Batching)")
    print(f"Action Space ({d_s}D, Global Min-Max [0, 1]): {action_names}")
    print(f"Context Space ({d_z}D, Round-Wise Standardized): {context_names}")
    print(f"Methods to run: {methods}")
    print(f"Initial Dataset Points per Seed: {n_init}")
    print(f"Seeds: {n_seeds} | Steps: {max_steps} | Fixed Batch Size B: {batch_size_B} | Liar Strategy: {liar_strategy}")
    print(f"Output Directory: {output_dir}")
    print("=======================================================\n")

    print(f"Pre-generating shared sequence of {max_steps} correlated synthetic contexts and {n_init}-point initial draws...")
    rng = np.random.RandomState(42)

    # 1. Sample unique real observation indices from historical dataset for each seed
    init_dataset_indices = [rng.choice(len(clean_df), n_init, replace=False) for _ in range(n_seeds)]

    # 2. Generate Correlated Synthetic Context Pool (Continuous via Copula + Valid One-Hot Cultivar)
    ctx_rng = np.random.default_rng(2026)
    n_synth_pool = max(5000, max_steps * 10)
    df_contexts_synth = sample_synthetic_contexts_with_cultivar(
        df_continuous_contexts_real,
        df_cultivar_dummies_real,
        n_samples=n_synth_pool,
        rng=ctx_rng
    )

    # 3. Shared sequence of max_steps contexts across ALL seeds and ALL methods
    shared_ctx_seq = ctx_rng.choice(len(df_contexts_synth), size=max_steps, replace=False)
    eval_contexts_list = [shared_ctx_seq for _ in range(n_seeds)]

    # Common random numbers for observation noise across all methods
    noise_rng = np.random.RandomState(2026)
    noise_bank = noise_rng.normal(0, 0.05, size=(n_seeds, max_steps, batch_size_B))

    # 4. Pre-calculate Context-Wise Optimum y*(z) for the shared sequence of contexts
    unique_ctx_indices = np.unique(shared_ctx_seq)
    print(f"Pre-calculating Context-Wise Optimum (y*(z)) in ton/ha for the {len(unique_ctx_indices)} shared evaluation contexts...")

    context_max_cache = {}
    for idx in unique_ctx_indices:
        z_real = df_contexts_synth[idx]

        X_rf_eval = np.empty((action_pool.shape[0], d_tot))
        X_rf_eval[:, :d_s] = action_pool
        for c_i in range(d_z):
            X_rf_eval[:, d_s + c_i] = z_real[c_i]

        rf_grid_fast = pd.DataFrame(X_rf_eval, columns=feature_names)
        context_max_cache[idx] = float(np.max(rf_sim.predict(rf_grid_fast)))

    log_file = os.path.join(output_dir, "benchmark_execution.log")
    with open(log_file, "a") as f:
        f.write(f"\n--- TRIAL STARTED: {time.ctime()} ---\n")
        f.write(f"Methods: {methods}\n")
        f.write(f"Seeds: {n_seeds} | Steps: {max_steps} | Batch: {batch_size_B} | Liar: {liar_strategy} | Init_Points: {n_init}\n")

    realtime_log = os.path.join(output_dir, "realtime_progress.log")

    for m in methods:
        print(f"\n>>> Running {m} (Constant Liar: {liar_strategy})...")
        start_time = time.time()

        results_regret = np.zeros((n_seeds, max_steps))
        results_lowest_regret = np.zeros((n_seeds, max_steps))
        results_yields = np.zeros((n_seeds, max_steps))
        results_hyper = []
        results_raw_batch = []

        for seed in range(n_seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)
            print(f" Seed {seed + 1:03d}/{n_seeds:03d}: ", end="", flush=True)

            # --- Initialization: actions already min-maxed; contexts & yields kept raw ---
            init_idx = init_dataset_indices[seed]
            A_train_norm = df_actions_norm[init_idx].copy()     # (n_init, d_s) in [0, 1]
            Z_train_raw = df_contexts_real[init_idx].copy()     # (n_init, d_z) raw
            y_train_raw = df_yields[init_idx].copy()            # (n_init,) raw ton/ha

            opt_params = None

            # --- Sequential Decision Rounds ---
            for step in range(max_steps):
                c_idx = eval_contexts_list[seed][step]
                z_real = df_contexts_synth[c_idx]
                y_star = context_max_cache[c_idx]

                if m == "Random":
                    current_B = batch_size_B
                    batch_indices = np.random.choice(len(action_pool_norm), current_B, replace=False).tolist()
                else:
                    # Round-wise standardization right before GP fit & EI recommendation:
                    # 1. Contexts standardized using Z_train_raw + current round's observed z_real
                    Z_all_obs = np.vstack([Z_train_raw, z_real.reshape(1, -1)])
                    ctx_mean_t = np.mean(Z_all_obs, axis=0)
                    ctx_std_t = np.std(Z_all_obs, axis=0, ddof=1)
                    ctx_std_safe = np.where(ctx_std_t > 1e-9, ctx_std_t, 1.0)

                    Z_train_std = ((Z_train_raw - ctx_mean_t) / ctx_std_safe)[:, gp_ctx_indices]
                    z_std = ((z_real - ctx_mean_t) / ctx_std_safe)[gp_ctx_indices]

                    # 2. Yields standardized using observed y_train_raw
                    y_mean_t = float(np.mean(y_train_raw))
                    y_std_t = max(float(np.std(y_train_raw, ddof=1)), 1e-6)
                    y_train_std = (y_train_raw - y_mean_t) / y_std_t

                    # Build round-specific training & candidate tensors
                    X_train_t = torch.tensor(
                        np.column_stack([A_train_norm, Z_train_std]),
                        dtype=torch.float64,
                        device=device
                    )
                    y_train_t = torch.tensor(y_train_std, dtype=torch.float64, device=device)

                    z_std_rep = np.tile(z_std, (action_pool_norm.shape[0], 1))
                    X_candidates_t = torch.tensor(
                        np.column_stack([action_pool_norm, z_std_rep]),
                        dtype=torch.float64,
                        device=device
                    )
                    # Fit GP & evaluate EI in standardized space
                    opt_params = optimize_gp(X_train_t, y_train_t, d_s, m, prev_params=opt_params)

                    if "Standard" in m:
                        f_best = torch.max(y_train_t)
                    else:
                        mu_cands, _ = gp_predict(X_train_t, y_train_t, X_candidates_t, d_s, m, opt_params)
                        f_best = torch.max(mu_cands)

                    batch_indices = select_sequential_evaluation_batch(
                        X_candidates_t, X_train_t, y_train_t, d_s, m, opt_params,
                        batch_size_B, f_best, liar_strategy=liar_strategy
                    )

                    h_dict = {
                        'Method': m,
                        'Seed': seed + 1,
                        'Step': step + 1,
                        'sigma_p': float(torch.exp(torch.clamp(opt_params[0], min=-6.0, max=6.0))),
                        'l_s': float(torch.exp(torch.clamp(opt_params[1], min=-6.0, max=6.0))),
                        'alpha_n': float(opt_params[2] if "Standard" in m else opt_params[3]),
                        'y_mean_round': y_mean_t,
                        'y_std_round': y_std_t
                    }
                    if "CBO" in m:
                        h_dict['l_z'] = float(torch.exp(torch.clamp(opt_params[2], min=-6.0, max=6.0)))
                    if "Heteroscedastic_Standard_BO" in m:
                        for a_i, a_name in enumerate(action_names):
                            h_dict[f'beta_{a_name}'] = float(opt_params[3 + a_i])
                    elif "Heteroscedastic_CBO" in m:
                        for a_i, a_name in enumerate(action_names):
                            h_dict[f'beta_{a_name}'] = float(opt_params[4 + a_i])
                        for c_i, c_name in enumerate(gp_context_names):
                            h_dict[f'beta_{c_name}'] = float(opt_params[4 + d_s + c_i])
                    results_hyper.append(h_dict)

                current_B = len(batch_indices)

                # Execute Selected Actions on Virtual Simulator in raw physical units
                a_real_batch = action_pool[batch_indices]
                a_norm_batch = action_pool_norm[batch_indices]

                eval_batch = np.column_stack([a_real_batch, np.tile(z_real, (current_B, 1))])
                eval_batch_df = pd.DataFrame(eval_batch, columns=feature_names)
                simulated_yield_batch = rf_sim.predict(eval_batch_df)
                achieved_yield_batch = np.maximum(0.0, simulated_yield_batch + noise_bank[seed, step, :current_B])

                best_in_batch_idx = int(np.argmax(achieved_yield_batch))
                best_yield_in_batch = float(achieved_yield_batch[best_in_batch_idx])
                best_formula = a_real_batch[best_in_batch_idx]

                individual_regrets = [max(0.0, y_star - y_act) for y_act in achieved_yield_batch]
                batch_avg_regret = float(np.mean(individual_regrets))
                lowest_regret = float(np.min(individual_regrets))

                results_regret[seed, step] = batch_avg_regret
                results_lowest_regret[seed, step] = lowest_regret
                results_yields[seed, step] = best_yield_in_batch

                raw_row = {
                    'Method': m,
                    'Seed': seed + 1,
                    'Step': step + 1,
                    'Batch_Size': current_B,
                    'Liar_Strategy': liar_strategy,
                    'Batch_Avg_Regret': batch_avg_regret,
                    'Lowest_Regret': lowest_regret,
                    'Best_Yield': best_yield_in_batch,
                    'Context_Max': y_star
                }
                for a_i, a_name in enumerate(action_names):
                    raw_row[f'Best_{a_name}'] = float(best_formula[a_i])
                results_raw_batch.append(raw_row)

                # Append min-max actions and RAW contexts/yields for next round's re-standardization
                A_train_norm = np.vstack([A_train_norm, a_norm_batch])
                Z_train_raw = np.vstack([Z_train_raw, np.tile(z_real, (current_B, 1))])
                y_train_raw = np.concatenate([y_train_raw, achieved_yield_batch])

                with open(realtime_log, "a") as f:
                    f.write(f"[{m}] Seed: {seed+1:03d} | Step: {step+1:02d} | Batch: {current_B:02d} | Regret: {lowest_regret:.4f}\n")

                if (step + 1) % 5 == 0:
                    print(".", end="", flush=True)

            print(" Done!")
            del A_train_norm, Z_train_raw, y_train_raw, opt_params
            gc.collect()

        elapsed = (time.time() - start_time) / 60

        pd.DataFrame(results_regret).to_csv(os.path.join(output_dir, f"Simulator_Regret_CL_{liar_strategy}_{m}.csv"), index=False)
        pd.DataFrame(results_lowest_regret).to_csv(os.path.join(output_dir, f"Simulator_Regret_CL_{liar_strategy}_Lowest_{m}.csv"), index=False)
        pd.DataFrame(results_yields).to_csv(os.path.join(output_dir, f"Simulator_Yield_CL_{liar_strategy}_{m}.csv"), index=False)
        if len(results_hyper) > 0:
            pd.DataFrame(results_hyper).to_csv(os.path.join(output_dir, f"Simulator_Hyperparams_CL_{liar_strategy}_{m}.csv"), index=False)
        pd.DataFrame(results_raw_batch).to_csv(os.path.join(output_dir, f"Simulator_Raw_Batches_CL_{liar_strategy}_{m}.csv"), index=False)

        with open(log_file, "a") as f:
            f.write(f"Method: {m:<30} | Seeds: {n_seeds} | Steps: {max_steps} | Batch: {batch_size_B} | Liar: {liar_strategy} | Init: {n_init} | Time: {elapsed:.2f} mins\n")
        print(f"Completed {m} in {elapsed:.2f} minutes.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wheat Contextual BO Benchmark Trial (Constant Liar Batching)")
    parser.add_argument(
        "--methods", nargs="+", default=None,
        help="Specify which methods to run. Choices: Random, Standard_BO, Heteroscedastic_Standard_BO, Homoscedastic_CBO, Heteroscedastic_CBO. Default: runs all 5."
    )
    parser.add_argument("--seeds", type=int, default=50, help="Number of seeds (default: 50)")
    parser.add_argument("--steps", type=int, default=50, help="Number of rounds/steps (default: 50)")
    parser.add_argument("--batch", type=int, default=5, help="Fixed batch size B (default: 5)")
    parser.add_argument(
        "--liar", type=str, default="max", choices=["mean", "max", "min"],
        help="Constant Liar fantasy value strategy: mean (CL-mix, default), max (CL-max), or min (CL-min)"
    )
    parser.add_argument("--init", type=int, default=5, help="Number of initial observations sampled from dataset (default: 5)")

    args = parser.parse_args()
    run_benchmark(
        selected_methods=args.methods,
        n_seeds=args.seeds,
        max_steps=args.steps,
        batch_size_B=3,
        liar_strategy=args.liar,
        n_init=args.init
    )