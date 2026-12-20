import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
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
# 1. SETUP SIMULATOR & ACTION GRID
# ------------------------------------------------------------------------------
print("Loading Broadbalk Wheat Dataset & Training Virtual Simulator...")
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = "/Users/tranduong/Machine Learning/consolidated.csv"

raw_df = pd.read_csv(data_path)

action_names = [
    'n_amount',
    'p_amount',
    'k_amount',
    'mg_amount',
    'na_amount'
]
d_s = len(action_names)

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

cultivar_clean = (
    raw_df['cultivar']
    .astype(str)
    .str.strip()
    .str.title()
    .replace({"Squarehead'S Master": "Squarehead's Master"})
)
cultivar_dummies = pd.get_dummies(cultivar_clean, prefix='cultivar', drop_first=False).astype(float)
cultivar_dummy_names = sorted(cultivar_dummies.columns.tolist())

context_names = continuous_context_names + cultivar_dummy_names
d_z = len(context_names)
feature_names = action_names + context_names
d_tot = len(feature_names)

# Subset of context features visible to the GP policies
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

raw_with_dummies = pd.concat([raw_df, cultivar_dummies], axis=1)
cols_to_clean = ['grain'] + action_names + continuous_context_names
for col in cols_to_clean:
    raw_with_dummies[col] = pd.to_numeric(raw_with_dummies[col], errors='coerce')

clean_df = raw_with_dummies.dropna(subset=cols_to_clean).copy().reset_index(drop=True)

# Train Virtual Ground-Truth Simulator RF (uses ALL d_tot features)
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
print(f"Simulator Fit -> Train R^2: {r2_score(y_rf, y_pred_train):.4f} | RMSE: {np.sqrt(mean_squared_error(y_rf, y_pred_train)):.3f} ton/ha")

# Separate Output & Plot Directories for Offline Sample-Size Scaling
output_dir = os.path.join(script_dir, "results_instant_evaluation")
plots_dir = os.path.join(script_dir, "plots_instant_evaluation")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

# Build Action Grid: 8^4 = 4,096 actions
n_pts_per_dim = 6
grids_1d = [
    np.linspace(clean_df[col].min(), clean_df[col].max(), n_pts_per_dim)
    for col in action_names
]
mesh = np.meshgrid(*grids_1d, indexing='ij')
action_pool = np.column_stack([g.ravel() for g in mesh])

action_min = np.array([clean_df[col].min() for col in action_names], dtype=float)
action_max = np.array([clean_df[col].max() for col in action_names], dtype=float)
action_range = np.where((action_max - action_min) > 1e-9, action_max - action_min, 1.0)

def minmax_normalize_actions(actions_real):
    return (actions_real - action_min) / action_range

action_pool_norm = minmax_normalize_actions(action_pool)

df_continuous_contexts_real = clean_df[continuous_context_names].values
df_cultivar_dummies_real = clean_df[cultivar_dummy_names].values

# ------------------------------------------------------------------------------
# 2. GP INFERENCE & CONSTANT LIAR FUNCTIONS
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
        else:
            log_sigma2_n = alpha_n + X_tr @ u_params[3:3 + d_s]
    else:
        alpha_n = u_params[3]
        if model_type == "Homoscedastic_CBO":
            log_sigma2_n = alpha_n.expand(X_tr.shape[0])
        else:
            log_sigma2_n = alpha_n + X_tr @ u_params[4:4 + X_tr.shape[1]]
    return torch.exp(torch.clamp(log_sigma2_n, min=-11.5, max=5.0))

def neg_lml(u_params, X_train, y_train, d_s, model_type):
    n = X_train.shape[0]
    d_tot = X_train.shape[1]

    sigma_p = torch.exp(torch.clamp(u_params[0], min=-6.0, max=6.0))

    if "Standard" in model_type:
        l_s = torch.exp(torch.clamp(u_params[1], min=-6.0, max=6.0))
        l_z = torch.tensor(1.0, device=X_train.device)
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

@torch.no_grad()
def select_constant_liar_batch(X_test, X_train, y_train, d_s, model_type, opt_params, batch_size_B, f_best, liar_strategy="mean"):
    """
    Selects a fixed-size batch of B candidates using the Constant Liar heuristic
    in standardized y space (Ginsbourger et al., 2010).
    Evaluates mu_sim across the FULL X_test action space at every inner step so
    previously chosen batch candidates remain part of the incumbent calculation.
    """
    if liar_strategy == "max":
        lie_val = torch.max(y_train)
    elif liar_strategy == "min":
        lie_val = torch.min(y_train)
    else:  # "mean" default
        lie_val = torch.mean(y_train)

    n_cands = X_test.shape[0]
    B_target = min(batch_size_B, n_cands)

    mu_true, std_true = gp_predict(X_train, y_train, X_test, d_s, model_type, opt_params)
    ei_true = compute_ei(mu_true, std_true, f_best)

    idx_1 = int(torch.argmax(ei_true).item())
    selected_indices = [idx_1]

    temp_X_train = torch.cat([X_train, X_test[idx_1].unsqueeze(0)])
    temp_y_train = torch.cat([y_train, lie_val.unsqueeze(0)])

    for _ in range(1, B_target):
        # Predict across the FULL candidate set X_test
        mu_sim, std_sim = gp_predict(temp_X_train, temp_y_train, X_test, d_s, model_type, opt_params)

        if "Standard" in model_type:
            f_best_inner = torch.max(temp_y_train)
        else:
            f_best_inner = torch.max(mu_sim)

        ei_sim = compute_ei(mu_sim, std_sim, f_best_inner)

        # Mask out already-selected batch indices ONLY when choosing the next point
        ei_sim[selected_indices] = -float('inf')
        idx_next_global = int(torch.argmax(ei_sim).item())

        selected_indices.append(idx_next_global)
        temp_X_train = torch.cat([temp_X_train, X_test[idx_next_global].unsqueeze(0)])
        temp_y_train = torch.cat([temp_y_train, lie_val.unsqueeze(0)])

    return selected_indices

# ------------------------------------------------------------------------------
# 3. SYNTHETIC CONTEXT & EMULATOR HISTORICAL DATA GENERATION
# ------------------------------------------------------------------------------
def sample_correlated_synthetic(df_real, n_samples=5000, rng=None):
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
    if rng is None:
        rng = np.random.default_rng(42)

    cont_synth = sample_correlated_synthetic(df_cont_real, n_samples=n_samples, rng=rng)
    n_real = len(df_cult_real)
    cult_sample_idx = rng.choice(n_real, size=n_samples, replace=True)
    cult_synth = df_cult_real[cult_sample_idx]
    return np.column_stack([cont_synth, cult_synth])

# ------------------------------------------------------------------------------
# 4. FIXED-HISTORY MULTI-CONTEXT SAMPLE-EFFICIENCY SCALING BENCHMARK
# ------------------------------------------------------------------------------
def run_instant_evaluation_benchmark(
    selected_methods=None,
    train_sizes=None,
    batch_size_B=5,
    liar_strategy="mean",
    noise_std=0.05,
    cl_max_steps=50,
    hist_seed=42
):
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

    if train_sizes is None:
        train_sizes = [4, 8, 12, 16, 20, 30, 40, 50, 75, 100]
    train_sizes = sorted(list(set(train_sizes)))
    max_N = max(train_sizes)

    print("\n=======================================================")
    print("Starting Fixed-History -> Multi-Context Offline Scaling Benchmark")
    print(f"Action Space ({d_s}D, Global Min-Max [0, 1]): {action_names}")
    print(f"Full Simulator Context Space ({d_z}D): {context_names}")
    print(f"GP Visible Context Space ({d_z_gp}D): {gp_context_names}")
    print(f"Methods: {methods}")
    print(f"Historical Training Sizes N: {train_sizes} (Fixed nested pool, seed={hist_seed})")
    print(f"Target Contexts: {cl_max_steps} | Batch Size B: {batch_size_B} | Liar: {liar_strategy} | Noise Std: {noise_std}")
    print("=======================================================\n")

    # 1. Reproduce the CL script's synthetic context pool and 50 evaluation contexts
    ctx_rng = np.random.default_rng(2026)
    n_synth_pool = max(5000, cl_max_steps * 10)

    df_contexts_synth = sample_synthetic_contexts_with_cultivar(
        df_continuous_contexts_real,
        df_cultivar_dummies_real,
        n_samples=n_synth_pool,
        rng=ctx_rng
    )

    shared_ctx_seq = ctx_rng.choice(
        len(df_contexts_synth),
        size=cl_max_steps,
        replace=False
    )

    n_contexts = len(shared_ctx_seq)  # 50 contexts
    Z_eval_contexts = df_contexts_synth[shared_ctx_seq]  # shape: (50, d_z)

    print(f"Loaded {n_contexts} CL evaluation contexts (indices: {shared_ctx_seq[:5]} ...)")

    pd.DataFrame(Z_eval_contexts, columns=context_names).to_csv(
        os.path.join(output_dir, f"Target_Evaluation_Contexts_{n_contexts}.csv"),
        index=False
    )

    pd.DataFrame({
        "Context_ID": np.arange(1, n_contexts + 1),
        "Step": np.arange(1, cl_max_steps + 1),
        "Context_Index": shared_ctx_seq
    }).to_csv(
        os.path.join(output_dir, "Reproduced_CL_Context_Sequence.csv"),
        index=False
    )

    # 2. Precompute noise-free ground-truth yields & oracle y*(z_c) for each of the 50 contexts
    target_true_yields_all = np.zeros((n_contexts, action_pool.shape[0]), dtype=np.float64)
    y_star_targets = np.zeros(n_contexts, dtype=np.float64)
    best_oracle_actions = np.zeros((n_contexts, d_s), dtype=np.float64)

    X_rf_target = np.empty((action_pool.shape[0], d_tot), dtype=np.float64)
    X_rf_target[:, :d_s] = action_pool

    for c_i in range(n_contexts):
        for col_i in range(d_z):
            X_rf_target[:, d_s + col_i] = Z_eval_contexts[c_i, col_i]

        rf_target_df = pd.DataFrame(X_rf_target, columns=feature_names)
        y_true_c = rf_sim.predict(rf_target_df)
        target_true_yields_all[c_i] = y_true_c

        best_idx_c = int(np.argmax(y_true_c))
        y_star_targets[c_i] = float(y_true_c[best_idx_c])
        best_oracle_actions[c_i] = action_pool[best_idx_c]

    print(
        f"Mean Oracle Optimum across {n_contexts} contexts: "
        f"{np.mean(y_star_targets):.4f} ± {np.std(y_star_targets, ddof=1):.4f} ton/ha\n"
    )

    # 3. Pre-generate ONE fixed nested historical dataset (size max_N) shared across all contexts & models
    hist_rng = np.random.RandomState(hist_seed)
    act_idx = hist_rng.choice(len(action_pool), size=max_N, replace=True)
    ctx_idx = hist_rng.choice(len(df_contexts_synth), size=max_N, replace=True)

    A_full_real = action_pool[act_idx]
    A_full_norm = action_pool_norm[act_idx]
    Z_full_real = df_contexts_synth[ctx_idx]

    X_hist_df = pd.DataFrame(np.column_stack([A_full_real, Z_full_real]), columns=feature_names)
    y_full_clean = rf_sim.predict(X_hist_df)
    y_full_noisy = np.maximum(0.0, y_full_clean + hist_rng.normal(0.0, noise_std, size=max_N))

    all_summary_rows = []

    for m in methods:
        print(f"\n>>> Evaluating Policy: {m} (Batch B={batch_size_B}, Liar={liar_strategy}) across {n_contexts} contexts...")
        start_time = time.time()

        # Shape: (n_contexts, len(train_sizes)) -> variation across the 50 contexts
        lowest_regret_matrix = np.zeros((n_contexts, len(train_sizes)), dtype=np.float64)
        avg_regret_matrix = np.zeros((n_contexts, len(train_sizes)), dtype=np.float64)
        raw_records = []

        opt_params = None

        for n_idx, N in enumerate(train_sizes):
            torch.manual_seed(hist_seed + N)
            np.random.seed(hist_seed + N)

            A_train_norm = A_full_norm[:N]
            Z_train_real = Z_full_real[:N]
            y_train_raw = y_full_noisy[:N]

            if m == "Random":
                # Fixed random batch per N evaluated across all 50 target contexts
                shared_batch_indices = np.random.choice(len(action_pool_norm), batch_size_B, replace=False).tolist()
                batch_by_context = [shared_batch_indices for _ in range(n_contexts)]
            else:
                # Standardize contexts using the fixed N historical observations (no target context leakage)
                ctx_mean = np.mean(Z_train_real, axis=0)
                ctx_std = np.std(Z_train_real, axis=0, ddof=1)
                ctx_std_safe = np.where(ctx_std > 1e-9, ctx_std, 1.0)

                Z_train_std = ((Z_train_real - ctx_mean) / ctx_std_safe)[:, gp_ctx_indices]

                # Standardize noisy historical yields
                y_mean = float(np.mean(y_train_raw))
                y_std = max(float(np.std(y_train_raw, ddof=1)), 1e-6)
                y_train_std = (y_train_raw - y_mean) / y_std

                X_train_t = torch.tensor(
                    np.column_stack([A_train_norm, Z_train_std]),
                    dtype=torch.float64,
                    device=device
                )
                y_train_t = torch.tensor(y_train_std, dtype=torch.float64, device=device)

                # Fit GP hyperparameters ONCE on the fixed N historical observations
                opt_params = optimize_gp(X_train_t, y_train_t, d_s, m, prev_params=opt_params)

                if "Standard" in m:
                    # Standard BO ignores context, so its batch selection is identical across all 50 contexts
                    dummy_z = np.zeros((action_pool_norm.shape[0], d_z_gp), dtype=np.float64)
                    X_candidates_std_bo = torch.tensor(
                        np.column_stack([action_pool_norm, dummy_z]),
                        dtype=torch.float64,
                        device=device
                    )
                    f_best = torch.max(y_train_t)
                    shared_batch_indices = select_constant_liar_batch(
                        X_candidates_std_bo, X_train_t, y_train_t, d_s, m, opt_params,
                        batch_size_B, f_best, liar_strategy=liar_strategy
                    )
                    batch_by_context = [shared_batch_indices for _ in range(n_contexts)]
                else:
                    # Contextual BO conditions on each target context z_c
                    batch_by_context = []
                    for c_i in range(n_contexts):
                        z_target_real = Z_eval_contexts[c_i]
                        z_target_std = ((z_target_real - ctx_mean) / ctx_std_safe)[gp_ctx_indices]
                        z_target_rep = np.tile(z_target_std, (action_pool_norm.shape[0], 1))

                        X_candidates_t = torch.tensor(
                            np.column_stack([action_pool_norm, z_target_rep]),
                            dtype=torch.float64,
                            device=device
                        )
                        mu_cands, _ = gp_predict(X_train_t, y_train_t, X_candidates_t, d_s, m, opt_params)
                        f_best = torch.max(mu_cands)

                        c_batch = select_constant_liar_batch(
                            X_candidates_t, X_train_t, y_train_t, d_s, m, opt_params,
                            batch_size_B, f_best, liar_strategy=liar_strategy
                        )
                        batch_by_context.append(c_batch)

            # Evaluate selected batches across all 50 target contexts
            for c_i in range(n_contexts):
                batch_indices = batch_by_context[c_i]
                target_true_yields = target_true_yields_all[c_i]
                y_star_target = float(y_star_targets[c_i])

                batch_true_yields = target_true_yields[batch_indices]
                batch_regrets = np.maximum(0.0, y_star_target - batch_true_yields)

                lowest_simple_regret = float(np.min(batch_regrets))
                batch_avg_simple_regret = float(np.mean(batch_regrets))
                best_in_batch_pos = int(np.argmax(batch_true_yields))
                best_formula = action_pool[batch_indices[best_in_batch_pos]]

                lowest_regret_matrix[c_i, n_idx] = lowest_simple_regret
                avg_regret_matrix[c_i, n_idx] = batch_avg_simple_regret

                row = {
                    'Method': m,
                    'Context_ID': c_i + 1,
                    'Context_Index': int(shared_ctx_seq[c_i]),
                    'Train_Size_N': N,
                    'Batch_Size': len(batch_indices),
                    'Liar_Strategy': liar_strategy,
                    'Lowest_Simple_Regret': lowest_simple_regret,
                    'Batch_Avg_Simple_Regret': batch_avg_simple_regret,
                    'Best_Harvest_Yield': float(batch_true_yields[best_in_batch_pos]),
                    'Mean_Harvest_Yield': float(np.mean(batch_true_yields)),
                    'Oracle_Max_Yield': y_star_target
                }
                for a_i, a_name in enumerate(action_names):
                    row[f'Best_{a_name}'] = float(best_formula[a_i])
                raw_records.append(row)

            print(
                f"  N={N:3d} -> Mean Lowest Regret: {np.mean(lowest_regret_matrix[:, n_idx]):.4f} ± "
                f"{1.96 * np.std(lowest_regret_matrix[:, n_idx], ddof=1) / np.sqrt(n_contexts):.4f} (95% CI)"
            )
            gc.collect()

        elapsed = (time.time() - start_time) / 60.0

        # Save per-method raw records and context-by-N matrices
        df_raw = pd.DataFrame(raw_records)
        df_raw.to_csv(os.path.join(output_dir, f"Offline_Scaling_Raw_CL_{liar_strategy}_B{batch_size_B}_{m}.csv"), index=False)

        df_mat_low = pd.DataFrame(lowest_regret_matrix, columns=[f"N_{n}" for n in train_sizes])
        df_mat_low.insert(0, "Context_Index", shared_ctx_seq)
        df_mat_low.insert(0, "Context_ID", np.arange(1, n_contexts + 1))
        df_mat_low.to_csv(os.path.join(output_dir, f"Offline_Scaling_LowestRegret_Matrix_CL_{liar_strategy}_B{batch_size_B}_{m}.csv"), index=False)

        df_mat_avg = pd.DataFrame(avg_regret_matrix, columns=[f"N_{n}" for n in train_sizes])
        df_mat_avg.insert(0, "Context_Index", shared_ctx_seq)
        df_mat_avg.insert(0, "Context_ID", np.arange(1, n_contexts + 1))
        df_mat_avg.to_csv(os.path.join(output_dir, f"Offline_Scaling_AvgRegret_Matrix_CL_{liar_strategy}_B{batch_size_B}_{m}.csv"), index=False)

        # Compute summary stats (SE, 95% CI, Median, IQR) across the 50 target contexts
        for n_idx, N in enumerate(train_sizes):
            vals_low = lowest_regret_matrix[:, n_idx]
            vals_avg = avg_regret_matrix[:, n_idx]
            se_low = float(np.std(vals_low, ddof=1) / np.sqrt(n_contexts))
            se_avg = float(np.std(vals_avg, ddof=1) / np.sqrt(n_contexts))

            all_summary_rows.append({
                'Method': m,
                'Train_Size_N': N,
                'Num_Contexts': n_contexts,
                'Batch_Size': batch_size_B,
                'Liar_Strategy': liar_strategy,
                'Mean_Lowest_Regret': float(np.mean(vals_low)),
                'SD_Lowest_Regret': float(np.std(vals_low, ddof=1)),
                'SE_Lowest_Regret': se_low,
                'CI95_Lowest_Regret': 1.96 * se_low,
                'Median_Lowest_Regret': float(np.median(vals_low)),
                'Q25_Lowest_Regret': float(np.percentile(vals_low, 25)),
                'Q75_Lowest_Regret': float(np.percentile(vals_low, 75)),
                'Mean_Batch_Avg_Regret': float(np.mean(vals_avg)),
                'SD_Batch_Avg_Regret': float(np.std(vals_avg, ddof=1)),
                'SE_Batch_Avg_Regret': se_avg,
                'CI95_Batch_Avg_Regret': 1.96 * se_avg,
                'Median_Batch_Avg_Regret': float(np.median(vals_avg)),
                'Q25_Batch_Avg_Regret': float(np.percentile(vals_avg, 25)),
                'Q75_Batch_Avg_Regret': float(np.percentile(vals_avg, 75)),
            })

        print(f"Completed {m} in {elapsed:.2f} minutes.")

    pd.DataFrame(all_summary_rows).to_csv(
        os.path.join(output_dir, f"Offline_Scaling_Summary_CL_{liar_strategy}_B{batch_size_B}_All.csv"), index=False
    )
    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fixed-History Multi-Context Offline Scaling -> Single-Harvest Batch Benchmark")
    parser.add_argument(
        "--methods", nargs="+", default=None,
        help="Choices: Random, Standard_BO, Heteroscedastic_Standard_BO, Homoscedastic_CBO, Heteroscedastic_CBO"
    )
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[4, 8, 12, 16, 20, 30, 40, 50, 75, 100],
        help="Historical training set sizes N to evaluate"
    )
    parser.add_argument("--batch", type=int, default=3, help="Batch size B deployed at next harvest (default: 3)")
    parser.add_argument(
        "--liar", type=str, default="max", choices=["mean", "max", "min"],
        help="Constant Liar fantasy value strategy: mean (default), max, or min"
    )
    parser.add_argument("--noise", type=float, default=0.05, help="Emulator observation noise std (default: 0.05)")
    parser.add_argument(
        "--cl-steps", type=int, default=50,
        help="Number of target evaluation contexts (default: 50)"
    )
    parser.add_argument(
        "--hist-seed", type=int, default=42,
        help="Random seed for the fixed nested historical dataset (default: 42)"
    )

    args = parser.parse_args()
    run_instant_evaluation_benchmark(
        selected_methods=args.methods,
        train_sizes=args.sizes,
        batch_size_B=args.batch,
        liar_strategy=args.liar,
        noise_std=args.noise,
        cl_max_steps=args.cl_steps,
        hist_seed=args.hist_seed
    )