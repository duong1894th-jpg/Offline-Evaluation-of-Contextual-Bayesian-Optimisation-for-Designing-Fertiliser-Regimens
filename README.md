# Contextual Bayesian Optimisation (CBO) Benchmark for Fertiliser Regimen Design

This repository provides the offline benchmarking framework for evaluating **Contextual Bayesian Optimisation (CBO)** in designing inorganic fertiliser regimens using historical agronomic records from Rothamsted Research’s Broadbalk Winter Wheat Long-Term Experiment (1852–2022).

Conventional fertiliser management often relies on farmer intuition or generic regional guidelines, which limits productivity when recommendations fail to account for local soil and climatic variability. Although Bayesian Optimisation (BO) is well suited to sample-efficient agricultural experimentation, offline data-driven evaluations of its contextual extension remain scarce. This repository reconstructs a data-driven Random Forest (RF) yield emulator from historical observations and benchmarks **Standard BO (SBO)** and **CBO**—under both homoscedastic and heteroscedastic noise assumptions—against a **Random Policy (RP)**.

## Table of Contents

* [Project Overview](#project-overview)
* [Dataset](#dataset)
* [Methodology](#methodology)
  * [Random Forest Emulator](#random-forest-emulator)
  * [Bayesian Optimisation Frameworks](#bayesian-optimisation-frameworks)
  * [Evaluation Metrics](#evaluation-metrics)
* [Benchmark Scenarios](#benchmark-scenarios)
* [Key Findings](#key-findings)
* [Repository Structure](#repository-structure)
* [Installation](#installation)
* [Usage](#usage)
* [Limitations & Practical Considerations](#limitations--practical-considerations)
* [References](#references)

## Project Overview

To evaluate fertiliser recommendations offline—where the effect of a treatment under unseen environmental conditions is unknown—this project operates in two main stages:

1. **Emulator Construction:** A tuned Random Forest regressor is trained on historical yield, soil, and seasonal meteorological data to act as the response surface emulator $g(\text{fertilisers}, \text{contexts})$. Permutation importance is used to identify key environmental contexts for downstream optimisation.
2. **Offline Benchmarking:** Four BO variants and a Random Policy baseline are benchmarked across **50 synthetic environmental context sets** on an imaginary farm with **3 wheat cultivation plots** (batch size $B = 3$), using a discretised action pool of 5 inorganic fertilisers.

## Dataset

The analysis uses records from the **Broadbalk Winter Wheat** experiment at Rothamsted Research (West Common, Harpenden, United Kingdom), available via the [e-RA database](https://www.era.rothamsted.ac.uk/).

* **Raw Yield Records:** 14,305 plot observations spanning 1852–2022.
* **Matched & Cleaned Dataset:** **840 observations** combining yield, scheduled soil measurements (taken after harvest and before ploughing), and transformed meteorological data.
* **Fertiliser Inputs (Decision Variables, $\chi$):** Five inorganic fertilisers (kg/ha):
  * Nitrogen ($\text{N}$)
  * Phosphorus ($\text{P}$)
  * Potassium ($\text{K}$)
  * Sodium ($\text{Na}$)
  * Magnesium ($\text{Mg}$)
* **Environmental Features (Contexts, $\Gamma$):**
  * *Edaphic (soil)* properties measured pre-season.
  * *Meteorological* features (total sun hours, total rainfall, and average temperature) aggregated across four wheat growth milestones per season (October–August):
    1. Germination and seedling survival (October–November)
    2. Vernalisation (December–March)
    3. Panicle development (April–June)
    4. Grain filling (July)
  * *Cultivar* features: *Red Club, Squarehead's Master, Red Standard, Apollo, Hereward, Crusoe,* and *Zyatt*.

## Methodology

### Random Forest Emulator

* Implemented using `RandomForestRegressor` from `scikit-learn 1.5.0`.
* Hyperparameters are optimised via grid search with **five-fold cross-validation (CV)** minimising Root Mean Squared Error (RMSE).
* The dataset is split into **60% training**, **20% calibration**, and **20% test** subsets for adaptive **conformal prediction** to assess predictive reliability.
* **Permutation importance** ranks non-fertiliser features for context selection, and **2D Partial Dependence Plots (PDPs)** inspect fertiliser–context yield interactions.

### Bayesian Optimisation Frameworks

Each BO framework combines a **Gaussian Process (GP)** surrogate with an **Expected Improvement (EI)** acquisition function and **Constant Liar (CL)** batching (batch size $B = 3$, lie $L = \max(y)$):

$$
g(\chi, \Gamma) \sim \mathcal{GP}\!\left(\mu(\chi, \Gamma),\; K((\chi, \Gamma), (\chi', \Gamma'))\right)
$$

$$
y(\chi, \Gamma) = g(\chi, \Gamma) + \epsilon
$$

* **Kernel:** Radial Basis Function (RBF) kernel. For CBO, the covariance over controllable fertilisers $\chi$ is adjusted by the kernel over uncontrollable contexts $\Gamma$ via multiplication.
* **Acquisition Function (EI):**

  $$
  EI(X^*, C^* \mid O) = (\mu(X^*, C^* \mid O) - \text{incumbent} - \xi)\Phi(z) + \sigma(X^*, C^* \mid O)\phi(z)
  $$

  where $\text{incumbent}$ is $\max(y)$ for SBO and $\max(0, \mu(X^*, C^* \mid O))$ for CBO.
* **Benchmarked Policies (5 total):**
  1. **Homoscedastic SBO** (context-blind, constant noise variance)
  2. **Heteroscedastic SBO** (context-blind, input-dependent noise variance)
  3. **Homoscedastic CBO** (context-aware, constant noise variance)
  4. **Heteroscedastic CBO** (context-aware, input-dependent noise variance via a generalised linear model on $\log \sigma^2$)
  5. **Random Policy (RP)** (baseline selecting 3 random regimens per round)

### Synthetic Context Sequence & Action Pool

* **Context Generation:** 50 synthetic sets of continuous contextual features are generated using `GaussianMultivariate()` from `copulas 0.14.1` to preserve inter-feature correlations. Wheat cultivars are sampled uniformly with replacement.
* **Action Pool:** A discretised 5D grid where each fertiliser axis extends from $0$ to its maximum value in the original dataset with **6 evenly spaced levels**.

### Evaluation Metrics

Performance is measured via **simple regret** ($r_T$, ton/ha) and **cumulative regret** ($R_T$, ton/ha), tracked for both **lowest-in-batch** and **batch-average** selections:

$$
r_T = \max\!\left(0,\; \max_\chi g(\chi, C_T) - y_T\right), \qquad R_T = \sum_{i=1}^{T} r_i
$$

## Benchmark Scenarios

1. **Sequential Evaluation (50 iterative seasons):**
   * All models start with **5 initial observations**.
   * At each season, the framework recommends **3 fertiliser regimens** for the 3 plots.
   * Observed emulated yields are appended to the dataset, and the GP surrogate is updated iteratively.
2. **Instant Evaluation (Fixed historical dataset):**
   * Models are trained on fixed random subsets of size $N \in \{4, 8, 12, 16, 20, 30, 40, 50, 75, 100\}$.
   * Each model generates a one-shot batch of 3 recommendations across the 50 contexts without iterative updates.

## Key Findings

* **RF Emulator Performance:** Five-fold CV achieved $\text{RMSE} = 1.137 \pm 0.102$ ton/ha and $R^2 = 0.746 \pm 0.045$ (test $R^2 \approx 73.6\%$). Adaptive 90% conformal prediction intervals achieved **92.9% empirical coverage** on the test set, with wider intervals at higher predicted yields.
* **Sequential Evaluation:** Both CBO variants substantially outperformed SBO and RP, reducing cumulative lowest-in-batch regret to **~4.8–5.0 ton/ha** by season 50 (roughly 5.5–6× lower than baselines). **Homoscedastic CBO** maintained much lower batch-average cumulative regret (**~12 ton/ha**) than heteroscedastic CBO (**~39.5 ton/ha**), demonstrating superior whole-batch consistency.
* **Instant Evaluation:** Homoscedastic CBO rapidly reduced simple regret from **~0.65 ton/ha** to **~0.1 ton/ha** as historical data grew from $N=4$ to $N=16$. Very small datasets ($N=4$) caused EI overestimation due to an under-informed GP posterior. Above $N=75$, all BO frameworks converged toward zero regret.

## Repository Structure

```text
CBO_benchmark/
├── RF emulator/
│   ├── rf_utils.py                             # Shared data cleaning, splits, and RF helpers
│   ├── 01_tune_rf.py                           # Hyperparameter tuning (5-fold CV + OOB)
│   ├── 02_plot_best_rf.py                      # Best-model diagnostics and OOF metrics
│   ├── 03_permutation_importance.py            # Test-set permutation importance
│   ├── 04_partial_dependence.py                # 1D/2D partial dependence and ICE plots
│   └── 05_conformal_prediction.py              # Split and adaptive conformal prediction
├── execution/
│   ├── sequential_evaluation.py                # Iterative multi-season benchmark
│   ├── plot_results_sequential_evaluation.py   # Sequential evaluation plots
│   ├── instant_evaluation.py                   # Fixed historical dataset benchmark
│   └── plot_results_instant_evaluation.py      # Instant evaluation plots
├── consolidated.csv                            # Matched Broadbalk dataset (if included locally)
└── README.md
```

## Installation

Clone the repository and install the required Python packages (key versions used in this study include `scikit-learn==1.5.0` and `copulas==0.14.1`):

```bash
git clone https://github.com/<your-username>/CBO_benchmark.git
cd CBO_benchmark

# (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Random Forest (RF) Yield Emulator (`RF emulator/`)

Run the emulator pipeline sequentially from the repository root (`rf_utils.py` provides shared data cleaning, train/cal/test splitting, and model-building utilities). All scripts default to `--data "/Users/tranduong/Machine Learning/consolidated.csv"` and `--include-cultivar`.

1. **Tune hyperparameters (5-fold CV + OOB evaluation):**

   ```bash
   python "RF emulator/01_tune_rf.py" --data consolidated.csv
   ```

2. **Generate best-model diagnostics and OOF metrics:**

   ```bash
   python "RF emulator/02_plot_best_rf.py" --data consolidated.csv
   ```

3. **Compute permutation importance on the held-out test set:**

   ```bash
   python "RF emulator/03_permutation_importance.py" --data consolidated.csv
   ```

4. **Generate 1D/2D partial dependence and ICE plots:**

   ```bash
   python "RF emulator/04_partial_dependence.py" --data consolidated.csv
   ```

5. **Run split and adaptive conformal prediction on the test set:**

   ```bash
   python "RF emulator/05_conformal_prediction.py" --data consolidated.csv
   ```

*(Optional flags: pass `--no-include-cultivar` to exclude cultivar dummy variables, or `--out-dir <path>` to change the output directory.)*

### 2. Contextual Bayesian Optimisation Benchmarks (`execution/`)

1. **Sequential Evaluation benchmark (iterative multi-season updates):**

   ```bash
   python execution/sequential_evaluation.py
   ```

   **Plot sequential evaluation results:**

   ```bash
   python execution/plot_results_sequential_evaluation.py
   ```

2. **Instant Evaluation benchmark (fixed historical training sizes $N$):**

   ```bash
   python execution/instant_evaluation.py
   ```

   **Plot instant evaluation results:**

   ```bash
   python execution/plot_results_instant_evaluation.py --batch 3 --liar max
   ```

   *(Supported `--liar` options: `mean`, `max`, `min`.)*

## Limitations & Practical Considerations

* **Feature Selection:** Context selection used RF permutation importance scores (with magnesium importance as the threshold). Importance does not imply causality, and irrelevant/correlated features may distort GP covariance distances without agronomic domain validation.
* **Pre-season vs. Realised Weather:** While soil properties are measurable pre-season, seasonal weather features are only fully observed post-harvest. Practical deployment requires weather forecasts for recommendation generation and subsequent updates with *realised* conditions.
* **Unrecorded Factors:** Cultivar differences, irrigation, and pest pressure introduce variance not fully captured in historical data. CBO should therefore serve as a supplementary decision-support tool alongside agronomic judgement.

## References

* Hardy, Rolland L. 1971. ‘Multiquadric Equations of Topography and Other Irregular Surfaces’. Journal of Geophysical Research 76 (8): 1905–15. https://doi.org/10.1029/JB076i008p01905.
* Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
* Ginsbourger, D., Le Riche, R., & Carraro, L. (2010). Kriging is well-suited to parallelize optimization. In *Computational Intelligence in Expensive Optimization Problems*.
* Krause, A., & Ong, C. S. (2011). Contextual Gaussian process bandit optimization. *NeurIPS*.
* Perryman, S. A. M., et al. (2018). Rothamsted Long-term Experiments. <https://www.era.rothamsted.ac.uk/># Offline-Evaluation-of-Contextual-Bayesian-Optimisation-for-Designing-Fertiliser-Regimens
