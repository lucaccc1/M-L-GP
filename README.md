# 🏍️ M-L-GP - MotoGP Weekend Predictor

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://camo.githubusercontent.com/4cf7b487c62588bc776c60f65a3ec1705f1bb872657764c21725c7080d33d570/68747470733a2f2f696d672e736869656c64732e696f2f62616467652f507974686f6e2d332e31302532422d3337373641423f6c6f676f3d707974686f6e266c6f676f436f6c6f723d7768697465) [![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikit-learn&logoColor=white)](https://camo.githubusercontent.com/ccb381261caa4c0c855f7bcbd57964c51c18688c19c3d854f76bff9c55737ad0/68747470733a2f2f696d672e736869656c64732e696f2f62616467652f7363696b69742d2d6c6561726e2d486973744772616469656e74426f6f7374696e672d4637393331453f6c6f676f3d7363696b69742d6c6561726e266c6f676f436f6c6f723d7768697465) [![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://camo.githubusercontent.com/72f7c6214a3d11295a0e5072c1b847ae0b71e717fb2db5ceb98c94fdae19cb66/68747470733a2f2f696d672e736869656c64732e696f2f62616467652f46726f6e74656e642d53747265616d6c69742d4646344234423f6c6f676f3d73747265616d6c6974266c6f676f436f6c6f723d7768697465)

A hybrid Machine Learning and Monte Carlo simulation pipeline for predicting MotoGP Sprint (`SPR`) and Grand Prix (`RAC`) race outcomes. The system automatically ingests live session results across a race weekend, adapts predictions dynamically to the current weekend phase (`PRE_QUALIFYING`, `POST_QUALIFYING`, `POST_SPRINT`), and combines gradient-boosted tabular models with a 10,000-iteration stochastic race simulator to output calibrated win, podium, and top-10 probabilities.

**🔴 [Try the live demo](https://m-l-gp-a9tcmeva8ulhjuo2wtwipy.streamlit.app/)**

## What it does

- Ingests live MotoGP weekend data (FP, PR, Q, SPR, RAC) and detects the current race phase automatically
- Predicts DNF probability and finishing pace with two dedicated, leak-free gradient-boosted models
- Runs a 10,000-iteration Monte Carlo race simulator for calibrated Win / Podium / Top-10 probabilities
- Ships as an interactive multi-page Streamlit app: race simulator, rider head-to-head duels, model diagnostics, data explorer

## Quickstart

1. **Clone the repository and install dependencies:**

   ```
   git clone https://github.com/lucaccc1/M-L-GP.git
   cd M-L-GP
   pip install -r requirements.txt
   ```

2. **Ingest latest session data, compute features, and train RAC/SPR models:**

   ```
   python src/complete_process.py --retrain
   # Or run full-history production retrain after validation:
   python src/train.py --full
   ```

3. **Run the Monte Carlo race simulation:**

   ```
   python src/simulation.py
   ```

4. **Launch the Streamlit app** *(auto-bootstraps `dataset_ml.csv` and `--full` models from `data/raw/` if missing)*:

   ```
   streamlit run app.py
   ```

## Screenshots

Model page preview:

[![Streamlit Model Dashboard](assets/model.png)](assets/model.png)

Race Simulator page preview:

[![Streamlit Race Dashboard](assets/simulation.png)](assets/simulation.png)

## Architecture & Methodology

### 1. Automated End-to-End Data Pipeline (`src/complete_process.py`)

Before inference, the pipeline synchronizes incrementally with the latest official MotoGP PulseLive API session data (`FP`, `PR`, `Q`, `SPR`, `RAC`), cleans raw classifications, reconstructs Q1/Q2 starting grids, and recomputes strictly chronological (`.shift(1)` leak-free) rider, constructor, practice, and circuit features. Depending on which sessions have already been completed for the upcoming Grand Prix, the simulator automatically detects the weekend state (`PRE_QUALIFYING`, `POST_QUALIFYING`, or `POST_SPRINT`) and injects real practice pace, qualifying grids, and Sprint results into the feature matrix.

### 2. Decoupled Two-Stage Modeling & Monte Carlo Simulation

MotoGP race outcomes are governed by two distinct processes: **mechanical/crash attrition (DNF)** and **relative race pace among finishers**. Modeling both with a single target introduces severe target distortion; this pipeline decouples them with dedicated model bundles for **Sprint (`SPR`)** and **Grand Prix (`RAC`)** (`models/model_spr.pkl` & `models/model_rac.pkl`):

1. **DNF Probability Estimator (`HistGradientBoostingClassifier`):**
   - Predicts the probability of retirement (`is_dnf == 1`) conditioned on rider reliability (`dnf_ratio_last5`, `dnf_ratio_last10`, `clean_finish_streak`), constructor history, track-specific `circuit_dnf_rate`, weather (`is_wet`), and `fp_vs_grid_delta`.
   - Heavily regularized (`max_iter=75`, `learning_rate=0.015`, `max_depth=2`, `min_samples_leaf=60`, `l2_regularization=5.0`) to prevent overfitting to high-variance racing incidents and preserve well-calibrated baseline attrition probabilities.
2. **Finisher Pace Regressor (`HistGradientBoostingRegressor`):**
   - Trained exclusively on classified finishers (`is_dnf == 0`) with conservative tree depth and learning rate (`max_iter=300`, `learning_rate=0.03`, `max_depth=3`) to capture structural pace signals (qualifying grid, `FP`/`PR` pace, same-weekend Sprint finish for `RAC`, rolling rider form excluding prior DNFs, and constructor/circuit strength) without chasing noise.
   - Supports `--full` production training (`python src/train.py --full`), which first evaluates the chronological split to estimate an unbiased validation residual dispersion (σ_res) and then retrains the final `reg` and `clf` models on 100% of available seasons.
3. **Monte Carlo Race Simulator (`n_sims = 10,000` default, configurable `1,000–50,000`):**
   - For each simulated race, riders sample a latent finishing score `y_i ~ N(μ_i, (σ_res * α)^2)` (with `std_dev_multiplier` `α = 1.0` by default) and undergo independent Bernoulli DNF sampling based on their predicted `dnf_prob`.
   - Retired riders drop behind all surviving finishers, and everyone is ranked head-to-head inside every simulation to yield empirical distributions for **Win %**, **Podium %**, and **Top 10 %**.

## Out-of-Sample Evaluation & Calibration

Evaluated chronologically using the dynamic temporal split (**2025 as Validation** and **2026 as strict Out-of-Sample Test**, exported to `models/training_metrics.json` for `RAC`):

| Metric | Validation (2025) | Out-of-Sample Test (2026) | Notes |
| --- | --- | --- | --- |
| **Finisher MAE** | `2.65` pos | **`2.38` pos** | Improves out-of-sample; zero regressor overfitting |
| **Residual Std Dev (σ_res)** | `3.43` | **`3.01`** | Validation σ_res is used as latent noise scale in Monte Carlo sampling |
| **Avg. Podiums Guessed** | `1.86 / 3` | **`1.62 / 3`** | High precision in a high-variance motorsport domain |
| **DNF ROC-AUC** | `0.565` | **`0.572`** | Captures systematic risk while respecting crash stochasticity |
| **DNF Brier Score** | - | **`0.150`** | Strong probability calibration under heavy L2 regularization |
| **Monte Carlo Simulations** | `10,000` | `10,000` | `std_dev_multiplier = 1.0` |

## CLI Pipeline & Simulation Example

Running `complete_process.py` followed by `simulation.py` ingests the latest weekend sessions (`FP`, `PR`, `Q`, `SPR`), updates features, automatically detects the `POST_SPRINT` state, and simulates the main race (`RAC`):

```
$ python src/complete_process.py
starting the complete ingestion process...
1. ingestion...
seasons retrieved successfully
session results retrieved: FP (3f860f7e-8060-479e-98e9-4761ce828da9)
session results retrieved: PR (9e33e708-df60-48da-b92f-f20f9143474c)
session results retrieved: FP (b21297bc-37e6-4031-8975-f447b1dd28d8)
session results retrieved: Q (049fa824-94c2-4376-a4c7-a0019d168c36)
session results retrieved: Q (eb07f3f3-979e-4dbd-b04b-3a679744f981)
session results retrieved: SPR (d7a89423-9dfe-40c1-b374-5021c27c1906)
new session results saved successfully
2. preprocessing...
3. features...

$ python src/simulation.py
Prossimo GP: Circuit Ricardo Tormo (2026-11-27) | Stato rilevato: POST_SPRINT

=== Previsione RAC - Circuit Ricardo Tormo [POST_SPRINT] ===
           rider_name constructor_name  grid_position  sprint_pos_same_weekend  pred_pos  dnf_prob  win_pct  podium_pct  top10_pct
      Marco Bezzecchi          Aprilia              1                        1  2.713763  0.232963    24.28       50.35      74.80
         Marc Marquez           Ducati              2                       13  3.956506  0.228692    15.94       39.98      74.54
         Jorge Martin          Aprilia              5                        2  4.573671  0.234798    11.91       33.81      71.84
         Alex Marquez           Ducati              4                        6  4.833426  0.252171    10.19       30.10      68.57
Fabio Di Giannantonio           Ducati              6                        5  5.295553  0.223925     8.94       28.34      70.19
```

## Project Structure

```
├── assets/
├── data/
│   ├── raw/                      # PulseLive API CSVs (seasons, events, sessions, results)
│   └── processed/                # cleaned_sessions.csv & dataset_ml.csv (built locally/at startup)
├── models/
│   ├── model_rac.pkl             # Trained RAC bundle (reg, clf, std_dev)
│   ├── model_spr.pkl             # Trained SPR bundle (reg, clf, std_dev)
│   └── training_metrics.json     # Validation & Test benchmarks exported by the GUI
├── src/
│   ├── ingestion.py              # Incremental PulseLive MotoGP API downloader
│   ├── preprocessing.py          # Data cleaning & Q1/Q2 starting grid reconstruction
│   ├── features.py               # Chronological leak-free feature engineering
│   ├── train.py                  # Dynamic split training, evaluation & --full production mode
│   ├── simulation.py             # Phase-aware Monte Carlo race simulator CLI
│   └── complete_process.py       # End-to-end ingestion, preprocessing, features & optional --retrain
├── app_pages/                    # Multi-page Streamlit views (Simulator, H2H, Training, Explorer, Orchestrator, Info)
├── utils/                        # Streamlit config, state, bootstrap, charts, H2H math & pipeline adapter
├── app.py                        # Streamlit interactive GUI entrypoint
└── requirements.txt
```
