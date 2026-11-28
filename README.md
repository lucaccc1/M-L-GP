# 🏍️ M-L-GP — MotoGP Race Predictor & Monte Carlo Simulator

A hybrid Machine Learning and Monte Carlo simulation pipeline for predicting MotoGP Sprint (`SPR`) and Grand Prix (`RAC`) race outcomes. The system automatically ingests live session results across a race weekend, adapts predictions dynamically to the current weekend phase (`PRE_QUALIFYING`, `POST_QUALIFYING`, `POST_SPRINT`), and combines gradient-boosted tabular models with a 10,000-iteration stochastic race simulator to output calibrated win, podium, and top-10 probabilities.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)


## Architecture & Methodology

### 1. Automated End-to-End Data Pipeline (`src/complete_process.py`)
Before inference, the pipeline synchronizes incrementally with the latest official MotoGP PulseLive API session data (`FP`, `PR`, `Q`, `SPR`, `RAC`), cleans raw classifications, reconstructs Q1/Q2 starting grids, and recomputes strictly chronological (`.shift(1)` leak-free) rider, constructor, practice, and circuit features. Depending on which sessions have already been completed for the upcoming Grand Prix, the simulator automatically detects the weekend state (`PRE_QUALIFYING`, `POST_QUALIFYING`, or `POST_SPRINT`) and injects real practice pace, qualifying grids, and Sprint results into the feature matrix.

### 2. Decoupled Two-Stage Modeling & Monte Carlo Simulation
MotoGP race outcomes are governed by two distinct processes: **mechanical/crash attrition (DNF)** and **relative race pace among finishers**. Modeling both with a single target introduces severe target distortion; this pipeline decouples them with dedicated model bundles for **Sprint (`SPR`)** and **Grand Prix (`RAC`)** (`models/model_spr.pkl` & `models/model_rac.pkl`):

1. **DNF Probability Estimator (`HistGradientBoostingClassifier`):**
   * Predicts the probability of retirement (`is_dnf == 1`) conditioned on rider reliability (`dnf_ratio_last5`, `dnf_ratio_last10`, `clean_finish_streak`), constructor history, track-specific `circuit_dnf_rate`, weather (`is_wet`), and `fp_vs_grid_delta`.
   * Heavily regularized (`max_iter=75`, `learning_rate=0.015`, `max_depth=2`, `min_samples_leaf=60`, `l2_regularization=5.0`) to prevent overfitting to high-variance racing incidents and preserve well-calibrated baseline attrition probabilities.
2. **Finisher Pace Regressor (`HistGradientBoostingRegressor`):**
   * Trained exclusively on classified finishers (`is_dnf == 0`) with conservative tree depth and learning rate (`max_iter=300`, `learning_rate=0.03`, `max_depth=3`) to capture structural pace signals (qualifying grid, `FP`/`PR` pace, same-weekend Sprint finish for `RAC`, rolling rider form excluding prior DNFs, and constructor/circuit strength) without chasing noise.
   * Supports `--full` production training (`python src/train.py --full`), which first evaluates the chronological split to estimate an unbiased validation residual dispersion ($\sigma_{\text{res}}$) and then retrains the final `reg` and `clf` models on 100% of available seasons.
3. **Monte Carlo Race Simulator (`n_sims = 10,000` default, configurable `1,000–50,000`):**
   * For each simulated race, riders sample a latent finishing score `y_i ~ N(μ_i, (σ_res * α)^2)` (with `std_dev_multiplier` `α = 1.0` by default) and undergo independent Bernoulli DNF sampling based on their predicted `dnf_prob`.
   * Retired riders drop behind all surviving finishers, and everyone is ranked head-to-head inside every simulation to yield empirical distributions for **Win %**, **Podium %**, and **Top 10 %**.


## Out-of-Sample Evaluation & Calibration

Evaluated chronologically using the dynamic temporal split (**2025 as Validation** and **2026 as strict Out-of-Sample Test**, exported to `models/training_metrics.json` for `RAC`):

| Metric | Validation (2025) | Out-of-Sample Test (2026) | Notes |
| :--- | :---: | :---: | :--- |
| **Finisher MAE** | `2.65` pos | **`2.38` pos** | Improves out-of-sample; zero regressor overfitting |
| **Residual Std Dev ($\sigma_{\text{res}}$)** | `3.43` | **`3.01`** | Validation $\sigma_{\text{res}}$ is used as latent noise scale in Monte Carlo sampling |
| **Avg. Podiums Guessed** | `1.86 / 3` | **`1.62 / 3`** | High precision in a high-variance motorsport domain |
| **DNF ROC-AUC** | `0.565` | **`0.572`** | Captures systematic risk while respecting crash stochasticity |
| **DNF Brier Score** | — | **`0.150`** | Strong probability calibration under heavy L2 regularization |
| **Monte Carlo Simulations** | `10,000` | `10,000` | `std_dev_multiplier = 1.0` |

Model page preview:

![Streamlit Model Dashboard](assets/model.png)

## Interactive Web Application (Streamlit)

The multi-page Streamlit dashboard (`app.py` + `app_pages/`) provides phase-aware race projections, interactive What-If grid/sprint overrides, 1v1 rider duels, historical backtesting, hyperparameter diagnostics, data exploration, and automatic cold-start bootstrap from `data/raw/` (`utils/bootstrap.py`).

- **Race Simulator & Backtest:** `PRE_QUALIFYING` / `POST_QUALIFYING` / `POST_SPRINT` projections, Dry/Wet scenario toggle, What-If grid editor, CSV/Excel exports, and per-GP historical backtest.
- **Rider Head-to-Head (`H2H`):** Direct 1v1 Monte Carlo duel odds (`A beats B %`, `B beats A %`, `Both DNF %`), conditional finish gap, and telemetry/form comparison.
- **Model Training & Diagnostics:** Hyperparameter tuning, `--full` production retrain toggle, validation vs. test benchmarks, actual-vs-predicted scatter, and permutation feature importance.
- **Data Explorer & Orchestrator:** Interactive dataset/chart slicing plus one-click end-to-end (`Steps 1 → 4`) or zero-API local rebuild (`Steps 2 → 3 → 4`), alongside a built-in **Info** user guide.

Race Simulator page preview:

![Streamlit Race Dashboard](assets/simulation.png)

## CLI Pipeline & Simulation Example

Running `complete_process.py` followed by `simulation.py` ingests the latest weekend sessions (`FP`, `PR`, `Q`, `SPR`), updates features, automatically detects the `POST_SPRINT` state, and simulates the main race (`RAC`):

```text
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

```text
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

## Quickstart

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/lucaccc1/M-L-GP.git
   cd M-L-GP
   pip install -r requirements.txt
   ```

2. **Ingest latest session data, compute features, and train RAC/SPR models:**
   ```bash
   python src/complete_process.py --retrain
   # Or run full-history production retrain after validation:
   python src/train.py --full
   ```

3. **Run the Monte Carlo race simulation:**
   ```bash
   python src/simulation.py
   ```

4. **Launch the Streamlit app** *(auto-bootstraps `dataset_ml.csv` and `--full` models from `data/raw/` if missing)*:
   ```bash
   streamlit run app.py
   ```
