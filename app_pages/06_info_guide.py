"""Page 6: Application User Guide, Weekend Workflow & Model Reference."""

from __future__ import annotations

import inspect

import streamlit as st

from utils.bootstrap import ensure_local_artifacts_bootstrapped
from utils.state import get_config, init_session_state

init_session_state()
config = get_config()
ensure_local_artifacts_bootstrapped(config)

_card_kwargs: dict[str, object] = {"border": True}
if "height" in inspect.signature(st.container).parameters:
    _card_kwargs["height"] = "stretch"

with st.container(key="info_guide_css"):
    st.html(
        """
        <style>
        .st-key-info_guide_css {
            display: none !important;
        }
        [class*="st-key-info_card_"],
        [class*="st-key-info_card_"] > [data-testid="stVerticalBlock"] {
            display: flex !important;
            flex-direction: column !important;
            height: 100% !important;
        }
        [class*="st-key-info_card_"] > [data-testid="stVerticalBlock"] {
            flex: 1 1 auto !important;
        }
        [class*="st-key-info_card_"] > :has([data-testid="stPageLink"]),
        [class*="st-key-info_card_"] > [data-testid="stVerticalBlock"] > :has([data-testid="stPageLink"]) {
            margin-top: auto !important;
            padding-top: 0.35rem !important;
        }
        </style>
        """
    )

st.title(":material/info: M(L)GP user guide & reference")
st.caption(
    "How to operate the MotoGP ML pipeline across a Grand Prix weekend, interpret Monte Carlo probabilities, and get the best out of every page."
)

st.markdown("#### Guide section")
guide_section = st.segmented_control(
    "Guide section",
    options=[
        "Weekend workflow",
        "Pages & controls",
        "Model & math",
        "Cloud & troubleshooting",
    ],
    default="Weekend workflow",
    label_visibility="collapsed",
    key="info_guide_section",
)

if guide_section == "Weekend workflow":
    st.subheader(":material/calendar_month: Race weekend playbook")
    st.caption(
        "M(L)GP automatically adapts predictions to whichever sessions have already finished in the current Grand Prix weekend."
    )

    row1_l, row1_r = st.columns(2)
    with row1_l:
        with st.container(key="info_card_wf_1", **_card_kwargs):
            st.markdown("#### 1. Thu–Fri · Pre-Quali (`PRE_QUALIFYING`)")
            st.markdown(
                """
                - **Available signals:** Historical pace (`rider_last3_avg`, `rider_last5_avg`), circuit affinity, constructor trend, and DNF risk. Once Friday **FP1 / PR** finish and are ingested, `fp_avg_pos` and `pr_pos` also update.
                - **Starting grid:** Estimated automatically from each rider's recent 3 qualifying starts until Saturday qualifying runs.
                - **What to do:** Run **Ingestion** in **Orchestrator** if a previous GP (or Friday practice) finished, then check baseline odds in **Race simulator** and **Rider H2H**.
                """
            )
            st.page_link(
                "app_pages/01_orchestrator.py",
                label="Open Orchestrator",
                icon=":material/account_tree:",
            )

    with row1_r:
        with st.container(key="info_card_wf_2", **_card_kwargs):
            st.markdown("#### 2. Saturday morning · After Quali (`POST_QUALIFYING`)")
            st.markdown(
                """
                - **Available signals:** Official **Q1/Q2** starting grid (`grid_position`), Free Practice (`fp_avg_pos`), Practice (`pr_pos`), and `fp_vs_grid_delta`.
                - **Why this matters:** Unlocks right after Saturday morning qualifying and removes grid-estimation uncertainty for both **SPR** and **RAC**.
                - **What to do:** Run **Ingestion → Preprocessing → Features** in **Orchestrator** right after Q2 finishes, then inspect **Race simulator** and **Rider H2H** for Sprint and GP odds.
                """
            )
            st.page_link(
                "app_pages/05_rider_comparison.py",
                label="Compare riders in H2H",
                icon=":material/compare_arrows:",
            )

    row2_l, row2_r = st.columns(2)
    with row2_l:
        with st.container(key="info_card_wf_3", **_card_kwargs):
            st.markdown("#### 3. Saturday afternoon · After Sprint (`POST_SPRINT`)")
            st.markdown(
                """
                - **Available signals:** Official Q1/Q2 grid, Free Practice pace, plus Saturday Sprint finishing order (`sprint_pos_same_weekend`).
                - **Why this matters:** Same-weekend Sprint finish is one of the strongest indicators of Sunday `RAC` race pace.
                - **What to do:** Run **Ingestion → Preprocessing → Features** (or **Run full pipeline** with `--retrain` off if models are fresh, or on to include Saturday data), then simulate Sunday's **RAC** in **Race simulator**.
                """
            )
            st.page_link(
                "app_pages/04_race_simulator.py",
                label="Simulate Sunday RAC",
                icon=":material/flag:",
            )

    with row2_r:
        with st.container(key="info_card_wf_4", **_card_kwargs):
            st.markdown("#### 4. Sunday evening · Review (`Historical backtest`)")
            st.markdown(
                """
                - **Available signals:** Full official race classification and actual DNF retirements.
                - **What to do:** Fetch the completed GP via **Orchestrator**, then switch **Race simulator** to **Historical backtest** to compare predicted vs actual winner, podium overlap (`/ 3`), and finisher MAE.
                - **Tip:** For strict out-of-sample auditing on recent seasons, toggle off `--full` in **Model training** temporarily so you don't evaluate on data the final bundle already saw.
                """
            )
            st.page_link(
                "app_pages/03_model_training.py",
                label="Check Model training",
                icon=":material/model_training:",
            )

    with st.container(border=True):
        st.markdown("#### :material/tips_and_updates: Practical best practices")
        b1, b2, b3 = st.columns(3)
        with b1:
            st.markdown(
                """
                **Weather & chaos (`σ` multiplier)**
                - Keep `Dry` + `1.0x σ` for normal weekends.
                - Switch to `Wet / Rain` and try `1.15x–1.30x σ` for rain or flag-to-flag races so tail probabilities (`Win %` for mid-pack wet specialists) widen realistically.
                """
            )
        with b2:
            st.markdown(
                """
                **What-If grid overrides**
                - Use the **What-If starting grid & sprint override editor** when a rider takes a post-qualifying grid penalty, withdraws injured, or crashes early in Sprint.
                - Edit `grid_position`, `sprint_pos_same_weekend`, `fp_avg_pos`, or `pr_pos` — simulations update automatically.
                """
            )
        with b3:
            st.markdown(
                """
                **Simulation precision**
                - `10,000` simulations is fast and accurate to within ~0.3–0.5%.
                - Bump to `25,000` or `50,000` before exporting final CSV/Excel odds or settling tight **Rider H2H** matchups.
                """
            )

elif guide_section == "Pages & controls":
    st.subheader(":material/dashboard: Page-by-page guide")

    p_row1_l, p_row1_r = st.columns(2)
    with p_row1_l:
        with st.container(key="info_card_pg_1", **_card_kwargs):
            st.markdown("#### :material/flag: Race simulator")
            st.markdown(
                """
                - **Upcoming GP forecast:** Auto-detects the next unfinished event, lets you override circuit, session (`RAC` / `SPR`), weather (`Dry` / `Wet`), Monte Carlo runs (`1,000–50,000`), and noise `σ` multiplier (`0.5x–2.0x`).
                - **Podium & points strip:** Top 3 podium cards show grid position and projected places gained/lost (`▲` / `▼`), followed by `P4–P15` (points zone) and `P16+`.
                - **Historical backtest:** Select any completed GP from `dataset_ml.csv` to score predicted vs actual podiums and event MAE.
                """
            )
            st.page_link("app_pages/04_race_simulator.py", label="Go to Race simulator", icon=":material/flag:")

    with p_row1_r:
        with st.container(key="info_card_pg_2", **_card_kwargs):
            st.markdown("#### :material/compare_arrows: Rider H2H")
            st.markdown(
                """
                - **Direct duel odds:** Simulates **Rider A** vs **Rider B** across `N` Monte Carlo races using the exact same weather, `σ`, and upcoming weekend features as the Race simulator.
                - **4-way outcome breakdown:** Shows `Rider A beats B %`, `Rider B beats A %`, `Both DNF %` (neither finishes), and conditional average gap when both reach the flag.
                - **Telemetry comparison:** Side-by-side feature table (`grid`, `FP avg`, `PR`, rolling form, circuit avg, DNF risk) plus recent race form and track history charts.
                """
            )
            st.page_link("app_pages/05_rider_comparison.py", label="Go to Rider H2H", icon=":material/compare_arrows:")

    p_row2_l, p_row2_r = st.columns(2)
    with p_row2_l:
        with st.container(key="info_card_pg_3", **_card_kwargs):
            st.markdown("#### :material/model_training: Model training")
            st.markdown(
                """
                - **Hyperparameters:** Tune `Reg` (`max_iter`, `lr`, `max_depth`) for finishing pace and `DNF` (`max_iter`, `lr`, `max_depth`, `min_leaf`, `L2 reg`) for crash probability calibration.
                - **Train on 100% after validation (`--full`):** Measures honest MAE, `σ`, ROC-AUC, and Brier Score on the validation split first, then retrains final `.pkl` bundles on all seasons for production predictions.
                - **Diagnostics:** Inspect validation vs test splits, actual-vs-predicted scatter, and permutation feature importance.
                """
            )
            st.page_link("app_pages/03_model_training.py", label="Go to Model training", icon=":material/model_training:")

    with p_row2_r:
        with st.container(key="info_card_pg_4", **_card_kwargs):
            st.markdown("#### :material/analytics: Data explorer")
            st.markdown(
                """
                - **Interactive filtering:** Slice `dataset_ml.csv`, `cleaned_sessions.csv`, or `events.csv` by season range, session (`RAC`/`SPR`), circuit, and riders.
                - **Visual charts:** Inspect `Grid vs finish` correlation, `Rider pace vs DNF` reliability profiles, and `Constructor trend` across seasons.
                - **Exports:** Download any filtered slice directly as CSV or Excel (`.xlsx`).
                """
            )
            st.page_link("app_pages/02_data_explorer.py", label="Go to Data explorer", icon=":material/analytics:")

    with st.container(border=True):
        st.markdown("#### :material/account_tree: Orchestrator")
        st.markdown(
            """
            - **Run full pipeline (`Steps 1 → 4`):** Downloads new data from MotoGP PulseLive API (`ingestion.py`), cleans grids (`preprocessing.py`), builds leak-free features (`features.py`), and optionally retrains models (`train.py`).
            - **Rebuild without new API calls (`Steps 2 → 3 → 4`):** Fast local/cloud rebuild directly from `data/raw/`.
            - **Granular controls & logs:** Run any single step independently, inspect file sizes/timestamps in **Artifact inventory**, or download execution logs.
            """
        )
        st.page_link("app_pages/01_orchestrator.py", label="Go to Orchestrator", icon=":material/account_tree:")

elif guide_section == "Model & math":
    st.subheader(":material/psychology: How predictions & metrics work")

    with st.container(border=True):
        st.markdown("#### :material/schema: Two-stage ML + Monte Carlo architecture")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                """
                **1. Pace Regressor (`pred_pos`)**
                - Uses `HistGradientBoostingRegressor` trained **only on classified finishers (`is_dnf == 0`)**.
                - Past crashes (`position_cleaned = 25`) are excluded from rolling pace averages so a fast rider who crashed last week isn't artificially slowed down.
                """
            )
        with m2:
            st.markdown(
                """
                **2. DNF Classifier (`dnf_prob`)**
                - Uses `HistGradientBoostingClassifier` trained on all starters to estimate crash/retirement probability.
                - Combines rider recent DNF rate (`last5`/`last10`), `clean_finish_streak`, track-specific `circuit_dnf_rate`, `is_wet`, and `fp_vs_grid_delta`.
                """
            )
        with m3:
            st.markdown(
                """
                **3. Monte Carlo Engine (`simulate_race`)**
                - Runs `N` parallel races (`10,000` default).
                - Samples pace `pred_pos + N(0, σ)` and Bernoulli crash `U(0,1) < dnf_prob` independently per rider, then ranks everyone head-to-head inside every simulated race.
                """
            )

    with st.container(border=True):
        st.markdown("#### :material/analytics: Reading model & simulation metrics")
        st.markdown(
            """
            | Metric | Where shown | Meaning & target |
            | :--- | :--- | :--- |
            | **Val / Test MAE** | Model training | Average position error among finishers (`is_dnf == 0`). Lower is better (~2.3–2.6 pos is strong in MotoGP). |
            | **Residual `σ`** | Model training & Simulator | Standard deviation of prediction errors on the validation split. Sets realistic race-to-race randomness in Monte Carlo. |
            | **DNF ROC-AUC** | Model training | How well the classifier ranks high-risk vs safe riders (`0.50` = random guess, higher is better). |
            | **DNF Brier Score** | Model training | Calibration error of `dnf_prob` (`0.00` = perfect probability calibration; lower is better). |
            | **Podium hits (`/ 3`)** | Model training & Backtest | Overlap between projected Top 3 and actual podium finishers. |
            | **Win / Podium / Top 10 %** | Race simulator | Share of `N` simulated races where a rider finishes P1, P1–P3, or P1–P10 after accounting for crash risk. |
            """
        )

    with st.container(border=True):
        st.markdown("#### :material/verified: Why `--full` (`Train on 100% after validation`) exists")
        st.markdown(
            """
            1. **Honest evaluation first:** `src/train.py` automatically holds out the second-latest season (`Validation`) and latest season (`Test`) to measure generalization and compute an unbiased **Residual `σ`**.
            2. **Production retrain second:** With `--full` enabled, `train_models()` refits both the regressor and classifier on **100% of available seasons** using those validated hyperparameters while preserving the honest validation `σ`.
            3. **Result:** Predictions for the upcoming GP reflect the very latest rider-manufacturer pairings and current-season form instead of stopping at `Val - 1`.
            """
        )

else:
    st.subheader(":material/cloud_done: Streamlit Cloud & troubleshooting")

    with st.container(border=True):
        st.markdown("#### :material/deployed_code: How cloud deployment & auto-bootstrap work")
        st.markdown(
            """
            - **Lightweight GitHub repo:** Only `data/raw/*.csv` and Python source files are tracked on GitHub — derived `data/processed/` CSVs and `models/*.pkl` binaries do not need to be committed.
            - **Cold-start auto-bootstrap:** Whenever Streamlit Cloud starts on a fresh container where `dataset_ml.csv` or `models/*.pkl` are missing, `utils/bootstrap.py` automatically runs **Steps 2 → 3 → 4** (`preprocessing` → `features` → `train --full`) using `data/raw/`, with zero external API calls.
            - **Updating after a new real-world GP:** Run **Step 1 (`src/ingestion.py`)** in **Orchestrator** locally, then push the updated `data/raw/*.csv` files to GitHub so every cloud session starts with the latest race results.
            """
        )

    with st.expander("Why did predictions change after clicking 'Train & evaluate models'?", expanded=False):
        st.markdown(
            """
            Auto-bootstrap only runs when `dataset_ml.csv` or `models/*.pkl` are missing. If `.pkl` bundles already existed on disk from an earlier run (for example, trained without `--full` or before a data/code update), opening the app loads those existing files. Clicking **Train & evaluate models** overwrites them using your active hyperparameters and **Bundle mode** (`Full 100% (--full)`).
            """
        )

    with st.expander("How do I force a completely fresh rebuild on Streamlit Cloud?", expanded=False):
        st.markdown(
            """
            - **Fastest in-app option:** Go to **Orchestrator** and click **Rebuild without new API calls (Step 2 → 3 → 4)** to regenerate `cleaned_sessions.csv`, `dataset_ml.csv`, and `models/*.pkl` from `data/raw/`.
            - **Full container reset:** Click **Manage app → Reboot app** in the bottom-right corner of Streamlit Cloud to clear temporary files and trigger a clean cold-start bootstrap.
            """
        )

    with st.expander("Why is `sprint_pos_same_weekend` empty or NaN?", expanded=False):
        st.markdown(
            """
            `sprint_pos_same_weekend` applies only to Sunday **RAC** predictions once Saturday afternoon's **SPR** session has completed (`POST_SPRINT` state). Before Saturday's Sprint (`PRE_QUALIFYING` / `POST_QUALIFYING`), it stays `NaN` (handled natively by `HistGradientBoosting`) unless you enter custom values in the **What-If starting grid & sprint override editor**.
            """
        )

    with st.expander("CLI equivalents (`src/*.py`)", expanded=False):
        st.code(
            "\n".join(
                [
                    "python src/ingestion.py           # Step 1: Fetch API -> data/raw/",
                    "python src/preprocessing.py       # Step 2: Clean & Q1/Q2 grid -> data/processed/cleaned_sessions.csv",
                    "python src/features.py            # Step 3: Leak-free features -> data/processed/dataset_ml.csv",
                    "python src/train.py --full        # Step 4: Validate sigma & train on 100% -> models/*.pkl",
                    "python src/simulation.py          # Step 5: CLI Monte Carlo forecast for upcoming GP",
                    "python src/complete_process.py --retrain",
                ]
            ),
            language="bash",
        )
