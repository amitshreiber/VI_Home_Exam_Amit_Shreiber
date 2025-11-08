# Churn Prediction Pipeline (Leakage-Safe)

A  pipeline for churn prediction that prevents temporal leakage by
enforcing an observation cutoff and a prediction horizon Δ. 
It loads multi-source behavioral data, engineers features at member level
, trains a CatBoost classifier, evaluates ROC-AUC / PR-AUC / Lift@K,
and exports a Top-N outreach list.

---

## Quick Start

```bash
# 1) Create a virtual env and install deps
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Run the full pipeline
python run_pipeline.py
```

---

## Outputs (written to `outputs/`)

- `top_n_outreach.csv` - prioritized members (`member_id`, `score`, `rank`)
- `cumulative_gain_chart.png` - cumulative gains curve
- `Executive Presentation.pptx` - executive deck for non-technical stakeholders
- Console logs - metrics (ROC-AUC, PR-AUC) and lift/gains table

### Project structure (key files)

```
.
├── config.py
├── run_pipeline.py
├── data_loader.py
├── data_processor.py
├── feature_engineer.py
├── datasets_splitter.py
├── model_trainer.py
├── evaluator.py
├── outreach_exporter.py
├── requirements.txt
└── outputs/
    ├── top_n_outreach.csv
    ├── cumulative_gain_chart.png
    └── Executive Presentation.pptx
```

---

## Datasets

The data combines three behavioral sources:

- **Web visits**
- **App sessions**
- **Insurance claims**

Each source is timestamped, enabling time-based feature generation and temporal splits.

Example date ranges (this run):

- Web visits: `2025-07-01 → 2025-07-14`
- App sessions: `2025-07-01 → 2025-07-14`
- Claims: `2025-07-01 → 2025-07-14`

---

## Features (high level)

All features are computed **after** filtering rows to `timestamp ≤ observation_end`.

- **Activity volume:** total visits/sessions/claims, unique active days
- **Recency:** days since last web visit, last app session, last claim
- **Temporal patterns:** early vs late period counts, time-of-day buckets
- **Rates and shares:** share of late activity, average per active day
- **Spans:** first→last event span (per source)
-

Recency is always computed as `observation_end − last_event_time` (days)
. No features use any data beyond `observation_end`.

---

## Leakage-free approach (concise)

1. Compute `T_now = max(timestamp)` across all sources.  
2. Set `observation_end = T_now − Δ`; drop all rows with `timestamp > observation_end`.  
3. Build all features and recencies relative to `observation_end` only.  
4. Split members by `signup_date` into train / eval / test and train the model.  
5. Evaluate (ROC-AUC, PR-AUC, lift/gains) and export the Top-N CSV.

---

## Files 

- `data_loader.py` - loading, validation, `get_time_now()` (defines `T_now`)
- `data_processor.py` - filters by `observation_end`, aggregates per member
- `feature_engineer.py` - recencies/rates computed vs `observation_end`
- `datasets_splitter.py` - temporal split by `signup_date` (train / eval / test)
- `model_trainer.py` - CatBoost training with early stopping
- `evaluator.py` - ROC/PR, Top-K/Lift, cumulative gains plot
- `outreach_exporter.py` - Top-N CSV export (ranked by score)

---

## Results (this run)

- ROC-AUC: 0.597
- Lift / Top-K (test):
  - 5% (N=73):  Precision 54.8%,  Recall 8.5%,  Lift 1.72×
  - 10% (N=147): Precision 46.9%,  Recall 14.6%, Lift 1.47×
  - 20% (N=295): Precision 43.1%,  Recall 26.9%, Lift 1.35×

## How I chose N

**k = 10%** - catch ~15% of churners. 
This gives a good balance - strong improvement while
avoiding the point where gains stop increasing much





