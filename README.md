# AeroRAGpipe
# AeroRAG-Pipe

**End-to-End Aviation Predictive Maintenance Pipeline, REST API & Grounded RAG Diagnostics Assistant**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/petalpearl/AeroRAG-Pipe/blob/main/AeroRAG_Pipe_v3.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0467DF)
![Gradio](https://img.shields.io/badge/Dashboard-Gradio-FF7C00)
![Dataset](https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20FD001-0B3D91)

AeroRAG-Pipe is a lightweight aviation fleet health-monitoring and troubleshooting platform built on the **NASA C-MAPSS (`FD001`)** turbofan jet engine dataset. Designed to reflect real-world aerospace maintenance workflows—such as fleet telemetry tracking, Daily Readiness Checks (DRC), and structured snag rectification—it integrates a **Pandas-to-SQLite ETL pipeline**, **multi-model Remaining Useful Life (RUL) benchmarking**, **typed FastAPI endpoints**, a **FAISS + Gemini RAG manual assistant**, and a **4-tab Gradio operations dashboard**.

---

## System Architecture

```mermaid
flowchart LR
    A["NASA C-MAPSS FD001<br/>train / test / RUL_FD001"] --> B["Pandas ETL<br/>Train-Only Sensor Selection<br/>5-Cycle Rolling Features"]
    B --> C["ML Benchmark<br/>RF vs XGBoost vs LightGBM<br/>Lowest-RMSE Auto-Select"]
    C --> D[("SQLite DB<br/>aerorag_nasa_v3.db<br/>fleet_telemetry")]
    E["Maintenance SOP<br/>AMM-72-00 Text Manual"] --> F["FAISS Vector Store<br/>all-MiniLM-L6-v2<br/>k=2 Retrieval"]
    D --> G["FastAPI REST API<br/>Parameterized SQL & CTEs"]
    F --> H["LangChain RAG Engine<br/>Gemini 2.5 Flash +<br/>FAISS Fallback"]
    H --> G
    G --> I["Gradio 4-Tab<br/>Operations Dashboard"]
```

---

## Key Features

- **Data Engineering & SQL Analytics:** Automatically downloads `train_FD001.txt`, `test_FD001.txt`, and ground-truth `RUL_FD001.txt`. Performs train-only active sensor filtering (`std() > 0.01`), computes 5-cycle rolling means per engine, and loads scored test-fleet telemetry into **SQLite** using context-managed connections, parameterized queries, and portable `ROW_NUMBER()` CTEs.
- **Automated ML Benchmarking:** Trains **Random Forest**, **XGBoost**, and **LightGBM** regressors against piecewise-linear RUL (capped at 125 cycles) and evaluates all three on the final observed cycle of all 100 test engines. Automatically promotes the lowest-RMSE model to serve predictions and operational alerts.
- **Grounded GenAI / RAG Assistant:** Splits a structured turbofan/simulator maintenance SOP (`DOC-REF: AMM-72-00`) into overlapping chunks, embeds them locally with `all-MiniLM-L6-v2`, indexes them in **FAISS**, and synthesizes concise troubleshooting checklists via **Gemini 2.5 Flash**. Includes a safe `try/except` fallback that returns raw retrieved SOP chunks if no API key is provided or an API error occurs.
- **REST API & Operations UI:** Exposes four typed **FastAPI** endpoints backed by Pydantic validation and surfaced through a 4-tab **Gradio** dashboard using object-oriented Matplotlib `Figure()` plotting to prevent pyplot memory buildup.

---

## Dataset & Health Thresholds

- **Source:** NASA Ames Prognostics Center of Excellence — **C-MAPSS Turbofan Engine Degradation Simulation (`FD001`)** (downloaded automatically at runtime from the public `mapr-demos/predictive-maintenance` GitHub mirror).
- **Schema:** Engine ID (`unit_id`), flight cycle (`cycle`), 3 operational settings (`op_1`–`op_3`), and 21 sensor channels (`s1`–`s21`) across 100 run-to-failure training engines and 100 mid-life test engines.
- **Feature Engineering:** Target RUL on `train_FD001` is clipped at **125 cycles**. Active sensors are selected strictly on the training set before computing a 5-cycle rolling mean (`min_periods=1`) per engine.

| Operational Status | Predicted RUL Range | Maintenance Action Tier |
| :--- | :--- | :--- |
| `CRITICAL` | `<= 25 cycles` | Ground / lockout, borescope HPC inspection, log technical handover snag |
| `WARNING` | `26 – 60 cycles` | Daily Readiness Check (DRC), trend monitoring, inspect sensors/filters |
| `NOMINAL` | `> 60 cycles` | Continue standard fleet telemetry monitoring |

---

## Model Benchmarking & Selection

All three models train on `train_FD001` active sensors plus their 5-cycle rolling means, and are evaluated against clipped `RUL_FD001` ground truth (`0–125` cycles) on the final observed cycle of each test engine.

| Model | Hyperparameters | Role |
| :--- | :--- | :--- |
| **Random Forest** (`RandomForestRegressor`) | `n_estimators=100, max_depth=14, random_state=42` | Robust ensemble baseline requiring no feature scaling |
| **XGBoost** (`XGBRegressor`) | `n_estimators=120, max_depth=5, learning_rate=0.05, random_state=42` | Gradient-boosted trees for non-linear degradation patterns |
| **LightGBM** (`LGBMRegressor`) | `n_estimators=120, max_depth=6, learning_rate=0.05, random_state=42` | Fast histogram-based boosting over tabular rolling features |

**Metrics Tracked & Auto-Selection:**
- **RMSE (cycles):** Primary selection metric (penalizes large misses in remaining life estimation).
- **MAE (cycles):** Average absolute prediction error in flight cycles.
- **$R^2$ Score:** Variance explained across the test fleet.
- **Status Accuracy (%):** Exact match rate on `CRITICAL` / `WARNING` / `NOMINAL` triage alerts.

The lowest-RMSE model is automatically selected at runtime, displayed in **Tab 4: Model Benchmark**, and exposed via `GET /api/v1/models/benchmark`.

---

## API Reference (FastAPI v3.0)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/predict` | Returns latest observed cycle, predicted RUL, triage status, and active model for a given `unit_id` (`404` if missing). |
| `GET` | `/api/v1/fleet/critical` | Runs a `ROW_NUMBER()` CTE over `fleet_telemetry` to return the top 15 lowest-RUL engines in the fleet. |
| `GET` | `/api/v1/models/benchmark` | Returns the active deployed model name and full `FD001` test-set comparison metrics. |
| `POST` | `/api/v1/rag/troubleshoot` | Queries FAISS (`k=2`) and Gemini 2.5 Flash (with raw-chunk fallback) to return grounded SOP steps. |

### Example Request & Response Schema

```json
// POST /api/v1/predict
{
  "unit_id": 34
}

// Example response schema
{
  "unit_id": 34,
  "latest_cycle": 203,
  "predicted_rul_cycles": 18.4,
  "status": "CRITICAL",
  "active_model": "XGBoost"
}
```

```json
// POST /api/v1/rag/troubleshoot
{
  "query": "HPC outlet temperature s3 rising and RUL dropped below 25 cycles. What is the rectification procedure?"
}
```

---

## Dashboard Walkthrough

1. **Engine Diagnostics:** Interactive slider (Test Engines `1–100`) triggering `/api/v1/predict` with a formatted diagnostic summary and live **HPC Outlet Temperature (`s3`)** degradation plot.
2. **Fleet Critical Alerts (SQL):** Queries the SQLite fleet database via `/api/v1/fleet/critical` to display the 15 most urgent engines sorted by predicted RUL.
3. **AI Maintenance RAG Assistant:** Accepts free-text snag or fault descriptions and returns step-by-step checklists grounded in `AMM-72-00` SOP sections (HPC degradation, preventive maintenance, and sensor fault isolation / DRC).
4. **Model Benchmark:** Displays the live `FD001` test-set comparison table (`RMSE`, `MAE`, `R²`, `Status Accuracy %`) and highlights the auto-selected deployed model.

*(Attach screenshots of Tab 1, Tab 3, and Tab 4 here via the GitHub README editor or store them under `assets/`.)*

---

## Quickstart (Google Colab)

1. Click the **Open in Colab** badge at the top of this README (or open `AeroRAG_Pipe_v3.ipynb` manually).
2. *(Optional — enables Gemini 2.5 Flash synthesis in Tab 3)* Open the **Secrets** panel (key icon) on the left sidebar of Colab, add a secret named `GOOGLE_API_KEY` with a Google AI Studio key (`AIza...`), enable notebook access, and replace the placeholder line with:
   ```python
   from google.colab import userdata
   os.environ["GOOGLE_API_KEY"] = userdata.get("GOOGLE_API_KEY")
   ```
   Without a key, the RAG tab runs cleanly in local **FAISS Retrieval Mode**.
3. Run the notebook cell. It installs dependencies, fetches NASA `FD001`, benchmarks all three models, verifies the API via `TestClient`, and prints a public `gradio.live` link for the active session.

---

## Repository Structure

```text
AeroRAG-Pipe/
├── AeroRAG_Pipe_v3.ipynb   # End-to-end ETL, ML benchmark, FastAPI, RAG & Gradio app
└── README.md               # Project documentation & architecture overview
```

---

## Engineering Decisions & Design Refinements

- **Mid-Life Fleet Realism:** Trains on `train_FD001.txt` and scores `test_FD001.txt` against `RUL_FD001.txt`, replacing naive train-only querying where every engine ends at `RUL = 0`.
- **SQL Safety & Portability:** Uses parameterized `sqlite3` queries (`params=(...,)`), context managers to avoid leaked connections, and standard `ROW_NUMBER()` CTE syntax compatible with PostgreSQL and MySQL.
- **Reduced Leakage & Cleaner ML Pipeline:** Filters near-zero variance sensors exclusively on the training set and adds 5-cycle rolling averages per engine instead of relying only on isolated point-in-time snapshots.
- **Resilient RAG Integration:** Migrated embeddings to `langchain-huggingface`,

<img width="1872" height="863" alt="image" src="https://github.com/user-attachments/assets/a684a65a-69f2-45d8-9e12-d5e9e48c5520" />
<img width="1881" height="860" alt="image" src="https://github.com/user-attachments/assets/9522947a-3d14-4a65-82b6-6e1084650f7d" />
<img width="1867" height="852" alt="image" src="https://github.com/user-attachments/assets/079e77c1-654b-4cfb-b2ec-dc442378b38c" />
<img width="1870" height="867" alt="image" src="https://github.com/user-attachments/assets/6ff1584f-2c15-4c02-8f88-106b50ac0220" />
<img width="1738" height="565" alt="image" src="https://github.com/user-attachments/assets/ee0dbfe6-8aae-475a-acc5-6c03dbad9f05" />
