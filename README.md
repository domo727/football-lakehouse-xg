# football-lakehouse-xg
# ⚽ Football xG Data Lakehouse & Interactive BI Dashboard

An end-to-end **Medallion Architecture Data Lakehouse** and **Expected Goals (xG) Machine Learning Pipeline** built with **Python, Parquet, DuckDB, dbt, Scikit-Learn, and Streamlit**. 

This project ingests **~620,000+ raw match events** across **179 international tournament matches** (**FIFA World Cup 2018**, **FIFA World Cup 2022**, and **UEFA Euro 2024**), engineers geometric shot and freeze-frame defender features in SQL, trains a calibrated xG probability classifier, and serves interactive pitch heatmaps, shot maps, and finishing leaderboards in a web dashboard.

---

## 🏗️ System Architecture

```text
┌───────────────────────────┐
│   StatsBomb Open Data     │  179 Matches | ~620,000+ Events | 4,540 Shots
│  (WC 2018, WC 2022, Euro) │
└─────────────┬─────────────┘
              │  src/ingestion/ingest_statsbomb.py
              ▼
┌───────────────────────────┐
│      BRONZE LAYER         │  Raw columnar storage (matches.parquet, events_full.parquet)
│     (Apache Parquet)      │  + Freeze-frame defender & goalkeeper geometry extraction
└─────────────┬─────────────┘
              │  dbt run (football_dbt/)
              ▼
┌───────────────────────────┐
│      SILVER LAYER         │  main.stg_shots (distance, angle, defender cone, context flags)
│    (dbt + DuckDB SQL)     │  main.stg_player_touches (passes, carries, receptions, shots)
└─────────────┬─────────────┘
              │  dbt run + src/ml/train_xg.py
              ▼
┌───────────────────────────┐
│   GOLD LAYER & ML SERVING │  main.mart_player_xg (player finishing & overperformance)
│   (DuckDB + Scikit-Learn) │  main.ml_shot_predictions + models/xg_model.joblib
└─────────────┬─────────────┘
              │  streamlit run dashboard/app.py
              ▼
┌───────────────────────────┐
│   INTERACTIVE WEB APP     │  Tournament Leaderboards | KDE Pitch Heatmaps | Live xG Simulator
│   (Streamlit + Plotly)    │
└───────────────────────────┘

#Project structure
football-lakehouse-xg/
├── dashboard/
│   └── app.py                      # Streamlit interactive BI & ML web application
├── data/
│   ├── bronze/                     # Raw Parquet files (matches.parquet, events_full.parquet)
│   └── lakehouse.duckdb            # Embedded analytical database (Silver, Gold & ML tables)
├── football_dbt/
│   ├── models/
│   │   ├── silver/
│   │   │   ├── stg_shots.sql       # Geometric shot feature engineering & context flags
│   │   │   └── stg_player_touches.sql # Spatial touch/pass/carry coordinates for heatmaps
│   │   └── gold/
│   │       └── mart_player_xg.sql  # Aggregated player finishing & xG overperformance mart
│   └── dbt_project.yml
├── models/
│   └── xg_model.joblib             # Serialized Scikit-Learn preprocessing & xG pipeline
├── src/
│   ├── ingestion/
│   │   └── ingest_statsbomb.py     # StatsBomb API ingestion & freeze-frame geometry parser
│   └── ml/
│       └── train_xg.py             # Model training, evaluation & DuckDB prediction writer
├── .gitignore
├── requirements.txt
└── README.md

1. Clone the Repository & Activate Virtual Environment
git clone [https://github.com/domo727/football-lakehouse-xg.git](https://github.com/domo727/football-lakehouse-xg.git)
cd football-lakehouse-xg
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

2. Install Dependencies
pip install statsbombpy duckdb dbt-duckdb pandas pyarrow scikit-learn joblib streamlit plotly mplsoccer scipy

3. Run the End-to-End Pipeline
# 1. Ingest Bronze Parquet data (WC 2018, WC 2022, Euro 2024)
python src/ingestion/ingest_statsbomb.py

# 2. Materialize Silver & Gold models in DuckDB
cd football_dbt
dbt run
cd ..

# 3. Train the xG model and write predictions to DuckDB
python src/ml/train_xg.py

4. Launch the Web Dashboard
streamlit run dashboard/app.py