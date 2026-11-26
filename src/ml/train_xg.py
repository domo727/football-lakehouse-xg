from pathlib import Path
import duckdb
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DB_PATH = Path("data/lakehouse.duckdb")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

con = duckdb.connect(str(DB_PATH))
df = con.sql("SELECT * FROM main.stg_shots").df()
df["log_distance"] = np.log1p(df["distance_to_goal"])
df["dist_x_angle"] = df["distance_to_goal"] * df["shot_angle"]

num_features = [
    "distance_to_goal", "log_distance", "shot_angle", "dist_x_angle",
    "shot_x", "shot_y", "defenders_in_cone", "defenders_within_3m",
    "gk_dist_to_goal", "is_first_time", "is_one_on_one",
    "is_open_goal", "is_under_pressure",
]
cat_features = ["play_pattern", "shot_body_part", "shot_technique", "shot_type"]
features = num_features + cat_features

X = df[features]
y = df["is_goal"]

X_train, X_test, y_train, y_test, sb_train, sb_test = train_test_split(
    X, y, df["statsbomb_xg"], test_size=0.20, random_state=SEED, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_features),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_features),
])

models = {
    "LogisticRegression": Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
    ]),
    "CalibratedHGB": Pipeline([
        ("prep", preprocessor),
        ("clf", CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=30, l2_regularization=5.0, learning_rate=0.05, random_state=SEED),
            method="isotonic", cv=5
        )),
    ]),
}

print(f"Dataset: {len(df)} shots ({y.sum()} goals | {y.mean():.1%} conversion rate)\n")
print(f"{'Model':<24} | {'ROC-AUC':<8} | {'Brier Score (lower=better)'}")
print("-" * 62)
print(f"{'StatsBomb Benchmark':<24} | {roc_auc_score(y_test, sb_test):<8.4f} | {brier_score_loss(y_test, sb_test):.4f}")

best_name, best_pipe, best_brier = None, None, float("inf")
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    brier = brier_score_loss(y_test, probs)
    print(f"{name:<24} | {auc:<8.4f} | {brier:.4f}")
    if brier < best_brier:
        best_name, best_pipe, best_brier = name, pipe, brier

joblib.dump(best_pipe, MODEL_DIR / "xg_model.joblib")
df["model_xg"] = best_pipe.predict_proba(X)[:, 1]
con.execute("CREATE OR REPLACE TABLE main.ml_shot_predictions AS SELECT * FROM df")
con.close()
print(f"\nSaved best model ({best_name}) and updated main.ml_shot_predictions!")