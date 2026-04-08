# -*- coding: utf-8 -*-
"""
Multi-model training pipeline for TransferScout EPL adaptation prediction.

Strategy:
  1. Feature engineering — age_at_transfer, pre_transfer_trend, ratio features
  2. Tune XGBoost and LightGBM independently with Optuna (50 trials each)
  3. Baseline models: ElasticNet, Ridge, RandomForest
  4. Stacking ensemble: best 3 models as base, Ridge as meta-learner
  5. Pick best single model + stacking ensemble — save both
  6. Save metadata with all CV scores for comparison

Output:
  ml/model.json         — best single XGBoost model (for predict.py fallback)
  ml/ensemble.pkl       — stacking ensemble (primary model)
  ml/model_meta.json    — feature list, all CV scores, feature importances
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor, GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_FILE        = os.path.join(os.path.dirname(__file__), "transfer_dataset.csv")
MODEL_FILE       = os.path.join(os.path.dirname(__file__), "model.json")
ENSEMBLE_FILE    = os.path.join(os.path.dirname(__file__), "ensemble.pkl")
META_FILE        = os.path.join(os.path.dirname(__file__), "model_meta.json")
# Cross-league specific model (trained only on foreign→EPL transfers)
MODEL_CL_FILE    = os.path.join(os.path.dirname(__file__), "model_crossleague.json")
ENSEMBLE_CL_FILE = os.path.join(os.path.dirname(__file__), "ensemble_crossleague.pkl")
META_CL_FILE     = os.path.join(os.path.dirname(__file__), "model_meta_crossleague.json")

POSITION_MAP = {
    "GK":  "GK", "D": "D",
    "D M": "M", "M D": "M", "M": "M",
    "M F": "F", "F M": "F", "F": "F", "F S": "F", "S": "F",
}

BASE_FEATURE_COLS = [
    "pre_xg_per90", "pre_xa_per90", "pre_chain_per90", "pre_buildup_per90",
    "pre_npxg_per90", "pre_shots_per90", "pre_key_passes_per90",
    "pre_goals_per90", "pre_assists_per90", "pre_availability", "pre_games",
    "pre_trend", "pre_trend_available",
    "age_at_transfer",          # may be NaN — imputed to median
    "league_difficulty",
]

TARGET_COL = "post_chain_per90"
CV_FOLDS   = 5
OPTUNA_TRIALS = 60


# ─── Data preparation ─────────────────────────────────────────────────────────

def load_and_prepare(path):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows  |  age available: {df['age_at_transfer'].notna().sum()}"
          f"  |  trend available: {df['pre_trend_available'].sum()}")

    def _map_pos(raw):
        p = str(raw).strip()
        if p in POSITION_MAP:
            return POSITION_MAP[p]
        # Strip Understat "S" (Striker) sub-tokens and retry
        tokens = [t for t in p.split() if t != "S"]
        return POSITION_MAP.get(" ".join(tokens), "M") if tokens else "M"

    df["pos_group"] = df["position"].apply(_map_pos)
    pos_dummies = pd.get_dummies(df["pos_group"], prefix="pos", drop_first=True)
    df = pd.concat([df, pos_dummies], axis=1)
    pos_dummy_cols = list(pos_dummies.columns)

    feature_cols = BASE_FEATURE_COLS + pos_dummy_cols

    # Add ratio features — relative output per unit of involvement
    df["xg_chain_ratio"] = df["pre_xg_per90"] / (df["pre_chain_per90"].replace(0, np.nan))
    df["xa_chain_ratio"] = df["pre_xa_per90"] / (df["pre_chain_per90"].replace(0, np.nan))
    df["xg_xa_sum"]      = df["pre_xg_per90"] + df["pre_xa_per90"]
    ratio_cols = ["xg_chain_ratio", "xa_chain_ratio", "xg_xa_sum"]
    feature_cols = feature_cols + ratio_cols

    X_raw = df[feature_cols].astype(float)
    y     = df[TARGET_COL].astype(float)

    # Impute missing values (age_at_transfer, ratios with NaN)
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X_raw), columns=feature_cols)

    return X, y, feature_cols, imputer, df


# ─── Cross-validation helper ──────────────────────────────────────────────────

def cv_score(model, X, y, label=""):
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    mae = -cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")
    r2  =  cross_val_score(model, X, y, cv=kf, scoring="r2")
    print(f"  {label:<28}  MAE {mae.mean():.4f} ± {mae.std():.3f}   R² {r2.mean():.4f} ± {r2.std():.3f}")
    return mae.mean(), r2.mean()


# ─── Optuna tuning ────────────────────────────────────────────────────────────

def tune_xgboost(X, y):
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 600),
            "max_depth":       trial.suggest_int("max_depth", 2, 6),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_child_weight":trial.suggest_int("min_child_weight", 2, 10),
            "gamma":           trial.suggest_float("gamma", 0.0, 0.5),
            "random_state": 42, "n_jobs": -1, "verbosity": 0,
        }
        model = XGBRegressor(**params)
        scores = cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")
        return -scores.mean()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    best = XGBRegressor(**study.best_params, random_state=42, n_jobs=-1, verbosity=0)
    return best, study.best_value


def tune_lightgbm(X, y):
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 600),
            "max_depth":       trial.suggest_int("max_depth", 2, 6),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves":      trial.suggest_int("num_leaves", 10, 60),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_child_samples":trial.suggest_int("min_child_samples", 5, 30),
            "random_state": 42, "n_jobs": -1, "verbose": -1,
        }
        model = LGBMRegressor(**params)
        scores = cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")
        return -scores.mean()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    best = LGBMRegressor(**study.best_params, random_state=42, n_jobs=-1, verbose=-1)
    return best, study.best_value


# ─── Main training ────────────────────────────────────────────────────────────

def train_all(X, y, feature_cols):
    print(f"\n{'─'*65}")
    print(f"  Model comparison  ({len(X)} samples, {len(feature_cols)} features, {CV_FOLDS}-fold CV)")
    print(f"{'─'*65}")

    results = {}

    # ── Baselines ─────────────────────────────────────────────────────────────
    print("\nBaseline models:")
    for name, m in [
        ("Ridge",       Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])),
        ("ElasticNet",  Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000))])),
        ("RandomForest",RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1)),
        ("GradBoost",   GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)),
    ]:
        mae, r2 = cv_score(m, X, y, name)
        results[name] = {"mae": mae, "r2": r2, "model": m}

    # ── XGBoost with Optuna ───────────────────────────────────────────────────
    print(f"\nTuning XGBoost ({OPTUNA_TRIALS} Optuna trials)...")
    xgb_best, xgb_mae = tune_xgboost(X, y)
    mae, r2 = cv_score(xgb_best, X, y, "XGBoost (tuned)")
    results["XGBoost"] = {"mae": mae, "r2": r2, "model": xgb_best}

    # ── LightGBM with Optuna ──────────────────────────────────────────────────
    print(f"\nTuning LightGBM ({OPTUNA_TRIALS} Optuna trials)...")
    lgbm_best, lgbm_mae = tune_lightgbm(X, y)
    mae, r2 = cv_score(lgbm_best, X, y, "LightGBM (tuned)")
    results["LightGBM"] = {"mae": mae, "r2": r2, "model": lgbm_best}

    # ── Stacking ensemble ─────────────────────────────────────────────────────
    print("\nBuilding stacking ensemble...")
    sorted_by_r2 = sorted(results.items(), key=lambda kv: -kv[1]["r2"])
    top3 = sorted_by_r2[:3]
    print(f"  Base models: {', '.join(k for k,_ in top3)}")

    estimators = [(k, v["model"]) for k, v in top3]
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=CV_FOLDS,
        n_jobs=-1,
    )
    mae_s, r2_s = cv_score(stack, X, y, "Stacking ensemble")
    results["Stacking"] = {"mae": mae_s, "r2": r2_s, "model": stack}

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("  Final leaderboard:")
    for name, res in sorted(results.items(), key=lambda kv: -kv[1]["r2"]):
        flag = " ◄ BEST" if name == max(results, key=lambda k: results[k]["r2"]) else ""
        print(f"    {name:<28}  R² {res['r2']:.4f}   MAE {res['mae']:.4f}{flag}")
    print(f"{'─'*65}\n")

    return results, xgb_best


def save_models(results, xgb_model, feature_cols, imputer, df,
                ensemble_file=ENSEMBLE_FILE, model_file=MODEL_FILE,
                meta_file=META_FILE, label=""):
    tag = f" [{label}]" if label else ""
    best_name = max(results, key=lambda k: results[k]["r2"])
    best_model = results[best_name]["model"]

    print(f"Fitting best model ({best_name}){tag} on full dataset...")
    X_all = df[feature_cols].astype(float)
    X_all = pd.DataFrame(imputer.transform(X_all), columns=feature_cols)
    y_all = df[TARGET_COL].astype(float)

    best_model.fit(X_all, y_all)
    y_pred = best_model.predict(X_all)
    in_mae = mean_absolute_error(y_all, y_pred)
    in_r2  = r2_score(y_all, y_pred)
    print(f"  In-sample: MAE {in_mae:.4f}  R² {in_r2:.4f}")

    # Save stacking ensemble (or best model if stacking isn't best)
    stack = results.get("Stacking", {}).get("model")
    if stack is not None and stack is not best_model:
        stack.fit(X_all, y_all)
    ensemble_to_save = stack or best_model
    joblib.dump({
        "model":        ensemble_to_save,
        "imputer":      imputer,
        "feature_cols": feature_cols,
    }, ensemble_file)
    print(f"Ensemble saved: {ensemble_file}")

    xgb_model.fit(X_all, y_all)
    xgb_model.save_model(model_file)
    print(f"XGBoost model saved: {model_file}")

    try:
        importances = sorted(
            zip(feature_cols, xgb_model.feature_importances_),
            key=lambda x: x[1], reverse=True
        )
        print(f"\nTop 10 feature importances{tag}:")
        for name, imp in importances[:10]:
            bar = "█" * int(imp * 60)
            print(f"  {name:<28} {imp:.4f}  {bar}")
    except Exception:
        importances = []

    all_cv = {
        name: {"cv_r2": round(v["r2"], 4), "cv_mae": round(v["mae"], 4)}
        for name, v in results.items()
        if name != "Stacking"
    }
    all_cv["Stacking"] = {
        "cv_r2": round(results["Stacking"]["r2"], 4),
        "cv_mae": round(results["Stacking"]["r2"], 4),
    }

    meta = {
        "feature_cols":  feature_cols,
        "target":        TARGET_COL,
        "position_map":  POSITION_MAP,
        "best_model":    best_name,
        "n_training":    len(y_all),
        "label":         label,
        "metrics": {
            "cv_mae_mean": round(float(results[best_name]["mae"]), 4),
            "cv_r2_mean":  round(float(results[best_name]["r2"]),  4),
            "train_mae":   round(float(in_mae), 4),
            "train_r2":    round(float(in_r2),  4),
        },
        "all_model_scores": all_cv,
        "feature_importances": {n: round(float(i), 5) for n, i in (importances or [])},
    }
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved: {meta_file}")
    print(f"\nBest{tag}: {best_name}  |  CV R² {results[best_name]['r2']:.4f}  |  CV MAE {results[best_name]['mae']:.4f}\n")


if __name__ == "__main__":
    if not os.path.exists(DATA_FILE):
        print(f"Dataset not found at {DATA_FILE}")
        print("Run: python3 ml/data_collector.py")
        sys.exit(1)

    X, y, feature_cols, imputer, df_full = load_and_prepare(DATA_FILE)

    # ── Combined model (all data) ──────────────────────────────────────────────
    print("\n" + "═"*65)
    print("  COMBINED MODEL (all transfers — domestic + cross-league)")
    print("═"*65)
    results_all, xgb_all = train_all(X, y, feature_cols)
    save_models(results_all, xgb_all, feature_cols, imputer, df_full,
                ensemble_file=ENSEMBLE_FILE, model_file=MODEL_FILE,
                meta_file=META_FILE, label="combined")

    # ── Cross-league model (foreign→EPL only) ─────────────────────────────────
    is_cross = df_full["source_league"] != "EPL"
    X_cl  = X[is_cross.values].reset_index(drop=True)
    y_cl  = y[is_cross.values].reset_index(drop=True)
    df_cl = df_full[is_cross].reset_index(drop=True)
    print("\n" + "═"*65)
    print(f"  CROSS-LEAGUE MODEL ({len(X_cl)} samples — foreign→EPL transfers only)")
    print("═"*65)
    # Refit imputer on cross-league subset only so medians are context-appropriate
    imputer_cl = type(imputer)(strategy="median")
    X_cl_raw = df_cl[feature_cols].astype(float)
    X_cl = pd.DataFrame(imputer_cl.fit_transform(X_cl_raw), columns=feature_cols)
    y_cl = df_cl[TARGET_COL].astype(float)
    results_cl, xgb_cl = train_all(X_cl, y_cl, feature_cols)
    save_models(results_cl, xgb_cl, feature_cols, imputer_cl, df_cl,
                ensemble_file=ENSEMBLE_CL_FILE, model_file=MODEL_CL_FILE,
                meta_file=META_CL_FILE, label="cross-league")
