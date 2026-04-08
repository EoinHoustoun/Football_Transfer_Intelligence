# -*- coding: utf-8 -*-
"""
ML predictor — load trained ensemble (or XGBoost fallback) and predict
EPL adaptation score for a player.

Two models:
  ensemble_crossleague.pkl  — trained on foreign→EPL transfers only (primary for recs)
  ensemble.pkl              — combined model incl. domestic (fallback)
  model.json                — XGBoost-only legacy fallback

adaptation_factor = predicted_post_chain_per90 / pre_chain_per90
Clamped to [0.40, 1.40].

Also exports predict_with_confidence() which returns (factor, confidence_pct 0-100).
"""

import json
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np

_DIR = os.path.dirname(__file__)

MODEL_FILE       = os.path.join(_DIR, "model.json")
ENSEMBLE_FILE    = os.path.join(_DIR, "ensemble.pkl")
META_FILE        = os.path.join(_DIR, "model_meta.json")
ENSEMBLE_CL_FILE = os.path.join(_DIR, "ensemble_crossleague.pkl")
META_CL_FILE     = os.path.join(_DIR, "model_meta_crossleague.json")

FALLBACK_DIFFICULTY = {
    "EPL":        1.00,
    "La_liga":    0.88,
    "Bundesliga": 0.87,
    "Serie_A":    0.82,
    "Ligue_1":    0.78,
}

_ensemble_cl  = None   # cross-league specific (preferred for foreign players)
_meta_cl      = None
_ensemble     = None   # combined model (fallback)
_xgb_model    = None   # XGBoost legacy fallback
_meta         = None
_use_ensemble = False


def _load():
    global _ensemble_cl, _meta_cl, _ensemble, _xgb_model, _meta, _use_ensemble
    if _ensemble is not None or _xgb_model is not None:
        return True

    # Try cross-league ensemble first
    if os.path.exists(ENSEMBLE_CL_FILE) and os.path.exists(META_CL_FILE):
        try:
            import joblib
            _ensemble_cl = joblib.load(ENSEMBLE_CL_FILE)
            with open(META_CL_FILE) as f:
                _meta_cl = json.load(f)
        except Exception:
            _ensemble_cl = None

    # Load combined ensemble
    if os.path.exists(ENSEMBLE_FILE) and os.path.exists(META_FILE):
        try:
            import joblib
            bundle = joblib.load(ENSEMBLE_FILE)
            with open(META_FILE) as f:
                _meta = json.load(f)
            _ensemble = bundle
            _use_ensemble = True
            return True
        except Exception:
            pass

    # Fall back to XGBoost model.json
    if os.path.exists(MODEL_FILE) and os.path.exists(META_FILE):
        try:
            from xgboost import XGBRegressor
            m = XGBRegressor()
            m.load_model(MODEL_FILE)
            with open(META_FILE) as f:
                _meta = json.load(f)
            _xgb_model = m
            _use_ensemble = False
            return True
        except Exception:
            pass

    return False


def _build_feature_vector(player, league_code, feature_cols, meta):
    league_diff = FALLBACK_DIFFICULTY.get(league_code, 0.85)
    pos_map = meta.get("position_map", {})

    mins  = float(player.get("minutes", player.get("time", 0)))
    games = float(player.get("games", 0))

    def per90(raw):
        return float(raw) * 90 / mins if mins > 0 else 0.0

    pos_raw   = str(player.get("position", "")).strip()
    if pos_raw not in pos_map:
        # Strip Understat "S" (Striker) sub-tokens and retry
        tokens = [t for t in pos_raw.split() if t != "S"]
        pos_raw = " ".join(tokens)
    pos_group = pos_map.get(pos_raw, "M")

    xg_p90    = player.get("xg_per90")    or per90(player.get("xG", 0))
    xa_p90    = player.get("xa_per90")    or per90(player.get("xA", 0))
    chain_p90 = player.get("chain_per90") or per90(player.get("xGChain", 0))

    raw = {
        "pre_xg_per90":           xg_p90,
        "pre_xa_per90":           xa_p90,
        "pre_chain_per90":        chain_p90,
        "pre_buildup_per90":      player.get("buildup_per90")   or per90(player.get("xGBuildup", 0)),
        "pre_npxg_per90":         player.get("npxg_per90")      or per90(player.get("npxG", 0)),
        "pre_shots_per90":        player.get("shots_per90")     or per90(player.get("shots", 0)),
        "pre_key_passes_per90":   player.get("key_passes_per90") or per90(player.get("key_passes", 0)),
        "pre_goals_per90":        per90(player.get("goals", 0)),
        "pre_assists_per90":      per90(player.get("assists", 0)),
        "pre_availability":       float(player.get("availability", 0.7)),
        "pre_games":              games,
        "pre_trend":              float(player.get("trajectory_pct", 0) or 0) / 100.0,
        "pre_trend_available":    1.0 if player.get("trajectory_pct") is not None else 0.0,
        "age_at_transfer":        float(player.get("age") or 25),
        "league_difficulty":      league_diff,
        "pos_GK": 1.0 if pos_group == "GK" else 0.0,
        "pos_M":  1.0 if pos_group == "M"  else 0.0,
        "pos_F":  1.0 if pos_group == "F"  else 0.0,
        "xg_chain_ratio": xg_p90 / max(chain_p90, 0.01),
        "xa_chain_ratio": xa_p90 / max(chain_p90, 0.01),
        "xg_xa_sum":      xg_p90 + xa_p90,
    }

    return np.array([[raw.get(c, 0.0) for c in feature_cols]], dtype=float)


def _predict_raw(player, league_code):
    """
    Returns (predicted_post_chain, confidence_pct, model_label).
    confidence_pct is 0-100 based on base-model disagreement; None if not computable.
    """
    if not _load():
        return None, None, None

    # Choose model: cross-league for foreign players, combined as fallback
    use_cl = (league_code != "EPL") and (_ensemble_cl is not None)
    bundle = _ensemble_cl if use_cl else _ensemble
    meta   = _meta_cl    if use_cl else _meta
    label  = "cross-league" if use_cl else "combined"

    if bundle is None and _xgb_model is not None:
        # XGBoost fallback
        feature_cols = _meta["feature_cols"]
        vec = _build_feature_vector(player, league_code, feature_cols, _meta)
        try:
            pred = float(_xgb_model.predict(vec)[0])
        except Exception:
            return None, None, "xgb"
        return pred, None, "xgb"

    if bundle is None:
        return None, None, None

    feature_cols = meta["feature_cols"]
    vec = _build_feature_vector(player, league_code, feature_cols, meta)

    try:
        import pandas as pd
        vec_df = pd.DataFrame(vec, columns=feature_cols)
        vec_imputed = bundle["imputer"].transform(vec_df)
        main_pred = float(bundle["model"].predict(vec_imputed)[0])
    except Exception:
        return None, None, label

    # Confidence from spread across stacking base models
    confidence = None
    try:
        base_preds = [float(est.predict(vec_imputed)[0])
                      for est in bundle["model"].estimators_]
        if len(base_preds) >= 2:
            spread = np.std(base_preds) / (np.mean(base_preds) + 0.001)
            confidence = int(round(max(0, min(100, (1.0 - spread * 4) * 100))))
    except Exception:
        pass

    return main_pred, confidence, label


def predict_adaptation(player, league_code):
    """
    Predict EPL adaptation factor for a player.
    Returns a float multiplier (clamped to [0.40, 1.40]).
    Falls back to hardcoded league difficulty if model unavailable.
    """
    predicted_post_chain, _, _ = _predict_raw(player, league_code)
    if predicted_post_chain is None:
        return FALLBACK_DIFFICULTY.get(league_code, 0.85)

    pre_chain = player.get("chain_per90") or 0.0
    if pre_chain < 0.05:
        return FALLBACK_DIFFICULTY.get(league_code, 0.85)

    factor = predicted_post_chain / pre_chain
    return round(max(0.40, min(factor, 1.40)), 4)


def predict_with_confidence(player, league_code):
    """
    Returns (adaptation_factor, confidence_pct).
    confidence_pct: 0-100 measure of model certainty (based on base-model agreement).
    Returns (fallback_factor, None) if model unavailable.
    """
    predicted_post_chain, confidence, _ = _predict_raw(player, league_code)
    if predicted_post_chain is None:
        return FALLBACK_DIFFICULTY.get(league_code, 0.85), None

    pre_chain = player.get("chain_per90") or 0.0
    if pre_chain < 0.05:
        return FALLBACK_DIFFICULTY.get(league_code, 0.85), None

    factor = predicted_post_chain / pre_chain
    return round(max(0.40, min(factor, 1.40)), 4), confidence


def model_available():
    return (os.path.exists(ENSEMBLE_FILE) or os.path.exists(MODEL_FILE)) \
        and os.path.exists(META_FILE) and _load()


def model_metrics():
    if _load():
        return _meta.get("metrics")
    return None


def model_metrics_cl():
    """Return CV metrics for the cross-league model."""
    if _load() and _meta_cl:
        return _meta_cl.get("metrics")
    return None
