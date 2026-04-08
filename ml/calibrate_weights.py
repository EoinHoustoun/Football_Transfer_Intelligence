# -*- coding: utf-8 -*-
"""
Calibrate position-specific scoring weights from historical transfer data.

For each position group (GK/D/M/F) we find which combination of:
  pre_chain_per90, pre_availability, pre_(xg+xa)_per90
best predicts actual EPL performance (post_chain_per90).

Method:
  - Optimise Spearman rank correlation (the right metric for a ranking system)
    using SLSQP with sum=1 and non-negativity constraints.
  - Fall back to NNLS if Spearman optimisation fails (small-n positions).
  - 5-fold CV Spearman reports how well weights generalise (unseen players).
  - 200-iteration bootstrap gives 95% CIs on each weight.
  - Dynamic blend ratio: how much to trust data vs style heuristics scales
    with CV Spearman — more signal = more weight on the data-driven result.

Outputs ml/calibrated_weights.json consumed by app.py.

Run: python3 ml/calibrate_weights.py
"""

import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

DATA_FILE   = os.path.join(os.path.dirname(__file__), "transfer_dataset.csv")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "calibrated_weights.json")

POSITION_MAP = {
    "GK":  "GK", "D": "D",
    "D M": "M", "M D": "M", "M": "M",
    "M F": "F", "F M": "F", "F": "F", "F S": "F", "S": "F",
}

# Minimum samples to attempt calibration (below this we skip — not enough signal)
MIN_SAMPLES = {
    "GK": 25,
    "D":  25,
    "M":  50,
    "F":  30,
}

# Optimise Spearman if n >= this threshold; otherwise fall back to NNLS
SPEARMAN_OPT_THRESHOLD = 40

# Bootstrap iterations for CI estimation
N_BOOTSTRAP = 200

# Dynamic blend: how heavily to weight calibrated vs style heuristic.
# Blend = 0.30 at CV Spearman = 0.05  →  0.70 at CV Spearman = 0.40.
# Below 0.05 we barely use the calibrated result; above 0.40 we trust it heavily.
BLEND_LOW_SPEARMAN  = 0.05
BLEND_HIGH_SPEARMAN = 0.40
BLEND_MIN_RATIO     = 0.30
BLEND_MAX_RATIO     = 0.70


# ─── Weight optimisation ──────────────────────────────────────────────────────

def _spearman_objective(w, X, y):
    """Negative Spearman correlation between w·X and y (we minimise)."""
    score = X @ w
    rho, _ = spearmanr(score, y)
    return -rho if np.isfinite(rho) else 0.0


def _fit_spearman(X, y):
    """
    Find non-negative weights summing to 1 that maximise Spearman(X@w, y).
    Uses SLSQP with multiple random restarts to avoid local optima.
    Returns (weights, converged).
    """
    n_features = X.shape[1]
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    bounds = [(0.0, 1.0)] * n_features

    best_rho  = -np.inf
    best_w    = None

    # Restarts: uniform initialisation + random Dirichlet samples
    inits = [np.ones(n_features) / n_features]
    rng = np.random.default_rng(42)
    for _ in range(9):
        inits.append(rng.dirichlet(np.ones(n_features)))

    for w0 in inits:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                _spearman_objective, w0, args=(X, y),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-9, "maxiter": 500},
            )
        if res.success and -res.fun > best_rho:
            best_rho = -res.fun
            best_w   = res.x

    if best_w is None:
        return None, False
    return best_w, True


def _fit_nnls(X, y):
    """NNLS fallback: minimise ||X@w - y||² with w≥0, normalised to sum=1."""
    coeffs, _ = nnls(X, y)
    total = coeffs.sum()
    if total < 1e-9:
        return None, False
    return coeffs / total, True


# ─── Cross-validation ─────────────────────────────────────────────────────────

def _cv_spearman(X, y, fit_fn, n_splits=5):
    """
    k-fold CV: for each fold, fit on train, evaluate Spearman on held-out test.
    Returns mean and std of fold Spearman correlations.
    """
    n = len(y)
    if n < n_splits * 4:
        # Not enough data for proper k-fold — use leave-one-out approximation
        n_splits = max(2, n // 4)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rhos = []

    for train_idx, test_idx in kf.split(X):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        if len(np.unique(y_tr)) < 2:
            continue  # degenerate fold

        w, ok = fit_fn(X_tr, y_tr)
        if not ok:
            continue

        scores = X_te @ w
        if len(scores) < 2:
            continue
        rho, _ = spearmanr(scores, y_te)
        if np.isfinite(rho):
            rhos.append(rho)

    if not rhos:
        return 0.0, 0.0

    return round(float(np.mean(rhos)), 4), round(float(np.std(rhos)), 4)


# ─── Bootstrap confidence intervals ──────────────────────────────────────────

def _bootstrap_weights(X, y, fit_fn, n_iter=N_BOOTSTRAP):
    """
    Bootstrap resample to estimate 95% CI on each weight.
    Returns (lo_bounds, hi_bounds) — both length n_features.
    """
    rng = np.random.default_rng(0)
    n, k = X.shape
    boot_weights = []

    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        X_b, y_b = X[idx], y[idx]
        w, ok = fit_fn(X_b, y_b)
        if ok:
            boot_weights.append(w)

    if not boot_weights:
        return [0.0] * k, [1.0] * k

    arr = np.array(boot_weights)
    lo  = np.percentile(arr, 2.5,  axis=0)
    hi  = np.percentile(arr, 97.5, axis=0)
    return [round(float(x), 4) for x in lo], [round(float(x), 4) for x in hi]


# ─── Dynamic blend ratio ─────────────────────────────────────────────────────

def _blend_ratio(cv_spearman):
    """
    How much of the calibrated weight to mix in (vs style heuristic).
    Scales linearly from BLEND_MIN_RATIO to BLEND_MAX_RATIO.
    """
    t = (cv_spearman - BLEND_LOW_SPEARMAN) / (BLEND_HIGH_SPEARMAN - BLEND_LOW_SPEARMAN)
    t = max(0.0, min(1.0, t))
    ratio = BLEND_MIN_RATIO + t * (BLEND_MAX_RATIO - BLEND_MIN_RATIO)
    return round(ratio, 3)


# ─── Per-position calibration ─────────────────────────────────────────────────

def calibrate_for_position(df_pos, pos_label):
    """
    Full calibration pipeline for one position group.
    Returns a result dict or None if data is insufficient.

    Handles degenerate features: if a column has near-zero variance (e.g. GK
    xG/xA is ~0 for all players), it is excluded from the fit and its weight
    is forced to zero. This prevents NNLS from assigning arbitrary large weights
    to noise.
    """
    df_pos = df_pos.dropna(subset=[
        "pre_chain_per90", "pre_availability",
        "pre_xg_per90", "pre_xa_per90", "post_chain_per90",
    ]).copy()

    n = len(df_pos)
    min_n = MIN_SAMPLES.get(pos_label, 30)
    if n < min_n:
        print(f"  {pos_label:<4}  n={n:>3}  (skipped — need ≥{min_n} samples)")
        return None

    # Build the three feature columns
    col_chain  = df_pos["pre_chain_per90"].values
    col_avail  = df_pos["pre_availability"].values
    col_xg_xa  = (df_pos["pre_xg_per90"] + df_pos["pre_xa_per90"]).values
    y          = df_pos["post_chain_per90"].values

    # Degenerate-feature detection: if a feature's std is < 1% of its mean
    # (or mean itself is near-zero), there is no useful signal in it.
    DEGEN_THRESH = 0.01
    active_cols   = []    # column arrays to include in fit
    active_idx    = []    # 0=chain, 1=avail, 2=xg_xa
    forced_w      = [0.0, 0.0, 0.0]   # weights for degenerate features

    for i, col in enumerate([col_chain, col_avail, col_xg_xa]):
        col_mean = np.mean(np.abs(col))
        col_std  = np.std(col)
        is_degen = (col_mean < 0.005) or (col_std < DEGEN_THRESH * max(col_mean, 1e-9))
        if is_degen:
            label = ["chain", "avail", "xg_xa"][i]
            print(f"  {pos_label:<4}  ⚠ feature '{label}' has near-zero variance "
                  f"(mean={col_mean:.4f}, std={col_std:.4f}) — excluded from fit")
        else:
            active_cols.append(col)
            active_idx.append(i)

    if len(active_cols) < 2:
        print(f"  {pos_label:<4}  n={n:>3}  fewer than 2 active features — skipping")
        return None

    X = np.column_stack(active_cols)

    # Choose fit method based on sample size
    if n >= SPEARMAN_OPT_THRESHOLD:
        fit_fn = _fit_spearman
        method_label = "Spearman-SLSQP"
    else:
        fit_fn = _fit_nnls
        method_label = "NNLS"

    w_active, ok = fit_fn(X, y)
    if not ok:
        print(f"  {pos_label:<4}  n={n:>3}  optimisation failed — skipping")
        return None

    # Map active weights back to full 3-element weight vector
    w_active = np.array(w_active) / np.sum(w_active)  # renormalise active
    full_w = [0.0, 0.0, 0.0]
    for i, w_i in zip(active_idx, w_active):
        full_w[i] = float(w_i)

    chain_w = round(full_w[0], 4)
    avail_w = round(full_w[1], 4)
    xg_xa_w = round(1.0 - chain_w - avail_w, 4)   # force exact sum=1

    # In-sample Spearman (on active features only — consistent with w_active)
    scores_full = X @ w_active
    rho_full, _ = spearmanr(scores_full, y)

    # Cross-validation Spearman (uses active X)
    cv_rho, cv_std = _cv_spearman(X, y, fit_fn)

    # Bootstrap 95% CIs on active features, then map back to full 3-element space
    ci_lo_active, ci_hi_active = _bootstrap_weights(X, y, fit_fn)
    ci_lo_full = [0.0, 0.0, 0.0]
    ci_hi_full = [0.0, 0.0, 0.0]
    for i, (lo, hi) in zip(active_idx, zip(ci_lo_active, ci_hi_active)):
        ci_lo_full[i] = lo
        ci_hi_full[i] = hi

    # Dynamic blend ratio
    blend = _blend_ratio(cv_rho)

    print(
        f"  {pos_label:<4}  n={n:>3}  [{method_label}]  "
        f"chain_w={chain_w:.3f} [{ci_lo_full[0]:.2f}–{ci_hi_full[0]:.2f}]  "
        f"avail_w={avail_w:.3f} [{ci_lo_full[1]:.2f}–{ci_hi_full[1]:.2f}]  "
        f"xg_xa_w={xg_xa_w:.3f} [{ci_lo_full[2]:.2f}–{ci_hi_full[2]:.2f}]"
    )
    print(
        f"        CV Spearman={cv_rho:.3f} ±{cv_std:.3f}  "
        f"(in-sample={rho_full:.3f})  →  blend_ratio={blend:.2f}"
    )

    return {
        "chain_w":      chain_w,
        "avail_w":      avail_w,
        "xg_xa_w":      xg_xa_w,
        "n":            n,
        "method":       method_label,
        "cv_spearman":  cv_rho,
        "cv_spearman_std": cv_std,
        "insample_spearman": round(float(rho_full), 4),
        "blend_ratio":  blend,
        "ci_lo":        ci_lo_full,
        "ci_hi":        ci_hi_full,
    }


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(DATA_FILE):
        print(f"Dataset not found: {DATA_FILE}")
        print("Run: python3 ml/data_collector.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df)} transfer instances")

    # Cross-league only: EPL domestic transfers tell us little about
    # which stats predict EPL adaptation from abroad.
    df_cl = df[df["source_league"] != "EPL"].copy()
    print(f"Cross-league subset: {len(df_cl)} rows\n")

    def _map_pos(raw):
        p = str(raw).strip()
        if p in POSITION_MAP:
            return POSITION_MAP[p]
        tokens = [t for t in p.split() if t != "S"]
        return POSITION_MAP.get(" ".join(tokens), "M") if tokens else "M"

    df_cl["pos_group"] = df_cl["position"].apply(_map_pos)

    print("─" * 80)
    print("  Position calibration — Spearman-optimised weights with 5-fold CV")
    print("  Weights shown as point estimate [95% bootstrap CI]")
    print("─" * 80)

    weights = {}
    for pos in ["GK", "D", "M", "F"]:
        df_pos = df_cl[df_cl["pos_group"] == pos].copy()
        result = calibrate_for_position(df_pos, pos)
        if result:
            weights[pos] = result
        print()

    print("─" * 80)

    if not weights:
        print("No positions calibrated. Exiting without saving.")
        sys.exit(1)

    with open(OUTPUT_FILE, "w") as f:
        json.dump(weights, f, indent=2)

    print(f"\nSaved: {OUTPUT_FILE}")
    print("\nSummary (what app.py will use):")
    print(f"  {'Pos':<4}  {'n':>4}  {'chain_w':>8}  {'avail_w':>8}  {'xg_xa_w':>8}  {'CV ρ':>6}  {'blend':>6}")
    print(f"  {'—'*4}  {'—'*4}  {'—'*8}  {'—'*8}  {'—'*8}  {'—'*6}  {'—'*6}")
    for pos, w in weights.items():
        print(
            f"  {pos:<4}  {w['n']:>4}  {w['chain_w']:>8.3f}  "
            f"{w['avail_w']:>8.3f}  {w['xg_xa_w']:>8.3f}  "
            f"{w['cv_spearman']:>6.3f}  {w['blend_ratio']:>6.2f}"
        )

    print("\nBlend ratio = how much of calibrated weight is mixed with style heuristic.")
    print("app.py uses: final_w = blend*calibrated + (1-blend)*style_heuristic")
    print("\nInterpretation guide:")
    print("  CV ρ > 0.30 → strong signal, trust the calibrated weights")
    print("  CV ρ 0.15–0.30 → moderate signal, blended cautiously")
    print("  CV ρ < 0.15 → weak signal, style heuristic still dominates")


if __name__ == "__main__":
    main()
