# Football Transfer Intelligence Agent

![Football Transfer Intelligence Agent](docs/screenshot.png)

A data-driven transfer recommendation tool for Premier League clubs. Analyses a club's attacking and defensive weaknesses using live xG data, classifies playing style, and recommends transfer targets from 8 leagues — scored by a stacking ensemble ML model trained on historical EPL adaptation data.

## What it does

Select a Premier League club and target position. The app identifies weaknesses via Understat xG/xGA, classifies the team's playing style, then scores ~4,000 candidates from 8 leagues using a combination of statistical metrics and a trained ML adaptation model. Results include market valuations, contract data, form, trajectory, and a "find similar players" cosine similarity search.

## Machine Learning

- **Stacking ensemble** — XGBoost and LightGBM base learners with a Ridge meta-learner; trained on historical EPL transfer adaptation instances (2014–2025)
- **Optuna hyperparameter tuning** — 50 trial TPE search for each base learner
- **Features** — xG/xA pre-transfer trend, age at transfer, minutes profile, league-of-origin difficulty, form trajectory
- **Cross-league model** — separate model trained only on cross-league transfers (non-EPL origins) for better out-of-distribution generalisation
- **Spearman-optimised scoring weights** — `calibrate_weights.py` fits position-specific weights against historical ground truth using rank correlation rather than MSE
- **Validation** — cross-validated R² and Spearman ρ reported in `model_meta.json`; confidence intervals surfaced in the UI

To retrain from scratch:
```bash
python3 ml/data_collector.py    # scrape training data
python3 ml/train.py             # fit models, outputs ensemble.pkl + model_meta.json
python3 ml/calibrate_weights.py # optimise scoring weights
```

> Training data is not included in this repo. It is scraped automatically by `data_collector.py` from Understat and FBref — all public sources.

## Data Sources

| Source | Data | Method |
|--------|------|--------|
| [Understat](https://understat.com/) | xG, xGA, player stats, form (EPL, La Liga, Bundesliga, Serie A, Ligue 1) | `understat` Python lib |
| [Transfermarkt](https://www.transfermarkt.com/) | Market value, age, contract expiry, nationality, injury history | `requests` + BeautifulSoup |
| [FBref](https://fbref.com/) | Stats for Eredivisie, Primeira Liga, Championship | `requests` + `pandas.read_html` |
| [FPL API](https://fantasy.premierleague.com/api/bootstrap-static/) | EPL GK/DEF saves, clean sheets, xGC/90 | `requests` (no auth) |

Total player pool: ~4,000 candidates across 8 leagues.

## Features

- Team weakness analysis (xG/xGA gaps by position)
- Playing style classification (high press, possession, counter-attack, etc.)
- Transfer window planner — sell candidates + war chest calculation
- Budget optimiser — top 10 allocation strategies for 1–6 signings
- Hidden Gems mode — market-wide discovery without team context
- Player comparison and "find similar players" (cosine similarity, 6-dimensional)
- Shortlist history with actual EPL performance feedback post-transfer

## Setup

```bash
git clone https://github.com/EoinHoustoun/Football_Transfer_Intelligence.git
cd Football_Transfer_Intelligence
pip install -r requirements.txt
python3 app.py    # starts Flask on http://localhost:4003
```

No API keys required — all data sources are free and public.
