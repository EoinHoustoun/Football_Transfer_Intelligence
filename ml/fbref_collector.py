# -*- coding: utf-8 -*-
"""
FBref historical data collector for TransferScout ML pipeline.

Fetches player stats from Championship, Eredivisie, and Primeira Liga
for seasons 2014-2025, then cross-matches to Understat EPL data to build
additional transfer training instances.

These leagues are major EPL feeder routes not covered by Understat:
  - Championship → EPL: largest single pathway (promotions + signings)
  - Eredivisie → EPL: De Bruyne, Salah, van Dijk all came through here
  - Primeira Liga → EPL: consistent pipeline of affordable quality

Cross-matching strategy:
  - Load Understat EPL data from existing collector_cache.json
  - Normalize names (strip accents, lowercase) for matching
  - Exact match first; difflib fuzzy (≥0.88) as fallback
  - N+1 and N+2 gap windows, same logic as data_collector.py

Usage:
  python3 ml/fbref_collector.py
  then: python3 ml/data_collector.py  (merges fbref_transfer_instances.csv automatically)
  then: python3 ml/train.py
"""

import datetime
import difflib
import json
import os
import re
import sys
import time
import unicodedata

import requests
from bs4 import BeautifulSoup

try:
    import pandas as pd
except ImportError:
    print("pandas not found. Run: pip3 install pandas")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────

SEASONS = list(range(2014, 2026))  # 2014-2025 inclusive (2025 = current 2025-26 season)

FBREF_LEAGUES = {
    "Championship": {
        "comp":       10,
        "slug":       "Championship",
        "difficulty": 0.80,
    },
    "Eredivisie": {
        "comp":       23,
        "slug":       "Eredivisie",
        "difficulty": 0.72,
    },
    "Primeira_Liga": {
        "comp":       32,
        "slug":       "Primeira-Liga",
        "difficulty": 0.74,
        "slug_old":   "Liga-NOS",   # pre-2021 FBref URL slug
    },
}

MIN_MINUTES_PRE  = 400
MIN_MINUTES_POST = 360
MAX_GAP          = 2
CHAIN_MULTIPLIER = 1.35   # (npxG + xA) × this = xGChain proxy; consistent with fbref.py

FUZZY_CUTOFF = 0.88   # minimum difflib ratio for name matching

COLLECTOR_CACHE = os.path.join(os.path.dirname(__file__), "collector_cache.json")
FBREF_ML_CACHE  = os.path.join(os.path.dirname(__file__), "fbref_ml_cache.json")
OUTPUT_FILE     = os.path.join(os.path.dirname(__file__), "fbref_transfer_instances.csv")

SLEEP_BETWEEN = 5.0  # seconds between FBref requests (FBref is rate-sensitive)


# ── HTTP session ──────────────────────────────────────────────────────────────

_session = None


def _get_session():
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        })
    return _session


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _load_cache(path):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_cache(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ── Name normalization ────────────────────────────────────────────────────────

def _normalize(name):
    """Strip accents, lowercase, normalize whitespace."""
    nfkd = unicodedata.normalize("NFKD", str(name))
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))
    return " ".join(ascii_name.lower().split())


# ── FBref scraping ────────────────────────────────────────────────────────────

def _fbref_url(comp, slug, season_year):
    """Build the FBref standard stats URL for a historical or current season."""
    if season_year == 2025:
        # Current season has no year prefix in URL
        return f"https://fbref.com/en/comps/{comp}/stats/{slug}-Stats"
    end = season_year + 1
    return (
        f"https://fbref.com/en/comps/{comp}/{season_year}-{end}"
        f"/stats/{season_year}-{end}-{slug}-Stats"
    )


def _fetch_table(url, comp):
    """Fetch FBref standard stats table, handling HTML comment wrapping."""
    try:
        r = _get_session().get(url, timeout=25)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        # FBref wraps some tables in HTML comments — strip them
        html = re.sub(r"<!--(.*?)-->", lambda m: m.group(1), r.text, flags=re.DOTALL)
        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table", {"id": f"stats_standard_{comp}"})
        if table is None:
            return None
        return pd.read_html(str(table))[0]
    except Exception as e:
        print(f"    WARN: {url}: {e}")
        return None


def _parse_position(pos_str):
    pos_str = str(pos_str).upper().strip()
    if "GK" in pos_str:
        return "GK"
    if pos_str.startswith("D"):
        return "D"
    # FBref uses "MF", "DF", "FW" or combos like "MF,FW"
    primary = pos_str.split(",")[0].strip()
    if primary in ("FW", "FWD") or primary.startswith("F") or primary.startswith("A"):
        return "F"
    if primary in ("MF", "MID") or primary.startswith("M"):
        return "M"
    if primary.startswith("D"):
        return "D"
    # Fallback: use first letter
    if "F" in pos_str or "A" in pos_str:
        return "F"
    if "M" in pos_str:
        return "M"
    if "D" in pos_str:
        return "D"
    return None


def _col(df, *names):
    for n in names:
        if n in df.columns:
            return n
    return None


def _sf(row, col, default=0.0):
    if col is None:
        return default
    try:
        v = row.get(col, default)
        if isinstance(v, str):
            v = v.replace(",", "")
        return float(v) if v != "" else default
    except (TypeError, ValueError):
        return default


def _parse_table(df, league_name):
    """Convert FBref standard stats DataFrame to list of player dicts."""
    # Flatten multi-level columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            f"{b}" if str(a).startswith("Unnamed") else f"{a}_{b}"
            for a, b in df.columns
        ]
    # Drop header-repeat rows and squad-summary rows
    df = df[df["Player"].notna() & (df["Player"] != "Player")].copy()
    if "Nation" in df.columns:
        df = df[df["Nation"].notna() & (df["Nation"] != "")].copy()
    df = df.reset_index(drop=True)

    min_col   = _col(df, "Playing Time_Min", "Min", "Playing Time_90s", "90s")
    games_col = _col(df, "Playing Time_MP", "MP")
    goals_col = _col(df, "Performance_Gls", "Gls", "Performance_G-PK", "G-PK")
    ast_col   = _col(df, "Performance_Ast", "Ast")
    xg_col    = _col(df, "Expected_xG", "xG")
    xa_col    = _col(df, "Expected_xAG", "xAG", "Expected_xA", "xA")
    npxg_col  = _col(df, "Expected_npxG", "npxG")
    shots_col = _col(df, "Standard_Sh", "Sh")
    kp_col    = _col(df, "KP", "key_passes")
    pos_col   = _col(df, "Pos", "Position")
    team_col  = _col(df, "Squad", "Team")

    players = []
    for _, row in df.iterrows():
        name = str(row.get("Player", "")).strip()
        if not name or name == "Player":
            continue

        minutes = _sf(row, min_col)
        if minutes < 1:
            continue
        games = max(1, int(_sf(row, games_col, 1)))

        npxg  = _sf(row, npxg_col)
        xa    = _sf(row, xa_col)
        xg    = _sf(row, xg_col)
        goals = _sf(row, goals_col)
        asts  = _sf(row, ast_col)
        shots = _sf(row, shots_col)
        kp    = _sf(row, kp_col)

        def p90(stat):
            return round(stat * 90 / minutes, 4) if minutes > 0 else 0.0

        npxg_p90 = p90(npxg)
        xa_p90   = p90(xa)
        chain_p90 = round((npxg_p90 + xa_p90) * CHAIN_MULTIPLIER, 4)

        pos_raw   = str(row.get(pos_col, "")) if pos_col else ""
        pos_group = _parse_position(pos_raw)
        if not pos_group:
            continue

        players.append({
            "name":              name,
            "norm_name":         _normalize(name),
            "team":              str(row.get(team_col, "")).strip() if team_col else "",
            "position":          pos_group,
            "minutes":           int(minutes),
            "games":             games,
            "chain_per90":       chain_p90,
            "xg_per90":          p90(xg),
            "xa_per90":          xa_p90,
            "npxg_per90":        npxg_p90,
            "goals_per90":       p90(goals),
            "assists_per90":     p90(asts),
            "shots_per90":       p90(shots),
            "key_passes_per90":  p90(kp),
            "buildup_per90":     0.0,   # not available on FBref
            "availability":      round(minutes / (games * 90), 3),
        })
    return players


# ── EPL index from collector cache ────────────────────────────────────────────

def _build_epl_index(collector_cache):
    """
    Build normalised EPL player index from existing collector_cache.json.
    Returns:
      epl_index : {norm_name: {season: feature_dict}}
      epl_teams : {norm_name: {season: team_name}}
    """
    epl_index = {}
    epl_teams = {}

    for key, players in collector_cache.items():
        if not key.startswith("EPL_"):
            continue
        try:
            season = int(key.split("_")[1])
        except (IndexError, ValueError):
            continue

        for p in players:
            name    = str(p.get("name", "")).strip()
            norm    = _normalize(name)
            minutes = float(p.get("time", 0))
            games   = max(1, int(p.get("games", 1)))

            def per90(stat_key):
                v = float(p.get(stat_key, 0))
                return round(v * 90 / minutes, 4) if minutes > 0 else 0.0

            feats = {
                "minutes":           minutes,
                "games":             games,
                "chain_per90":       per90("xGChain"),
                "xg_per90":          per90("xG"),
                "xa_per90":          per90("xA"),
                "npxg_per90":        per90("npxG"),
                "shots_per90":       per90("shots"),
                "key_passes_per90":  per90("key_passes"),
                "buildup_per90":     per90("xGBuildup"),
                "goals_per90":       per90("goals"),
                "assists_per90":     per90("assists"),
                "availability":      round(minutes / (games * 90), 3),
            }
            epl_index.setdefault(norm, {})[season] = feats
            epl_teams.setdefault(norm, {})[season]  = p.get("team", "")

    return epl_index, epl_teams


# ── Name matching ─────────────────────────────────────────────────────────────

def _find_epl_match(norm_name, target_season, epl_index, epl_norms_list):
    """
    Find norm_name in Understat EPL for target_season.
    Returns (features_dict, matched_key) or (None, None).
    """
    # 1. Exact match
    if norm_name in epl_index:
        feats = epl_index[norm_name].get(target_season)
        if feats and feats["minutes"] >= MIN_MINUTES_POST:
            return feats, norm_name

    # 2. Fuzzy match (only when exact fails — more expensive)
    matches = difflib.get_close_matches(norm_name, epl_norms_list, n=1, cutoff=FUZZY_CUTOFF)
    if matches:
        matched = matches[0]
        feats = epl_index[matched].get(target_season)
        if feats and feats["minutes"] >= MIN_MINUTES_POST:
            return feats, matched

    return None, None


# ── Main collection ───────────────────────────────────────────────────────────

def collect_fbref_instances(verbose=True):
    """
    Collect FBref→EPL transfer instances and save to fbref_transfer_instances.csv.
    Returns a DataFrame.
    """
    collector_cache = _load_cache(COLLECTOR_CACHE)
    if not collector_cache:
        print("ERROR: collector_cache.json not found.")
        print("Run python3 ml/data_collector.py first to populate the Understat cache.")
        sys.exit(1)

    epl_index, epl_teams = _build_epl_index(collector_cache)
    epl_norms_list = list(epl_index.keys())
    print(f"EPL index: {len(epl_norms_list)} unique players")

    # Build EPL presence sets per season (to skip players already in EPL)
    epl_present = {}
    for norm, seasons in epl_index.items():
        for s, feats in seasons.items():
            if feats["minutes"] >= 360:
                epl_present.setdefault(s, set()).add(norm)

    fbref_cache = _load_cache(FBREF_ML_CACHE)

    rows = []
    seen = set()   # (norm_name, post_season)

    for league_name, info in FBREF_LEAGUES.items():
        comp       = info["comp"]
        slug       = info["slug"]
        slug_old   = info.get("slug_old")
        difficulty = info["difficulty"]

        print(f"\n{'─'*65}")
        print(f"  {league_name}  (comp={comp}, difficulty={difficulty})")
        print(f"{'─'*65}")

        for season in SEASONS:
            cache_key = f"{league_name}_{season}"
            end_yr    = season + 1

            if cache_key in fbref_cache:
                players = fbref_cache[cache_key]
                if verbose and players:
                    print(f"    {season}-{end_yr}  [cached]  {len(players)} players")
            else:
                url = _fbref_url(comp, slug, season)
                if verbose:
                    print(f"    {season}-{end_yr}  fetching {url} ...", end=" ", flush=True)
                time.sleep(SLEEP_BETWEEN)
                df = _fetch_table(url, comp)

                # Fallback for older naming (e.g. Primeira Liga → Liga-NOS)
                if df is None and slug_old and season < 2021:
                    url2 = _fbref_url(comp, slug_old, season)
                    if verbose:
                        print(f"\n      retrying {url2} ...", end=" ", flush=True)
                    time.sleep(SLEEP_BETWEEN)
                    df = _fetch_table(url2, comp)

                if df is None:
                    if verbose:
                        print("no data")
                    fbref_cache[cache_key] = []
                    _save_cache(fbref_cache, FBREF_ML_CACHE)
                    continue

                players = _parse_table(df, league_name)
                # Store without norm_name (re-computed on load)
                fbref_cache[cache_key] = [
                    {k: v for k, v in p.items() if k != "norm_name"}
                    for p in players
                ]
                _save_cache(fbref_cache, FBREF_ML_CACHE)
                if verbose:
                    print(f"{len(players)} players")

            if not players:
                continue

            # Re-attach norm_name if loading from cache
            for p in players:
                if "norm_name" not in p:
                    p["norm_name"] = _normalize(p.get("name", ""))

            epl_this = epl_present.get(season, set())

            for p in players:
                norm_name = p["norm_name"]
                minutes   = float(p.get("minutes", 0))

                if minutes < MIN_MINUTES_PRE:
                    continue
                if norm_name in epl_this:
                    continue   # already playing in EPL — not a transfer target

                for gap in range(1, MAX_GAP + 1):
                    post_season = season + gap
                    if (norm_name, post_season) in seen:
                        continue

                    epl_feats, match_key = _find_epl_match(
                        norm_name, post_season, epl_index, epl_norms_list
                    )
                    if epl_feats is None:
                        continue

                    # N+2: player must not have been in EPL at N+1 (prevent duplicates)
                    if gap == 2:
                        mid_key = match_key or norm_name
                        mid_mins = epl_index.get(mid_key, {}).get(season + 1, {}).get("minutes", 0)
                        if mid_mins >= 360:
                            continue

                    # Year-on-year trend (chain_per90 vs previous season in same league)
                    prev_key     = f"{league_name}_{season - 1}"
                    prev_players = fbref_cache.get(prev_key, [])
                    prev_p = next(
                        (q for q in prev_players
                         if (_normalize(q.get("name", "")) == norm_name
                             and float(q.get("minutes", 0)) >= MIN_MINUTES_PRE)),
                        None,
                    )
                    if prev_p:
                        prev_chain = float(prev_p.get("chain_per90", 0))
                        pre_chain  = float(p.get("chain_per90", 0))
                        pre_trend  = ((pre_chain - prev_chain) / prev_chain
                                      if prev_chain > 0 else 0.0)
                        pre_trend_available = True
                    else:
                        pre_trend = 0.0
                        pre_trend_available = False

                    rows.append({
                        "name":                  p.get("name", ""),
                        "source_league":         league_name,
                        "transfer_season":       post_season,
                        "gap_years":             gap,
                        "position":              p.get("position", "M"),
                        "league_difficulty":     difficulty,
                        "pre_games":             p.get("games", 0),
                        "pre_minutes":           int(minutes),
                        "pre_goals_per90":       p.get("goals_per90", 0.0),
                        "pre_assists_per90":     p.get("assists_per90", 0.0),
                        "pre_xg_per90":          p.get("xg_per90", 0.0),
                        "pre_xa_per90":          p.get("xa_per90", 0.0),
                        "pre_chain_per90":       p.get("chain_per90", 0.0),
                        "pre_buildup_per90":     0.0,   # not available on FBref
                        "pre_npxg_per90":        p.get("npxg_per90", 0.0),
                        "pre_shots_per90":       p.get("shots_per90", 0.0),
                        "pre_key_passes_per90":  p.get("key_passes_per90", 0.0),
                        "pre_availability":      p.get("availability", 0.0),
                        "pre_trend":             round(pre_trend, 4),
                        "pre_trend_available":   int(pre_trend_available),
                        "age_at_transfer":       None,
                        "post_games":            int(epl_feats["games"]),
                        "post_minutes":          int(epl_feats["minutes"]),
                        "post_chain_per90":      epl_feats["chain_per90"],
                        "post_xg_per90":         epl_feats["xg_per90"],
                        "post_xa_per90":         epl_feats["xa_per90"],
                        "post_availability":     epl_feats["availability"],
                    })
                    seen.add((norm_name, post_season))

    print(f"\n{'─'*65}")
    print(f"Total FBref transfer instances found: {len(rows)}")

    if not rows:
        print("No instances found. Ensure collector_cache.json is populated "
              "with EPL data via data_collector.py.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Age enrichment from TM cache
    try:
        current_year = datetime.datetime.now().year
        tm_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tm_cache.json")
        with open(tm_path) as f:
            tm_cache = json.load(f)
        enriched = 0
        for row in rows:
            key   = row["name"].lower().strip()
            entry = tm_cache.get(key, {})
            age   = entry.get("age") if isinstance(entry, dict) else None
            if age and isinstance(age, (int, float)) and 15 < age < 50:
                years_ago = current_year - (row["transfer_season"] - 1)
                row["age_at_transfer"] = max(15, min(42, int(age) - years_ago))
                enriched += 1
        df = pd.DataFrame(rows)
        print(f"Age enriched: {enriched}/{len(rows)} from TM cache")
    except Exception as e:
        print(f"Age enrichment skipped: {e}")

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"\nSource breakdown:\n{df['source_league'].value_counts().to_string()}")
    print(f"\nPosition breakdown:\n{df['position'].value_counts().to_string()}")

    return df


if __name__ == "__main__":
    collect_fbref_instances()
