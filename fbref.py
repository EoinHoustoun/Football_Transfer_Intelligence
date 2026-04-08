# -*- coding: utf-8 -*-
"""
FBref player stats scraper for leagues not covered by Understat.

Adds: Eredivisie (NED), Primeira Liga (POR), Championship (ENG 2nd tier).
Stats are scraped from FBref's standard and shooting tables.

xGChain is not available on FBref — proxied as:
    chain_per90_proxy = (npxg_per90 + xa_per90) * 1.35
This preserves cross-player ordering within positions while acknowledging
it's an estimate (flagged via data_source="fbref").

Cache: fbref_cache.json, 6h TTL.
"""

import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

try:
    import pandas as pd
    _PANDAS_OK = True
except ImportError:
    _PANDAS_OK = False

FBREF_CACHE_FILE = os.path.join(os.path.dirname(__file__), "fbref_cache.json")
FBREF_CACHE_TTL  = 6 * 3600  # 6 hours

# xGChain proxy multiplier: FBref doesn't publish xGChain, so we approximate as
# (npxG/90 + xA/90) * _CHAIN_MULTIPLIER. Default 1.35; can be calibrated at runtime
# from Understat data via set_chain_multiplier().
_CHAIN_MULTIPLIER = 1.35


def set_chain_multiplier(multiplier):
    """Override the xGChain proxy multiplier with a data-calibrated value."""
    global _CHAIN_MULTIPLIER
    _CHAIN_MULTIPLIER = round(multiplier, 3)

# FBref league → {url, table_suffix, code, label, difficulty}
FBREF_LEAGUES = {
    "Eredivisie": {
        "url":       "https://fbref.com/en/comps/23/stats/Eredivisie-Stats",
        "table_id":  "stats_standard_23",
        "code":      "Eredivisie",
        "label":     "Eredivisie",
        "difficulty": 0.72,
    },
    "Primeira_Liga": {
        "url":       "https://fbref.com/en/comps/32/stats/Primeira-Liga-Stats",
        "table_id":  "stats_standard_32",
        "code":      "Primeira_Liga",
        "label":     "Primeira Liga",
        "difficulty": 0.74,
    },
    "Championship": {
        "url":       "https://fbref.com/en/comps/10/stats/Championship-Stats",
        "table_id":  "stats_standard_10",
        "code":      "Championship",
        "label":     "Championship",
        "difficulty": 0.80,
    },
}

_session = None


def _get_session():
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        })
    return _session


def _load_cache():
    if os.path.exists(FBREF_CACHE_FILE):
        try:
            with open(FBREF_CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_cache(cache):
    try:
        with open(FBREF_CACHE_FILE, "w") as f:
            json.dump(cache, f)
    except Exception:
        pass


def _fetch_fbref_table(url, table_id):
    """Fetch an FBref stats table. FBref wraps some tables in HTML comments."""
    try:
        r = _get_session().get(url, timeout=20)
        r.raise_for_status()
        # Uncomment FBref's hidden tables
        html = re.sub(r'<!--(.*?)-->', lambda m: m.group(1), r.text, flags=re.DOTALL)
        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table", {"id": table_id})
        if table is None:
            return None
        return pd.read_html(str(table))[0]
    except Exception as e:
        print(f"  FBref fetch error ({url}): {e}")
        return None


def _clean_df(df):
    """Flatten multi-level columns and drop squad/header rows."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            f"{b}" if str(a).startswith("Unnamed") else f"{a}_{b}"
            for a, b in df.columns
        ]
    # Drop rows where Player is the header repeat or NaN
    df = df[df["Player"].notna() & (df["Player"] != "Player")].copy()
    # Drop squad-level summary rows (they have no Nation or are "Squad Total")
    if "Nation" in df.columns:
        df = df[df["Nation"].notna() & (df["Nation"] != "")].copy()
    return df.reset_index(drop=True)


def _safe_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val, default=0):
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _per90(stat, minutes):
    if not minutes or minutes < 1:
        return 0.0
    return round(stat * 90 / minutes, 4)


def _parse_position(pos_str):
    """Map FBref position strings to our GK/D/M/F scheme."""
    if not pos_str or pos_str == "GK":
        return "GK" if pos_str == "GK" else None
    pos_str = str(pos_str).upper().strip()
    if "GK" in pos_str:
        return "GK"
    if pos_str.startswith("D"):
        return "D"
    if pos_str.startswith("M"):
        return "M"
    if pos_str.startswith("F") or pos_str.startswith("A"):
        return "F"
    # Combinations like "MF", "DF", "FW"
    if "F" in pos_str or "A" in pos_str:
        return "F"
    if "M" in pos_str:
        return "M"
    if "D" in pos_str:
        return "D"
    return "M"


def _col(df, *names):
    """Return first column that exists in df."""
    for n in names:
        if n in df.columns:
            return n
    return None


def _df_to_players(df, league_code, league_label, difficulty):
    """Convert cleaned FBref standard stats DataFrame to our player dict schema."""
    players = []
    for _, row in df.iterrows():
        name = str(row.get("Player", "")).strip()
        if not name or name == "Player":
            continue

        # Minutes played
        min_col = _col(df, "Playing Time_Min", "Min", "90s", "Playing Time_90s")
        minutes = _safe_float(row.get(min_col, 0)) if min_col else 0.0
        # FBref sometimes stores minutes as "1,234" with comma
        if isinstance(row.get(min_col), str):
            minutes = _safe_float(row.get(min_col, "0").replace(",", ""))

        if minutes < 1:
            continue

        games_col = _col(df, "Playing Time_MP", "MP", "Playing Time_Starts")
        games = _safe_int(row.get(games_col, 0)) if games_col else 0

        goals_col  = _col(df, "Performance_Gls", "Gls", "Performance_G-PK", "G-PK")
        assists_col = _col(df, "Performance_Ast", "Ast")
        xg_col     = _col(df, "Expected_xG", "xG")
        xa_col     = _col(df, "Expected_xAG", "xAG", "Expected_xA", "xA")
        npxg_col   = _col(df, "Expected_npxG", "npxG")
        shots_col  = _col(df, "Standard_Sh", "Sh")
        kp_col     = _col(df, "KP", "key_passes")

        goals   = _safe_float(row.get(goals_col,  0)) if goals_col  else 0.0
        assists = _safe_float(row.get(assists_col, 0)) if assists_col else 0.0
        xg      = _safe_float(row.get(xg_col,     0)) if xg_col     else 0.0
        xa      = _safe_float(row.get(xa_col,     0)) if xa_col     else 0.0
        npxg    = _safe_float(row.get(npxg_col,   0)) if npxg_col   else xg * 0.9
        shots   = _safe_float(row.get(shots_col,  0)) if shots_col  else 0.0
        kp      = _safe_float(row.get(kp_col,     0)) if kp_col     else 0.0

        pos_col = _col(df, "Pos", "Position")
        pos_raw = str(row.get(pos_col, "")) if pos_col else ""
        pos_group = _parse_position(pos_raw)
        if not pos_group:
            continue

        team_col = _col(df, "Squad", "Team", "team")
        team = str(row.get(team_col, "")).strip() if team_col else ""

        npxg_p90  = _per90(npxg,  minutes)
        xa_p90    = _per90(xa,    minutes)
        xg_p90    = _per90(xg,    minutes)
        shots_p90 = _per90(shots, minutes)
        kp_p90    = _per90(kp,    minutes)
        avail     = round(minutes / (games * 90), 3) if games > 0 else 0.0

        # xGChain proxy: FBref doesn't have it; approximate from npxG + xA
        chain_p90 = round((npxg_p90 + xa_p90) * _CHAIN_MULTIPLIER, 4)

        players.append({
            "player_name":  name,
            "name":         name,
            "team_title":   team,
            "team":         team,
            "league":       league_label,
            "league_code":  league_code,
            "position":     pos_group,
            "time":         int(minutes),
            "games":        games,
            "goals":        int(goals),
            "assists":      int(assists),
            "xG":           round(xg, 3),
            "xA":           round(xa, 3),
            "npxG":         round(npxg, 3),
            "xGChain":      round(chain_p90 * minutes / 90, 3),  # season total proxy
            "xGBuildup":    0.0,
            "shots":        int(shots),
            "key_passes":   int(kp),
            # Per-90 pre-computed
            "xg_per90":         xg_p90,
            "xa_per90":         xa_p90,
            "npxg_per90":       npxg_p90,
            "chain_per90":      chain_p90,
            "buildup_per90":    0.0,
            "shots_per90":      shots_p90,
            "key_passes_per90": kp_p90,
            "goals_per90":      _per90(goals,   minutes),
            "assists_per90":    _per90(assists, minutes),
            "availability":     avail,
            "data_source":      "fbref",      # flag for UI
            "chain_estimated":  True,         # chain_per90 is a proxy
        })

    return players


def get_fbref_players(season_year=None):
    """
    Return all players from FBref extra leagues (Eredivisie, Primeira Liga, Championship).
    Uses fbref_cache.json with 6h TTL.
    season_year is ignored (FBref pages always show current season).
    """
    if not _PANDAS_OK:
        return []

    cache = _load_cache()
    now = time.time()
    cache_key = "all_players"

    cached = cache.get(cache_key, {})
    if cached.get("ts", 0) + FBREF_CACHE_TTL > now:
        return cached.get("players", [])

    print("Fetching FBref extra leagues (Eredivisie, Primeira Liga, Championship)...")
    all_players = []

    for league_name, cfg in FBREF_LEAGUES.items():
        time.sleep(4)  # FBref rate limit
        df = _fetch_fbref_table(cfg["url"], cfg["table_id"])
        if df is None:
            print(f"  Could not fetch {league_name}")
            continue
        try:
            df = _clean_df(df)
            players = _df_to_players(df, cfg["code"], cfg["label"], cfg["difficulty"])
            print(f"  {league_name}: {len(players)} players")
            all_players.extend(players)
        except Exception as e:
            print(f"  Error parsing {league_name}: {e}")
        time.sleep(4)

    cache[cache_key] = {"ts": now, "players": all_players}
    _save_cache(cache)
    print(f"FBref: {len(all_players)} players total\n")
    return all_players
