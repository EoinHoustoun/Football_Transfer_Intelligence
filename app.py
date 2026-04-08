# -*- coding: utf-8 -*-
import asyncio
import aiohttp
import json
import os
import sys
import time
import itertools
from understat import Understat
from flask import Flask, jsonify, request, render_template
from transfermarkt import bulk_get_values, bulk_get_profiles, bulk_get_injuries
from fpl_data import get_fpl_enrichment, fpl_data as _fpl_data

# ML predictor (optional — falls back to hardcoded LEAGUE_DIFFICULTY if model absent)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ml"))
try:
    from predict import predict_adaptation, predict_with_confidence, model_available, model_metrics, model_metrics_cl
    _ML_AVAILABLE = model_available()
except ImportError:
    _ML_AVAILABLE = False
    def predict_adaptation(player, league_code): return None
    def predict_with_confidence(player, league_code): return None, None
    def model_available(): return False
    def model_metrics(): return None
    def model_metrics_cl(): return None

app = Flask(__name__)

from datetime import datetime

def _current_season():
    """
    Understat uses the calendar year the season starts.
    PL season runs Aug–May, so from June onwards we're in the new season.
    e.g. in March 2026 → season "2025" (2025-26)
    """
    now = datetime.utcnow()
    return str(now.year - 1 if now.month < 6 else now.year)

SEASON = _current_season()   # "2025" as of March 2026

@app.before_request
def _refresh_season():
    """Keep SEASON current if the app runs over a season boundary without restart."""
    global SEASON
    SEASON = _current_season()

# All leagues understat supports
ALL_LEAGUES = ["EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1"]

LEAGUE_LABELS = {
    "EPL":           "Premier League",
    "La_liga":       "La Liga",
    "Bundesliga":    "Bundesliga",
    "Serie_A":       "Serie A",
    "Ligue_1":       "Ligue 1",
    "Eredivisie":    "Eredivisie",
    "Primeira_Liga": "Primeira Liga",
    "Championship":  "Championship",
}

# League difficulty multipliers — reflects how the PL compares to each league
LEAGUE_DIFFICULTY = {
    "EPL":        1.00,
    "La_liga":    0.88,
    "Bundesliga": 0.87,
    "Serie_A":    0.82,
    "Ligue_1":    0.78,
}

# Sub-position labels based on understat position strings
SUBPOSITION_LABELS = {
    "GK":    "Goalkeeper",
    "D":     "Centre-Back",
    "D M":   "Def. Midfielder",
    "M D":   "Def. Midfielder",
    "M":     "Midfielder",
    "M F":   "Att. Midfielder",
    "F M":   "Att. Midfielder",
    "F":     "Forward",
    "F S":   "Forward",
}

# Transfermarkt detailed position strings → short code
TM_POSITION_MAP = {
    "Goalkeeper":         "GK",
    "Centre-Back":        "CB",
    "Left-Back":          "LB",
    "Right-Back":         "RB",
    "Defensive Midfield": "CDM",
    "Central Midfield":   "CM",
    "Attacking Midfield": "CAM",
    "Left Midfield":      "LM",
    "Right Midfield":     "RM",
    "Left Winger":        "LW",
    "Right Winger":       "RW",
    "Second Striker":     "SS",
    "Centre-Forward":     "ST",
    # Generic TM labels
    "Defender":           "CB",   # TM uses this for versatile defenders — default to CB
    "Midfield":           "CM",
    "Attack":             "ST",
    "Striker":            "ST",
    "Winger":             "LW",
}

# TM position string → traditional shirt number (1–11 system)
# 1=GK, 2=RB, 3=LB, 4=CB, 5=CB2/SW, 6=CDM, 7=LW/LM, 8=CM, 9=ST, 10=CAM, 11=RW/RM
TM_POSITION_TO_SHIRT = {
    "Goalkeeper":         1,
    "Right-Back":         2,
    "Left-Back":          3,
    "Centre-Back":        4,
    "Sweeper":            5,
    "Defensive Midfield": 6,
    "Left Midfield":      7,
    "Left Winger":        7,
    "Central Midfield":   8,
    "Centre-Forward":     9,
    "Second Striker":     9,
    "Attack":             9,
    "Striker":            9,
    "Attacking Midfield": 10,
    "Right Midfield":     11,
    "Right Winger":       11,
    # Generic fallbacks
    "Defender":           4,
    "Midfield":           8,
    "Winger":             7,
}

# Shirt number → position label shown on the pitch
SHIRT_LABEL = {
    1: "GK",  2: "RB",  3: "LB",  4: "CB",  5: "SW",
    6: "CDM", 7: "LW",  8: "CM",  9: "ST", 10: "CAM", 11: "RW",
}

# Shirt number → primary group (GK/D/M/F)
SHIRT_TO_GROUP = {
    1: "GK",
    2: "D", 3: "D", 4: "D", 5: "D",
    6: "M", 7: "M", 8: "M", 10: "M",
    9: "F",
    11: "M",  # wingers are midfield-group for counting purposes
}

# Short code → primary group (for filtering)
TM_CODE_TO_GROUP = {
    "GK": "GK",
    "CB": "D", "LB": "D", "RB": "D",
    "CDM": "M", "CM": "M", "CAM": "M",
    "LM": "M", "RM": "M", "LW": "M", "RW": "M",
    "SS": "F", "ST": "F",
}

# Which sub-positions belong to each group (for UI filter buttons)
GROUP_SUBPOSITIONS = {
    "GK": [("GK",  "Goalkeeper")],
    "D":  [("CB",  "Centre-Back"), ("LB", "Left-Back"), ("RB", "Right-Back")],
    "M":  [("CDM", "Def. Mid"), ("CM", "Central Mid"), ("CAM", "Att. Mid"),
           ("LM",  "Left Mid"), ("RM", "Right Mid"), ("LW", "Left Wing"), ("RW", "Right Wing")],
    "F":  [("ST",  "Striker"), ("SS", "Second Striker")],
}

# Disk cache for PL team list (derived live from understat, avoids stale hardcoding)
TEAMS_CACHE_FILE = os.path.join(os.path.dirname(__file__), "teams_cache.json")
TEAMS_CACHE_TTL  = 24 * 3600  # refresh once a day


async def _fetch_pl_teams():
    """Fetch current PL clubs from understat and filter out mid-season loan combos."""
    async with aiohttp.ClientSession() as session:
        u = Understat(session)
        players = await u.get_league_players("EPL", SEASON)
    raw_teams = set(p["team_title"] for p in players)
    # Combined entries like "Arsenal,Fulham" mean a loan/transfer — skip them
    return sorted(t for t in raw_teams if "," not in t)


def get_pl_teams():
    if os.path.exists(TEAMS_CACHE_FILE):
        try:
            with open(TEAMS_CACHE_FILE) as f:
                cached = json.load(f)
            if cached.get("season") == SEASON and time.time() - cached.get("ts", 0) < TEAMS_CACHE_TTL:
                return cached["teams"]
        except Exception:
            pass

    teams = asyncio.run(_fetch_pl_teams())
    try:
        with open(TEAMS_CACHE_FILE, "w") as f:
            json.dump({"season": SEASON, "ts": time.time(), "teams": teams}, f)
    except Exception:
        pass
    return teams

POSITION_MAP = {
    "GK": "Goalkeeper",
    "D":  "Defenders",
    "M":  "Midfielders",
    "F":  "Forwards",
}

# Disk cache for all-league player data (expensive fetch: ~5 requests)
PLAYERS_CACHE_FILE   = os.path.join(os.path.dirname(__file__), "players_cache.json")
PLAYERS_CACHE_TTL    = 6 * 3600  # 6 hours
SHORTLIST_FILE       = os.path.join(os.path.dirname(__file__), "shortlist_history.json")
FORM_CACHE_FILE      = os.path.join(os.path.dirname(__file__), "form_cache.json")
FORM_CACHE_TTL       = 6 * 3600  # 6 hours
HISTORY_CACHE_FILE   = os.path.join(os.path.dirname(__file__), "history_cache.json")
# History stores previous seasons' all-league player data — no TTL, past seasons don't change

# FBref extra leagues (Eredivisie, Primeira Liga, Championship) — optional
try:
    from fbref import get_fbref_players, FBREF_LEAGUES, set_chain_multiplier as _set_chain_multiplier
    _FBREF_AVAILABLE = True
except ImportError:
    _FBREF_AVAILABLE = False
    def get_fbref_players(season_year=None): return []
    def _set_chain_multiplier(m): pass
    FBREF_LEAGUES = {}

# Calibrated scoring weights from ml/calibrate_weights.py (optional, data-driven)
_CALIBRATED_WEIGHTS_FILE = os.path.join(os.path.dirname(__file__), "ml", "calibrated_weights.json")
try:
    with open(_CALIBRATED_WEIGHTS_FILE) as _f:
        _CALIBRATED_WEIGHTS = json.load(_f)
except Exception:
    _CALIBRATED_WEIGHTS = {}

# Extended difficulty map including FBref leagues
LEAGUE_DIFFICULTY.update({
    "Eredivisie":    0.72,
    "Primeira_Liga": 0.74,
    "Championship":  0.80,
})


# ─── Helpers ──────────────────────────────────────────────────────────────────

_COMPOUND_POS_GROUP = {
    "D M": "M",   # CDM — midfielder, not a pure defender
    "M D": "M",
    "M F": "M",   # attacking mid — still a midfielder
    "F M": "F",
    "F S": "F",
}

# TM cache loaded once at module level for shirt-number lookups
_TM_CACHE_PATH = os.path.join(os.path.dirname(__file__), "tm_cache.json")
def _get_tm_cache():
    try:
        with open(_TM_CACHE_PATH) as _f:
            return json.load(_f)
    except Exception:
        return {}

_tm_cache_data = None  # lazily loaded

def _tm_cache():
    global _tm_cache_data
    if _tm_cache_data is None:
        _tm_cache_data = _get_tm_cache()
    return _tm_cache_data


# Understat position string → fallback shirt number
_UNDERSTAT_SHIRT_FALLBACK = {
    "GK":  1,
    "D":   4,   "D M": 6, "M D": 6, "D F": 7,
    "M":   8,   "M F": 10, "F M": 10,
    "F":   9,   "F S": 9,
    "S":   9,   # Understat sometimes uses bare "S" for striker
}

def shirt_number(player_name: str, understat_pos: str) -> int:
    """
    Return traditional shirt number (1-11) for a player.
    Prefers TM position from cache; falls back to Understat approximation.
    """
    key = (player_name or "").strip().lower()
    entry = _tm_cache().get(key, {})
    tm_pos = entry.get("tm_position")
    if tm_pos and tm_pos in TM_POSITION_TO_SHIRT:
        return TM_POSITION_TO_SHIRT[tm_pos]
    # Understat fallback
    us = (understat_pos or "").strip()
    if us in _UNDERSTAT_SHIRT_FALLBACK:
        return _UNDERSTAT_SHIRT_FALLBACK[us]
    # Try first token
    first = us.split()[0] if us else ""
    return _UNDERSTAT_SHIRT_FALLBACK.get(first, 8)  # default CM

def shirt_group(num: int) -> str:
    """Return primary group (GK/D/M/F) for a shirt number."""
    return SHIRT_TO_GROUP.get(num, "M")


def primary_position(pos_str):
    pos_str = (pos_str or "").strip()
    if pos_str in _COMPOUND_POS_GROUP:
        return _COMPOUND_POS_GROUP[pos_str]
    tokens = [t for t in pos_str.split() if t in POSITION_MAP]
    return tokens[0] if tokens else None

def sub_position_label(pos_str):
    """Return a descriptive sub-position label for the full position string."""
    pos_str = (pos_str or "").strip()
    if pos_str in SUBPOSITION_LABELS:
        return SUBPOSITION_LABELS[pos_str]
    # Fall back to primary position label
    primary = primary_position(pos_str)
    return POSITION_MAP.get(primary, pos_str) if primary else pos_str

def safe_float(v, default=0.0):
    try:    return float(v)
    except: return default

def safe_int(v, default=0):
    try:    return int(v)
    except: return default

def per90(stat, minutes):
    return round((stat / minutes) * 90, 3) if minutes >= 45 else 0.0

def age_factor(age):
    """
    Age-based multiplier for fit/quality score.
    Peak is 26-28 in elite football. Decline is gradual, not a cliff.
    Under-21s carry upside but haven't proven themselves at top level.
    """
    if age is None: return 1.0
    if age < 19:    return 0.90   # too young — unproven at top level
    if age <= 21:   return 1.02   # emerging — upside but raw
    if age <= 24:   return 1.08   # developing prime — sell-on value too
    if age <= 27:   return 1.12   # prime — best transfer window
    if age <= 29:   return 1.06   # still very good, early decline
    if age <= 31:   return 0.97   # mild decline
    if age <= 33:   return 0.87   # clear decline
    return 0.75                   # veteran — short-term option only


# ─── Data Fetching ────────────────────────────────────────────────────────────

async def _fetch_team(team_name):
    async with aiohttp.ClientSession() as session:
        u = Understat(session)
        results = await u.get_team_results(team_name, SEASON)
        players = await u.get_team_players(team_name, SEASON)
    return results, players


def fetch_team(team_name):
    return asyncio.run(_fetch_team(team_name))


async def _fetch_all_leagues():
    """Fetch player data from all 5 major leagues concurrently."""
    async with aiohttp.ClientSession() as session:
        u = Understat(session)
        tasks = [u.get_league_players(lg, SEASON) for lg in ALL_LEAGUES]
        results = await asyncio.gather(*tasks)

    # Tag each player with their league
    tagged = []
    for league, players in zip(ALL_LEAGUES, results):
        for p in players:
            p["league"] = league
        tagged.extend(players)
    return tagged


def get_all_league_players():
    """Return all-league players (Understat + FBref extras), using disk cache."""
    if os.path.exists(PLAYERS_CACHE_FILE):
        try:
            with open(PLAYERS_CACHE_FILE) as f:
                cached = json.load(f)
            if (cached.get("season") == SEASON
                    and time.time() - cached.get("ts", 0) < PLAYERS_CACHE_TTL):
                return cached["players"]
        except Exception:
            pass

    players = asyncio.run(_fetch_all_leagues())

    # Calibrate FBref xGChain multiplier from live Understat data.
    # For players with both xGChain and (npxG + xA), compute the median ratio
    # so FBref's proxy uses a data-driven constant rather than the hardcoded 1.35.
    if _FBREF_AVAILABLE:
        ratios = []
        for p in players:
            mins = safe_int(p.get("time", 0))
            if mins < 360:
                continue
            chain = safe_float(p.get("xGChain", 0))
            npxg  = safe_float(p.get("npxG", 0))
            xa    = safe_float(p.get("xA", 0))
            denom = npxg + xa
            if denom > 0.1 and chain > 0:
                ratios.append(chain / denom)
        if len(ratios) >= 20:
            ratios.sort()
            median = ratios[len(ratios) // 2]
            _set_chain_multiplier(max(1.0, min(2.5, median)))

    # Merge in FBref extra leagues (Eredivisie, Primeira Liga, Championship)
    if _FBREF_AVAILABLE:
        try:
            fbref_players = get_fbref_players()
            players.extend(fbref_players)
        except Exception:
            pass

    try:
        with open(PLAYERS_CACHE_FILE, "w") as f:
            json.dump({"season": SEASON, "ts": time.time(), "players": players}, f)
    except Exception:
        pass

    return players


# ─── Historical Season Data ────────────────────────────────────────────────────

async def _fetch_all_leagues_season(season):
    """Fetch all-league player stats for a specific past season."""
    async with aiohttp.ClientSession() as session:
        u = Understat(session)
        tasks = [u.get_league_players(lg, season) for lg in ALL_LEAGUES]
        results = await asyncio.gather(*tasks)
    tagged = []
    for league, players in zip(ALL_LEAGUES, results):
        for p in players:
            p["league"] = league
        tagged.extend(players)
    return tagged


def get_history_players(season):
    """
    Return all-league players for a past season, permanently cached.
    Past season data never changes so there is no TTL.
    """
    if os.path.exists(HISTORY_CACHE_FILE):
        try:
            with open(HISTORY_CACHE_FILE) as f:
                cached = json.load(f)
            if season in cached:
                return cached[season].get("players", [])
        except Exception:
            pass

    players = asyncio.run(_fetch_all_leagues_season(season))

    try:
        existing = {}
        if os.path.exists(HISTORY_CACHE_FILE):
            with open(HISTORY_CACHE_FILE) as f:
                existing = json.load(f)
        existing[season] = {"players": players, "season": season, "ts": time.time()}
        with open(HISTORY_CACHE_FILE, "w") as f:
            json.dump(existing, f)
    except Exception:
        pass

    return players


def build_history_index(history_players):
    """
    Build a lookup dict {player_id (str) → player_dict} from a list of
    historical season players. Used for O(1) trajectory lookups.
    """
    idx = {}
    for p in history_players:
        pid = str(p.get("id", "")).strip()
        if pid:
            idx[pid] = p
    return idx


def build_name_history_index(history_players):
    """
    Build a lookup dict {name_lower → player_dict} from historical season players.
    Used for multi-season stat blending. Keyed by name so FBref players can also match.
    """
    idx = {}
    for p in history_players:
        nk = (p.get("player_name") or p.get("name", "")).lower().strip()
        if nk:
            idx[nk] = p
    return idx


def _blend_player_stats(stats, hist1_idx, hist2_idx, league_code, games_played):
    """
    Weighted blend of current + up to 2 previous seasons' per-90 stats.
    Only includes a previous season if:
      - player was in the same league (same league_code)
      - played ≥ 360 minutes that season
    Weights: current=0.50, prev=0.30, prev_prev=0.20 (normalised to available seasons).
    Returns updated stats dict with blended values + seasons_blended count.
    """
    nk = stats.get("name", "").lower().strip()

    # Entries: list of (per90_dict, weight)
    entries = [(
        {
            "chain_per90": stats["chain_per90"],
            "xg_per90":    stats["xg_per90"],
            "xa_per90":    stats["xa_per90"],
            "npxg_per90":  stats.get("npxg_per90", stats["xg_per90"]),
            "availability": stats["availability"],
        },
        0.50,
    )]

    for hist_idx, weight in [(hist1_idx, 0.30), (hist2_idx, 0.20)]:
        prev = hist_idx.get(nk)
        if not prev:
            continue
        if prev.get("league", "") != league_code:
            continue
        prev_mins = safe_int(prev.get("time", 0))
        if prev_mins < 360:
            continue
        prev_gms = safe_int(prev.get("games", 0))
        entries.append((
            {
                "chain_per90": per90(safe_float(prev.get("xGChain", 0)), prev_mins),
                "xg_per90":    per90(safe_float(prev.get("xG", 0)),      prev_mins),
                "xa_per90":    per90(safe_float(prev.get("xA", 0)),       prev_mins),
                "npxg_per90":  per90(safe_float(prev.get("npxG", 0)),     prev_mins),
                "availability": round(prev_gms / 38, 3),  # full prev seasons = 38 games
            },
            weight,
        ))

    if len(entries) == 1:
        stats["seasons_blended"] = 1
        return stats  # nothing to blend

    total_w = sum(w for _, w in entries)
    for key in ("chain_per90", "xg_per90", "xa_per90", "npxg_per90", "availability"):
        stats[key] = round(sum(e[key] * w for e, w in entries) / total_w, 4)

    stats["seasons_blended"] = len(entries)
    return stats


def enrich_trajectory(player, history_index):
    """
    Add trajectory fields to a player dict in-place using previous-season data.

    Compares a rate-based composite (chain/90 + xG+xA/90) between the current
    season and the previous season. Availability is excluded to avoid dependency
    on knowing prev-season games_played.

    Adds:
        trajectory        — "rising" | "stable" | "declining" | None (no prev data)
        trajectory_pct    — % change in composite score vs prev season
        prev_xg_per90     — previous season xG/90
        prev_xa_per90     — previous season xA/90
        prev_chain_per90  — previous season chain/90
        prev_minutes      — previous season minutes played
    """
    pid = str(player.get("player_id", "")).strip()
    if not pid or pid not in history_index:
        player["trajectory"]    = None
        player["trajectory_pct"] = None
        return

    prev = history_index[pid]
    prev_mins = safe_int(prev.get("time", 0))
    if prev_mins < 360:
        player["trajectory"]    = None
        player["trajectory_pct"] = None
        return

    prev_chain = per90(safe_float(prev.get("xGChain", 0)), prev_mins)
    prev_xg    = per90(safe_float(prev.get("xG",      0)), prev_mins)
    prev_xa    = per90(safe_float(prev.get("xA",      0)), prev_mins)
    prev_composite = prev_chain * 0.5 + (prev_xg + prev_xa) * 0.5

    curr_chain = player.get("chain_per90", 0)
    curr_xg    = player.get("xg_per90",   0)
    curr_xa    = player.get("xa_per90",   0)
    curr_composite = curr_chain * 0.5 + (curr_xg + curr_xa) * 0.5

    if prev_composite > 0.01:
        pct = (curr_composite - prev_composite) / prev_composite * 100
        if pct > 15:
            traj = "rising"
        elif pct < -15:
            traj = "declining"
        else:
            traj = "stable"
        player["trajectory"]     = traj
        player["trajectory_pct"] = round(pct, 1)
    else:
        player["trajectory"]     = None
        player["trajectory_pct"] = None

    player["prev_xg_per90"]    = round(prev_xg, 3)
    player["prev_xa_per90"]    = round(prev_xa, 3)
    player["prev_chain_per90"] = round(prev_chain, 3)
    player["prev_minutes"]     = prev_mins

    # Consistency label — how stable is the output across the two seasons?
    if player["trajectory_pct"] is not None:
        pct = abs(player["trajectory_pct"])
        if pct < 15:
            player["consistency"] = "high"
        elif pct < 30:
            player["consistency"] = "medium"
        else:
            player["consistency"] = "low"
    else:
        player["consistency"] = None


# ─── Team Analysis ────────────────────────────────────────────────────────────

def _match_stats(matches, team_name):
    """Aggregate xG/goals/W/D/L from a list of match result dicts."""
    xg_for = xg_against = goals_for = goals_against = 0.0
    wins = draws = losses = 0
    for r in matches:
        is_home = r["h"]["title"] == team_name
        gf = safe_int(r["goals"]["h"]  if is_home else r["goals"]["a"])
        ga = safe_int(r["goals"]["a"]  if is_home else r["goals"]["h"])
        xg_for      += safe_float(r["xG"]["h"] if is_home else r["xG"]["a"])
        xg_against  += safe_float(r["xG"]["a"] if is_home else r["xG"]["h"])
        goals_for   += gf
        goals_against += ga
        if gf > ga:   wins   += 1
        elif gf == ga: draws += 1
        else:          losses += 1
    n = len(matches)
    att_eff = goals_for   / xg_for      if xg_for      else 1.0
    def_eff = goals_against / xg_against if xg_against else 1.0
    return {
        "games":          n,
        "xg_for":         round(xg_for, 2),
        "xg_against":     round(xg_against, 2),
        "goals_for":      goals_for,
        "goals_against":  goals_against,
        "att_efficiency": round(att_eff, 3),
        "def_efficiency": round(def_eff, 3),
        "wins":           wins,
        "draws":          draws,
        "losses":         losses,
    }


def analyse_team(team_name, results, players):
    # Sort completed matches chronologically (oldest first)
    completed = sorted(
        [r for r in results if r.get("isResult")],
        key=lambda r: r.get("datetime", "")
    )

    season_stats = _match_stats(completed, team_name)
    last10_stats = _match_stats(completed[-10:], team_name)

    games = season_stats["games"]

    # Use full-season efficiency to determine primary weakness
    att_eff = season_stats["att_efficiency"]
    def_eff = season_stats["def_efficiency"]
    att_gap = att_eff - 1.0
    def_gap = def_eff - 1.0
    primary_weakness = "defensive" if def_gap > -att_gap else "attacking"

    overview = {
        **season_stats,
        "primary_weakness": primary_weakness,
        "form_last10":      last10_stats,
    }

    positions = {}
    for p in players:
        pos = primary_position(p.get("position", ""))
        if pos is None:
            continue
        minutes = safe_int(p.get("time", 0))
        xg      = safe_float(p.get("xG", 0))
        xa      = safe_float(p.get("xA", 0))
        chain   = safe_float(p.get("xGChain", 0))
        gms     = safe_int(p.get("games", 0))

        b = positions.setdefault(pos, {
            "players": [], "total_minutes": 0,
            "total_xg": 0, "total_xa": 0, "total_chain": 0, "total_games": 0,
        })
        b["players"].append({
            "name":         p.get("player_name"),
            "minutes":      minutes,
            "games":        gms,
            "xg_per90":     per90(xg, minutes),
            "xa_per90":     per90(xa, minutes),
            "chain_per90":  per90(chain, minutes),
            "availability": round(gms / games, 3) if games else 0,
        })
        b["total_minutes"] += minutes
        b["total_xg"]      += xg
        b["total_xa"]      += xa
        b["total_chain"]   += chain
        b["total_games"]   += gms

    # Position-specific chain_per90 benchmarks — GK naturally lower than forwards
    # Used to normalise weakness score so all positions are on a comparable scale
    CHAIN_BENCH = {"GK": 0.30, "D": 0.55, "M": 0.70, "F": 0.65}

    pos_scores = {}
    for pos, data in positions.items():
        mins      = data["total_minutes"]
        n         = len(data["players"])
        avg_avail = (data["total_games"] / n / games) if (n and games) else 0
        chain_p90 = per90(data["total_chain"], mins)
        bench     = CHAIN_BENCH.get(pos, 0.60)
        # Normalise: 0 = at benchmark, positive = below (weak)
        chain_gap = max(0, bench - chain_p90) / bench
        weakness  = round((1 - avg_avail) * 0.45 + chain_gap * 0.55, 4)

        pos_scores[pos] = {
            "label":            POSITION_MAP.get(pos, pos),
            "num_players":      n,
            "avg_availability": round(avg_avail, 3),
            "chain_per90":      round(chain_p90, 3),
            "weakness_score":   weakness,
            "players":          sorted(data["players"], key=lambda x: -x["minutes"]),
        }

    if primary_weakness == "defensive":
        candidates = [p for p in pos_scores if p == "D"]
    else:
        candidates = [p for p in pos_scores if p in ("F", "M")]
    if not candidates:
        candidates = [p for p in pos_scores if p != "GK"] or list(pos_scores.keys())

    priority_pos = max(candidates, key=lambda p: pos_scores[p]["weakness_score"])
    return overview, pos_scores, priority_pos


# ─── Playing Style ────────────────────────────────────────────────────────────

# Each archetype defines scoring weights for: chain buildup, availability, direct xG+xA output.
# These directly replace the hardcoded weights in quality_raw, so style genuinely changes rankings.
STYLE_ARCHETYPES = {
    "Possession": {
        "desc":    "Patient build-up, high ball retention, midfield dominance",
        "icon":    "🔵",
        "chain_w": 0.58, "avail_w": 0.17, "xg_xa_w": 0.25,
        # Values players most involved in build-up chains; direct output secondary
    },
    "High Press": {
        "desc":    "Aggressive pressing, vertical transitions, high intensity",
        "icon":    "🟢",
        "chain_w": 0.38, "avail_w": 0.32, "xg_xa_w": 0.30,
        # Fitness (availability) weighted heavily — pressing demands constant effort
    },
    "Counter-Attack": {
        "desc":    "Compact shape, rapid transitions, clinical in front of goal",
        "icon":    "⚡",
        "chain_w": 0.18, "avail_w": 0.27, "xg_xa_w": 0.55,
        # Direct threat dominates — goals and assists matter most in transition
    },
    "Direct": {
        "desc":    "Physical, direct play, wide areas, set-piece threat",
        "icon":    "💪",
        "chain_w": 0.28, "avail_w": 0.32, "xg_xa_w": 0.40,
        # Balanced but skewed toward output; less reliance on build-up chains
    },
}


def classify_team_style(overview, pos_scores):
    """
    Classify a team's playing style archetype from already-computed season data.
    Uses continuous scoring across 4 archetypes — no hard thresholds.

    Returns: (archetype_name, style_dict, metrics_dict)
    """
    games = overview.get("games", 0)
    if games < 5:
        return "Direct", {**STYLE_ARCHETYPES["Direct"], "name": "Direct"}, {}

    att_rate   = overview["xg_for"]     / games   # xG created per game
    def_rate   = overview["xg_against"] / games   # xG conceded per game
    att_eff    = overview["att_efficiency"]        # goals / xG (>1 = clinical)

    # Possession score: avg chain_per90 across outfield positions
    chains = [pos_scores[p]["chain_per90"] for p in ("D", "M", "F") if p in pos_scores]
    poss   = sum(chains) / len(chains) if chains else 0.5

    # Score each archetype on continuous metrics (higher = better match)
    arch_scores = {
        # Possession: high chain involvement + solid defensively
        "Possession":     poss * 2.2 + max(0.0, 1.4 - def_rate),
        # High Press: high attacking output + open games (high def_rate) + some chain
        "High Press":     att_rate * 1.4 + def_rate * 0.8 + poss * 0.4,
        # Counter: compact (low def_rate) + clinical (high att_eff) + low att_rate
        "Counter-Attack": max(0.0, 1.6 - att_rate) + att_eff + max(0.0, 1.4 - def_rate) * 1.2,
        # Direct: low chain + attacking output
        "Direct":         att_rate * 0.9 + max(0.0, 1.1 - poss) * 1.5,
    }

    archetype = max(arch_scores, key=lambda k: arch_scores[k])

    # Confidence: how dominant is the top score vs second?
    sorted_scores = sorted(arch_scores.values(), reverse=True)
    confidence    = round((sorted_scores[0] - sorted_scores[1]) / sorted_scores[0], 2) if sorted_scores[0] else 0

    metrics = {
        "att_rate":        round(att_rate, 2),
        "def_rate":        round(def_rate, 2),
        "possession_score": round(poss, 2),
        "confidence":      confidence,
        "arch_scores":     {k: round(v, 3) for k, v in arch_scores.items()},
    }

    return archetype, {**STYLE_ARCHETYPES[archetype], "name": archetype}, metrics


# Position-specific style weights: same 4 archetypes but weights vary by position.
# A Counter-Attack forward should be a pure finisher (xg_xa_w=0.70), but a
# Counter-Attack defender needs reliability and launch passes (avail_w=0.50).
STYLE_WEIGHTS_BY_POS = {
    # Possession: build-up dominates, everyone involved in chains
    "Possession": {
        "GK": {"chain_w": 0.35, "avail_w": 0.40, "xg_xa_w": 0.25},  # sweeper-keeper
        "D":  {"chain_w": 0.55, "avail_w": 0.22, "xg_xa_w": 0.23},  # ball-playing CBs/FBs
        "M":  {"chain_w": 0.60, "avail_w": 0.15, "xg_xa_w": 0.25},  # metronome midfielders
        "F":  {"chain_w": 0.35, "avail_w": 0.15, "xg_xa_w": 0.50},  # press + link-up + output
    },
    # High Press: fitness essential, everyone presses and transitions quickly
    "High Press": {
        "GK": {"chain_w": 0.22, "avail_w": 0.50, "xg_xa_w": 0.28},
        "D":  {"chain_w": 0.30, "avail_w": 0.38, "xg_xa_w": 0.32},  # press + recovery runs
        "M":  {"chain_w": 0.35, "avail_w": 0.30, "xg_xa_w": 0.35},  # press + transition
        "F":  {"chain_w": 0.25, "avail_w": 0.28, "xg_xa_w": 0.47},  # press high + finish
    },
    # Counter-Attack: compact defending, explosive transitions, clinical finishing
    # Note: Forward xg_xa_w capped at 0.48 (not 0.70) because finishing_mult in Phase 4b
    # already boosts forwards who outperform their npxG — avoids double-counting
    "Counter-Attack": {
        "GK": {"chain_w": 0.18, "avail_w": 0.52, "xg_xa_w": 0.30},
        "D":  {"chain_w": 0.20, "avail_w": 0.45, "xg_xa_w": 0.35},
        "M":  {"chain_w": 0.28, "avail_w": 0.35, "xg_xa_w": 0.37},
        "F":  {"chain_w": 0.25, "avail_w": 0.27, "xg_xa_w": 0.48},  # finishing_mult covers edge
    },
    # Direct: physical, wide areas, set-pieces, direct balls
    "Direct": {
        "GK": {"chain_w": 0.18, "avail_w": 0.48, "xg_xa_w": 0.34},
        "D":  {"chain_w": 0.20, "avail_w": 0.40, "xg_xa_w": 0.40},
        "M":  {"chain_w": 0.25, "avail_w": 0.33, "xg_xa_w": 0.42},
        "F":  {"chain_w": 0.22, "avail_w": 0.28, "xg_xa_w": 0.50},  # finishing_mult covers edge
    },
}


# ─── Player Form ───────────────────────────────────────────────────────────────

def _load_form_cache():
    if os.path.exists(FORM_CACHE_FILE):
        try:
            with open(FORM_CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_form_cache(cache):
    try:
        with open(FORM_CACHE_FILE, "w") as f:
            json.dump(cache, f)
    except Exception:
        pass


async def _fetch_form_batch(player_ids):
    """Fetch last-N-games data for multiple players concurrently."""
    async with aiohttp.ClientSession() as session:
        u = Understat(session)
        tasks = [u.get_player_matches(pid) for pid in player_ids]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    return {pid: r for pid, r in zip(player_ids, results) if not isinstance(r, Exception)}


def _compute_form(matches, last_n=10):
    """
    Given a list of match dicts for one player, return form stats for their
    last `last_n` games this season, or None if insufficient data.
    """
    season_matches = [m for m in matches if str(m.get("season", "")) == str(SEASON)]
    season_matches.sort(key=lambda m: m.get("date", ""), reverse=True)
    recent = season_matches[:last_n]

    if len(recent) < 3:
        return None

    # Exponential decay weights: most recent game = 1.0, each prior game * 0.75
    # Recent form matters ~4× more than games 6-10 back
    _DECAY = 0.75
    weights = [(_DECAY ** i) for i in range(len(recent))]

    total_wmins = sum(safe_int(m.get("time", 0)) * w for m, w in zip(recent, weights))
    if total_wmins < 60:
        return None

    xg_sum    = sum(safe_float(m.get("xG",       0)) * w for m, w in zip(recent, weights))
    xa_sum    = sum(safe_float(m.get("xA",       0)) * w for m, w in zip(recent, weights))
    chain_sum = sum(safe_float(m.get("xGChain",  0)) * w for m, w in zip(recent, weights))

    # Trend: compare newer half vs older half using unweighted per-90
    mid   = max(1, len(recent) // 2)
    newer = recent[:mid]
    older = recent[mid:]

    def _chain_p90(games):
        mins  = sum(safe_int(m.get("time", 0)) for m in games)
        chain = sum(safe_float(m.get("xGChain", 0)) for m in games)
        return chain / mins * 90 if mins > 0 else 0

    newer_p90 = _chain_p90(newer)
    older_p90 = _chain_p90(older)
    if older_p90 > 0:
        if newer_p90 > older_p90 * 1.12:   trend = "improving"
        elif newer_p90 < older_p90 * 0.88: trend = "declining"
        else:                              trend = "stable"
    else:
        trend = "stable"

    return {
        "form_games":       len(recent),
        "form_xg_per90":    round(xg_sum    / total_wmins * 90, 3),
        "form_xa_per90":    round(xa_sum    / total_wmins * 90, 3),
        "form_chain_per90": round(chain_sum / total_wmins * 90, 3),
        "form_trend":       trend,
    }


def get_players_form(player_id_name_pairs):
    """
    Fetch and cache form data for a list of (player_id, name) pairs.
    Returns dict keyed by player name.
    """
    cache = _load_form_cache()
    now   = time.time()
    result, to_fetch = {}, []

    for pid, name in player_id_name_pairs:
        if not pid:
            continue
        key = f"{pid}_{SEASON}"
        if key in cache and now - cache[key].get("ts", 0) < FORM_CACHE_TTL:
            result[name] = cache[key]
        else:
            to_fetch.append((pid, name))

    if to_fetch:
        try:
            raw = asyncio.run(_fetch_form_batch([pid for pid, _ in to_fetch]))
        except Exception:
            raw = {}
        for pid, name in to_fetch:
            matches = raw.get(pid)
            if isinstance(matches, list):
                form = _compute_form(matches)
                if form:
                    key = f"{pid}_{SEASON}"
                    entry = {**form, "ts": now}
                    cache[key] = entry
                    result[name] = entry
        _save_form_cache(cache)

    return result


# ─── Transfer Recommender ─────────────────────────────────────────────────────

def build_scouting_report(player, target_team, priority_label):
    age_str = f"aged {player['age']}" if player.get('age') else "age unknown"
    val_str = f"£{player['tm_value_m']}m (Transfermarkt)" if player['tm_value_m'] else "value unavailable"
    diff_pct = round((1 - player['league_difficulty']) * 100)
    report = (
        f"{player['name']} ({age_str}) is the top-ranked {priority_label.lower()} target "
        f"from {player['league']}. Playing for {player['team']}, they have contributed "
        f"{player['goals']} goals and {player['assists']} assists this season "
        f"({player['xg_per90']} xG/90, {player['xa_per90']} xA/90). "
        f"Availability: {round(player['availability']*100)}% of matches. "
        f"Their stats carry a {diff_pct}% league difficulty discount to account for "
        f"the step up to the Premier League. "
        f"Estimated Transfermarkt value: {val_str}."
    )
    if player.get('age') and player['age'] < 23:
        report += f" At {player['age']}, they have significant development potential."
    elif player.get('age') and player['age'] > 30:
        report += f" At {player['age']}, a shorter contract window should be factored in."
    return report


def recommend_transfers(target_team, priority_pos, budget_m, all_players, games_played, style_info=None):
    priority_label = POSITION_MAP.get(priority_pos, priority_pos)

    # Pre-load previous two seasons for multi-season stat blending
    try:
        _s1 = str(int(SEASON) - 1)
        _s2 = str(int(SEASON) - 2)
        hist1_idx = build_name_history_index(get_history_players(_s1))
        hist2_idx = build_name_history_index(get_history_players(_s2))
    except Exception:
        hist1_idx = {}
        hist2_idx = {}

    # Build candidate pool from all leagues
    pool = []
    for p in all_players:
        if p.get("team_title") == target_team:
            continue
        pos = primary_position(p.get("position", ""))
        if pos != priority_pos:
            continue
        minutes = safe_int(p.get("time", 0))
        if minutes < 360:
            continue

        xg      = safe_float(p.get("xG", 0))
        xa      = safe_float(p.get("xA", 0))
        chain   = safe_float(p.get("xGChain", 0))
        gms     = safe_int(p.get("games", 0))
        league  = p.get("league", "EPL")

        # Non-penalty xG: more honest for forwards — removes penalty-taker inflation.
        # For other positions the difference is negligible.
        npxg    = safe_float(p.get("npxG", 0))
        shots   = safe_float(p.get("shots", 0))
        kp      = safe_float(p.get("key_passes", 0))
        buildup = safe_float(p.get("xGBuildup", 0))
        npg     = safe_int(p.get("npg", 0))

        # For forward scoring we use npxG instead of xG to avoid rewarding penalty takers
        scoring_xg = npxg if (pos == "F" and npxg > 0) else xg

        stats = {
            "name":              p.get("player_name"),
            "player_id":         p.get("id"),
            "team":              p.get("team_title"),
            "league":            LEAGUE_LABELS.get(league, league),
            "league_code":       league,
            "position":          POSITION_MAP.get(pos, pos),
            "sub_position":      sub_position_label(p.get("position", "")),
            "games":             gms,
            "minutes":           minutes,
            "goals":             safe_int(p.get("goals", 0)),
            "assists":           safe_int(p.get("assists", 0)),
            "np_goals":          npg,
            "xg_per90":          per90(xg, minutes),
            "xa_per90":          per90(xa, minutes),
            "npxg_per90":        per90(npxg, minutes),
            "chain_per90":       per90(chain, minutes),
            "buildup_per90":     per90(buildup, minutes),
            "shots_per90":       per90(shots, minutes),
            "key_passes_per90":  per90(kp, minutes),
            "availability":      round(gms / games_played, 3) if games_played else 0,
            "data_source":       p.get("data_source", "understat"),
            "chain_estimated":   p.get("chain_estimated", False),
        }

        # Multi-season blend: smooth out single-season noise using up to 2 prior seasons
        # (same league only — don't blend across leagues)
        _blend_player_stats(stats, hist1_idx, hist2_idx, league, games_played)

        # Use scoring_xg (npxg for forwards) from the blended npxg_per90
        _scoring_xg_p90 = stats["npxg_per90"] if (pos == "F" and stats["npxg_per90"] > 0) else stats["xg_per90"]

        pos_w = STYLE_WEIGHTS_BY_POS.get(style_info["name"], {}).get(priority_pos) if style_info else None
        cw = pos_w["chain_w"] if pos_w else (style_info["chain_w"] if style_info else 0.40)
        aw = pos_w["avail_w"] if pos_w else (style_info["avail_w"] if style_info else 0.30)
        xw = pos_w["xg_xa_w"] if pos_w else (style_info["xg_xa_w"] if style_info else 0.30)

        # Blend calibrated data-driven weights with style heuristic.
        # The blend_ratio comes from the calibrated weights file and scales
        # with CV Spearman: high signal → more data-driven, low signal → more heuristic.
        # Falls back to 0.50 if no calibrated weights available.
        if _CALIBRATED_WEIGHTS:
            cal = _CALIBRATED_WEIGHTS.get(priority_pos, {})
            if cal:
                br = cal.get("blend_ratio", 0.50)   # data-driven fraction
                cw = round(cal.get("chain_w", cw) * br + cw * (1 - br), 4)
                aw = round(cal.get("avail_w", aw) * br + aw * (1 - br), 4)
                xw = round(cal.get("xg_xa_w", xw) * br + xw * (1 - br), 4)
                # Re-normalise to sum=1
                total_w = cw + aw + xw
                if total_w > 0:
                    cw, aw, xw = cw/total_w, aw/total_w, xw/total_w

        raw_fit = round(
            stats["chain_per90"] * cw +
            stats["availability"] * aw +
            (_scoring_xg_p90 + stats["xa_per90"]) * xw,
            4
        )
        stats["raw_fit_score"] = raw_fit
        pool.append(stats)

    # Pre-sort by raw fit score, then apply per-club diversity cap and expand pool
    # before TM Phase 1 lookup. This prevents the same big-club players dominating
    # every recommendation and surfaces value players from mid-table clubs.
    pool.sort(key=lambda x: -x["raw_fit_score"])
    top_pool = []
    club_count: dict = {}
    for p in pool:
        club = p["team"]
        if club_count.get(club, 0) < 3:
            top_pool.append(p)
            club_count[club] = club_count.get(club, 0) + 1
        if len(top_pool) >= 80:
            break

    # Fetch real TM values for top candidates (now returns dicts with value_m + age)
    names   = [p["name"] for p in top_pool]
    tm_data = bulk_get_values(names)  # hits cache + scrapes uncached names

    # Attach TM data, compute adjusted fit score, filter by budget
    results = []
    for p in top_pool:
        player_tm = tm_data.get(p["name"], {"value_m": None, "age": None})
        if not isinstance(player_tm, dict):
            player_tm = {"value_m": player_tm, "age": None}

        tm_val = player_tm.get("value_m")
        age    = player_tm.get("age")

        p["tm_value_m"]   = tm_val
        p["value_source"] = "Transfermarkt" if tm_val is not None else "N/A"
        p["age"]          = age

        # League difficulty and age adjustments
        league_code = p["league_code"]

        # Use ML-predicted adaptation factor if model is available;
        # fall back to hardcoded LEAGUE_DIFFICULTY otherwise
        if _ML_AVAILABLE:
            ml_factor, ml_confidence = predict_with_confidence(p, league_code)
        else:
            ml_factor, ml_confidence = None, None

        if ml_factor is not None:
            difficulty = ml_factor
            p["ml_adaptation"]  = True
            p["ml_confidence"]  = ml_confidence   # 0-100, or None
        else:
            difficulty = LEAGUE_DIFFICULTY.get(league_code, 0.85)
            p["ml_adaptation"]  = False
            p["ml_confidence"]  = None

        af = age_factor(age)

        # quality_raw uses position-specific style weights — e.g. a Counter-Attack forward
        # values xg+xa at 0.70, while a Counter-Attack defender values availability at 0.50.
        pos_w = STYLE_WEIGHTS_BY_POS.get(style_info["name"], {}).get(priority_pos) if style_info else None
        cw = pos_w["chain_w"] if pos_w else (style_info["chain_w"] if style_info else 0.50)
        aw = pos_w["avail_w"] if pos_w else (style_info["avail_w"] if style_info else 0.15)
        xw = pos_w["xg_xa_w"] if pos_w else (style_info["xg_xa_w"] if style_info else 0.35)
        quality_raw = round(
            p["chain_per90"] * cw +
            p["availability"] * aw +
            (p["xg_per90"] + p["xa_per90"]) * xw,
            4
        )
        quality_score = round(quality_raw * difficulty, 4)

        # fit_score = quality × age factor — kept for context / value-for-money display
        fit_score = round(quality_score * af, 4)

        p["league_difficulty"]  = difficulty
        p["age_factor_applied"] = af
        p["quality_score"]      = quality_score   # primary ranking
        p["fit_score"]          = fit_score        # age-adjusted, shown as context
        p["raw_fit_score"]      = quality_raw      # pre-difficulty raw

        # Budget filter: use TM value if available; include unknown-value players
        if tm_val is not None and tm_val > budget_m:
            continue
        results.append(p)

    # Normalise quality_raw to 0-100 as a "style fit %" relative to pool best
    max_qr = max((p["raw_fit_score"] for p in results), default=1) or 1
    for p in results:
        p["style_fit_pct"] = min(100, round(p["raw_fit_score"] / max_qr * 100))

    results.sort(key=lambda x: -x["quality_score"])
    final = results[:15]

    # Phase 2: fetch contract + nationality + TM position for final picks only
    profile_data = bulk_get_profiles([p["name"] for p in final])
    for p in final:
        pd = profile_data.get(p["name"], {})
        p["contract_expires"]  = pd.get("contract_expires")
        p["contract_urgency"]  = pd.get("contract_urgency")
        p["nationality"]       = pd.get("nationality")
        # Override sub_position with TM's detailed position if available
        tm_pos_str = pd.get("tm_position")
        tm_code    = TM_POSITION_MAP.get(tm_pos_str)
        if tm_code:
            p["sub_position"]    = tm_pos_str          # full label e.g. "Centre-Back"
            p["position_code"]   = tm_code             # short code e.g. "CB"
        else:
            p["position_code"]   = None
        # TM photo URL — scraped from og:image during Phase 2 (stable across CDN changes).
        # Falls back to constructing from player ID if not yet cached (old cache entries).
        photo = pd.get("photo_url")
        if photo:
            p["tm_photo_url"] = photo
        else:
            profile_url = pd.get("profile_url", "") or ""
            tm_id_match = profile_url.split("/spieler/")
            if len(tm_id_match) > 1:
                p["tm_photo_url"] = f"https://img.a.transfermarkt.technology/portrait/medium/{tm_id_match[-1].split('/')[0]}.jpg?lm=1"

    # Phase 3: fetch injury history, apply injury factor to both scores
    injury_data = bulk_get_injuries([p["name"] for p in final])
    for p in final:
        inj = injury_data.get(p["name"], {})
        inj_factor = inj.get("injury_factor", 1.0)
        p["injury_summary"]  = inj
        p["quality_score"]   = round(p["quality_score"] * inj_factor, 4)
        p["fit_score"]       = round(p["fit_score"]     * inj_factor, 4)

    # Phase 4: player form weighting — blend season stats with last-10-game form
    id_name_pairs = [(p.get("player_id"), p["name"]) for p in final if p.get("player_id")]
    form_data = get_players_form(id_name_pairs) if id_name_pairs else {}

    for p in final:
        form = form_data.get(p["name"])
        if not form or form.get("form_games", 0) < 3:
            p["form_games"] = None
            p["form_trend"] = None
            p["form_blended"] = False
            continue

        # Compute how the player's recent composite compares to their season composite.
        # Use generic weights for the ratio so it's not double-counting style.
        season_c = p["chain_per90"] * 0.50 + p["availability"] * 0.15 + (p["xg_per90"] + p["xa_per90"]) * 0.35
        form_c   = (form["form_chain_per90"] * 0.50 + p["availability"] * 0.15
                    + (form["form_xg_per90"] + form["form_xa_per90"]) * 0.35)

        ratio           = (form_c / season_c) if season_c > 0 else 1.0
        form_multiplier = max(0.85, min(1.15, 0.4 + 0.6 * ratio))

        p["quality_score"]    = round(p["quality_score"] * form_multiplier, 4)
        p["fit_score"]        = round(p["fit_score"]     * form_multiplier, 4)
        p["form_games"]       = form["form_games"]
        p["form_trend"]       = form["form_trend"]
        p["form_xg_per90"]    = form["form_xg_per90"]
        p["form_xa_per90"]    = form["form_xa_per90"]
        p["form_chain_per90"] = form["form_chain_per90"]
        p["form_multiplier"]  = round(form_multiplier, 3)
        p["form_blended"]     = True

    # Phase 4b: finishing efficiency multiplier for forwards.
    # A forward who consistently outperforms their npxG is a genuinely better finisher —
    # apply a small quality boost/penalty (capped ±8%) to reflect this in rankings.
    # Only applies when data is sufficient (≥450 min, ≥1.5 accumulated npxG).
    for p in final:
        if primary_position(p.get("position", "")) != "F":
            continue
        npxg_p90 = p.get("npxg_per90") or 0
        mins     = p.get("minutes")    or 0
        total_npxg = npxg_p90 * mins / 90
        if mins < 450 or total_npxg < 1.5:
            continue
        np_goals = p.get("np_goals")
        if np_goals is None:
            continue
        finishing_mult = max(0.92, min(1.08, np_goals / total_npxg))
        p["quality_score"] = round(p["quality_score"] * finishing_mult, 4)
        p["fit_score"]     = round(p["fit_score"]     * finishing_mult, 4)

    # Phase 4c: FPL enrichment for EPL players (GK/DEF scoring boost + injury status)
    # For EPL GKs and defenders, blend FPL defensive stats into quality_score because
    # Understat xGChain/availability are weak signals for shot-stopping and defensive work.
    for p in final:
        if p.get("league_code") != "EPL":
            continue
        fpl_e = get_fpl_enrichment(p["name"])
        if not fpl_e:
            continue
        p["saves_per90"]      = fpl_e.get("saves_per90")
        p["clean_sheet_rate"] = fpl_e.get("clean_sheet_rate")
        p["goals_prevented"]  = fpl_e.get("goals_prevented")
        p["def_actions_p90"]  = fpl_e.get("def_actions_p90")
        p["xgc_per90"]        = fpl_e.get("xgc_per90")
        p["fpl_form"]         = fpl_e.get("fpl_form")
        p["chance_playing"]   = fpl_e.get("chance_playing")
        p["injury_news"]      = fpl_e.get("injury_news")

        pos_group = primary_position(p.get("position", ""))
        shirt = shirt_number(p["name"], p.get("position", ""))

        if pos_group == "GK" and fpl_e.get("saves_per90") is not None:
            # Replace quality_score entirely with FPL-based GK scoring
            fpl_score = _squad_score(shirt, 0, 0, 0, p.get("availability", 1.0), fpl=fpl_e)
            p["quality_score"] = round(fpl_score, 4)
            p["fit_score"]     = round(fpl_score * p.get("age_factor_applied", 1.0), 4)
        elif pos_group == "D" and fpl_e.get("def_actions_p90") is not None:
            # Blend 50% FPL defensive score with 50% existing quality_score
            fpl_score  = _squad_score(shirt, 0, 0, 0, p.get("availability", 1.0), fpl=fpl_e)
            blended    = round(p["quality_score"] * 0.50 + fpl_score * 0.50, 4)
            p["quality_score"] = blended
            p["fit_score"]     = round(blended * p.get("age_factor_applied", 1.0), 4)

        # FPL chance_playing as a mild availability penalty (100%=1.0, 75%=0.93, 50%=0.85, 25%=0.77)
        chance = fpl_e.get("chance_playing")
        if chance is not None and chance < 100:
            avail_mult = max(0.75, 0.75 + (chance / 100) * 0.25)
            p["quality_score"] = round(p["quality_score"] * avail_mult, 4)
            p["fit_score"]     = round(p["fit_score"]     * avail_mult, 4)

    # Re-sort by quality_score (primary ranking — best player, not best bargain)
    final.sort(key=lambda x: -x["quality_score"])

    # Value for money: calculated AFTER all quality adjustments (injury, form, finishing)
    # so the ratio is stable and meaningful
    CONTRACT_VFM_BONUS = {"expired": 1.15, "urgent": 1.10, "soon": 1.05, "medium": 1.00, "long": 0.97}
    for p in final:
        tm_val = p.get("tm_value_m")
        if tm_val and tm_val > 0:
            base_vfm = round(p["quality_score"] / tm_val * 100, 2)
            urg      = p.get("contract_urgency")
            bonus    = CONTRACT_VFM_BONUS.get(urg, 1.00)
            p["value_for_money"]    = round(base_vfm * bonus, 2)
            p["contract_vfm_bonus"] = bonus if urg else None
        else:
            p["value_for_money"] = None

    # Phase 5: trajectory enrichment — compare to previous season stats.
    # Fetch previous season data (cached permanently after first fetch).
    try:
        prev_season = str(int(SEASON) - 1)
        history_players = get_history_players(prev_season)
        history_index   = build_history_index(history_players)
        for p in final:
            enrich_trajectory(p, history_index)
    except Exception:
        for p in final:
            p.setdefault("trajectory", None)
            p.setdefault("trajectory_pct", None)

    # Generate scouting report for the #1 pick
    scouting_report = None
    if final:
        scouting_report = build_scouting_report(final[0], target_team, priority_label)

    return final, scouting_report


# ─── Budget Optimiser ─────────────────────────────────────────────────────────

def _score_candidates_for_pos(pos, target_team, all_players, games_played, excluded=None, style_info=None):
    """
    For a given position code, return a list of candidates with adjusted fit scores
    and TM values. Uses Phase 1 TM only (value + age) — fast, cache-friendly.
    Returns list sorted by fit_score descending.
    excluded: set of lowercase player names to skip.
    style_info: team style dict (from classify_team_style) — uses position-specific weights
                if provided, otherwise falls back to generic 0.4/0.3/0.3.
    """
    excluded = excluded or set()
    pool = []
    for p in all_players:
        if p.get("team_title") == target_team:
            continue
        if primary_position(p.get("position", "")) != pos:
            continue
        if (p.get("player_name") or "").lower() in excluded:
            continue
        minutes = safe_int(p.get("time", 0))
        if minutes < 450:
            continue

        xg    = safe_float(p.get("xG", 0))
        xa    = safe_float(p.get("xA", 0))
        chain = safe_float(p.get("xGChain", 0))
        gms   = safe_int(p.get("games", 0))
        league = p.get("league", "EPL")

        pos_w = STYLE_WEIGHTS_BY_POS.get(style_info["name"], {}).get(pos) if style_info else None
        cw = pos_w["chain_w"] if pos_w else 0.40
        aw = pos_w["avail_w"] if pos_w else 0.30
        xw = pos_w["xg_xa_w"] if pos_w else 0.30

        raw_fit = round(
            per90(chain, minutes) * cw +
            (gms / games_played if games_played else 0) * aw +
            (per90(xg, minutes) + per90(xa, minutes)) * xw,
            4
        )
        pool.append({
            "name":        p.get("player_name"),
            "team":        p.get("team_title"),
            "league":      LEAGUE_LABELS.get(league, league),
            "league_code": league,
            "position":    pos,
            "games":       gms,
            "minutes":     minutes,
            "goals":       safe_int(p.get("goals", 0)),
            "assists":     safe_int(p.get("assists", 0)),
            "xg_per90":    per90(xg, minutes),
            "xa_per90":    per90(xa, minutes),
            "chain_per90": per90(chain, minutes),
            "availability": round(gms / games_played, 3) if games_played else 0,
            "raw_fit_score": raw_fit,
        })

    pool.sort(key=lambda x: -x["raw_fit_score"])
    top = pool[:25]

    # Phase 1 TM — value + age only
    tm_data = bulk_get_values([p["name"] for p in top])

    scored = []
    for p in top:
        entry = tm_data.get(p["name"], {})
        if not isinstance(entry, dict):
            entry = {"value_m": entry, "age": None}
        tm_val = entry.get("value_m")
        age    = entry.get("age")

        if _ML_AVAILABLE:
            difficulty = predict_adaptation(p, p["league_code"]) or LEAGUE_DIFFICULTY.get(p["league_code"], 0.85)
        else:
            difficulty = LEAGUE_DIFFICULTY.get(p["league_code"], 0.85)

        af        = age_factor(age)
        fit_score = round(p["raw_fit_score"] * difficulty * af, 4)

        scored.append({
            **p,
            "tm_value_m": tm_val,
            "age":        age,
            "fit_score":  fit_score,
        })

    scored.sort(key=lambda x: -x["fit_score"])
    return scored


def _players_within_budget(candidates, budget_m):
    """Return all players whose TM value is within budget (or value unknown), sorted by fit_score."""
    return [p for p in candidates if p.get("tm_value_m") is None or p["tm_value_m"] <= budget_m]


def _budget_splits(n_slots, steps_remaining):
    """Yield all ways to distribute steps_remaining extra steps across n_slots (each slot ≥ 0)."""
    if n_slots == 1:
        yield (steps_remaining,)
        return
    for s in range(0, steps_remaining + 1):
        for rest in _budget_splits(n_slots - 1, steps_remaining - s):
            yield (s,) + rest


def optimize_budget(target_team, total_budget, max_signings, pos_scores, all_players, games_played, excluded=None, style_info=None, auto_mode=False):
    """
    Find the top budget allocation strategies across positions.

    Supports 1-6 signings with repeated positions (e.g. 2 defenders + 2 midfielders).
    Uses combinations_with_replacement so the same position can fill multiple slots.
    Step size scales with signings to keep the search space manageable.
    excluded: list/set of player names to never suggest (e.g. unrealistic targets).
    style_info: team style dict — passed to candidate scorer for consistent weighting.
    Output: list of strategy dicts with a "slots" list (one entry per signing).
    """
    from itertools import combinations_with_replacement

    positions    = ["D", "M", "F"]
    total_budget = int(total_budget)
    max_signings = max(1, min(max_signings, 6))

    # Adaptive step: coarser resolution for more signings keeps combos fast
    STEP = {1: 5, 2: 5, 3: 5, 4: 10, 5: 15, 6: 20}.get(max_signings, 10)

    excluded_set = {n.lower().strip() for n in (excluded or [])}

    # Pre-score candidates for every position (Phase 1 TM only)
    candidates = {}
    for pos in positions:
        candidates[pos] = _score_candidates_for_pos(pos, target_team, all_players, games_played, excluded_set, style_info)

    # nth_best[pos][budget] = list of players within budget, sorted by fit_score desc
    budget_levels = list(range(STEP, total_budget + STEP, STEP))
    nth_best = {}
    for pos in positions:
        nth_best[pos] = {b: _players_within_budget(candidates[pos], b) for b in budget_levels}

    weakness      = {pos: pos_scores.get(pos, {}).get("weakness_score", 0.1) for pos in positions}
    team_baseline = {pos: pos_scores.get(pos, {}).get("chain_per90", 0.3)    for pos in positions}

    # Maximum signings allowed per position (football realism)
    MAX_PER_POS = {"D": 3, "M": 3, "F": 3}

    strategies = []

    for num in range(1, max_signings + 1):
        for pos_combo in combinations_with_replacement(positions, num):
            # Enforce per-position limits
            pos_counts = {}
            for p in pos_combo:
                pos_counts[p] = pos_counts.get(p, 0) + 1
            if any(pos_counts.get(p, 0) > MAX_PER_POS[p] for p in positions):
                continue

            remaining_steps = (total_budget - STEP * num) // STEP
            if remaining_steps < 0:
                continue

            for extra in _budget_splits(num, remaining_steps):
                alloc = [(extra[i] + 1) * STEP for i in range(num)]  # per-slot budget

                slots       = []
                gain        = 0.0
                valid       = True
                used_names  = set()   # prevent same player in two slots

                for i, pos in enumerate(pos_combo):
                    b     = alloc[i]
                    avail = nth_best[pos].get(b, [])
                    # Pick the best available player not already chosen
                    player = next((p for p in avail if p["name"] not in used_names), None)
                    if player is None:
                        valid = False
                        break
                    used_names.add(player["name"])
                    improvement = max(0.0, player["fit_score"] - team_baseline[pos])
                    gain       += improvement * (1 + weakness[pos])
                    slots.append({"pos": pos, "budget": b, "player": player})

                if not valid:
                    continue

                strategies.append({
                    "slots":        slots,
                    "total_spend":  sum(alloc),
                    "total_gain":   round(gain, 4),
                    "num_signings": num,
                })

    # Deduplicate by player names, keep best gain per unique set of picks
    # In auto_mode, penalise more signings so 3 good players can beat 6 mediocre ones
    SIGNING_PENALTY = 0.28
    def _sort_key(x):
        if auto_mode:
            return x["total_gain"] / (1 + SIGNING_PENALTY * (x["num_signings"] - 1))
        return x["total_gain"]

    seen   = set()
    unique = []
    for s in sorted(strategies, key=lambda x: -_sort_key(x)):
        key = tuple(sorted((sl["pos"], sl["player"]["name"]) for sl in s["slots"]))
        if key not in seen:
            seen.add(key)
            unique.append(s)
        if len(unique) >= 10:
            break

    return unique[:10]


# ─── Sell Candidate Scorer ────────────────────────────────────────────────────

def age_sell_factor(age):
    """
    Sell pressure multiplier. Consistent with age_factor:
    players who are past their prime buying window are worth selling.
    """
    if age is None: return 1.0
    if age < 19:    return 0.4   # academy — never sell
    if age <= 21:   return 0.6   # developing — hold unless forced
    if age <= 24:   return 0.8   # still building sell-on value
    if age <= 27:   return 1.0   # prime — only sell at the right price
    if age <= 29:   return 1.15  # window closing — good time to sell
    if age <= 31:   return 1.40  # declining — move on
    if age <= 33:   return 1.70  # clearly past peak
    return 2.0                   # veteran — clear out


def get_sell_candidates(team_name, players, games_played):
    """
    Score each squad player as a sell candidate.
    sell_score = tm_value_m * age_sell_factor * (1 - normalized_form)
    Returns list sorted by sell_score descending.
    """
    squad = []
    for p in players:
        pos = primary_position(p.get("position", ""))
        if pos is None:
            continue
        minutes = safe_int(p.get("time", 0))
        if minutes < 90:
            continue
        xg    = safe_float(p.get("xG", 0))
        xa    = safe_float(p.get("xA", 0))
        chain = safe_float(p.get("xGChain", 0))
        gms   = safe_int(p.get("games", 0))
        squad.append({
            "name":         p.get("player_name"),
            "position":     pos,
            "position_label": POSITION_MAP.get(pos, pos),
            "games":        gms,
            "minutes":      minutes,
            "goals":        safe_int(p.get("goals", 0)),
            "assists":      safe_int(p.get("assists", 0)),
            "xg_per90":     per90(xg, minutes),
            "xa_per90":     per90(xa, minutes),
            "chain_per90":  per90(chain, minutes),
            "availability": round(gms / games_played, 3) if games_played else 0,
        })

    if not squad:
        return []

    # Fetch TM values for all squad players
    tm_data = bulk_get_values([p["name"] for p in squad])

    max_chain = max((p["chain_per90"] for p in squad), default=1.0) or 1.0

    results = []
    for p in squad:
        entry  = tm_data.get(p["name"], {})
        if not isinstance(entry, dict):
            entry = {"value_m": entry, "age": None}
        tm_val = entry.get("value_m")
        age    = entry.get("age")

        p["tm_value_m"] = tm_val
        p["age"]        = age

        asf = age_sell_factor(age)
        normalized_form = p["chain_per90"] / max_chain

        if tm_val is not None:
            sell_score = round(tm_val * asf * (1 - normalized_form), 2)
        else:
            # No TM value — rank low but still include
            sell_score = round(asf * (1 - normalized_form), 2)

        p["sell_score"] = sell_score

        if sell_score > 15:
            label = "Good sell"
        elif sell_score > 7:
            label = "Consider selling"
        else:
            label = "Keep"
        p["sell_label"] = label

        age_str  = f"Age {age}" if age else "Age unknown"
        val_str  = f"£{tm_val}m value" if tm_val else "value unknown"
        form_str = "above-average output" if normalized_form > 0.6 else "below-average output"
        p["sell_reasoning"] = f"{age_str}, {val_str}, {form_str}"

        results.append(p)

    results.sort(key=lambda x: -x["sell_score"])
    return results


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/teams")
def get_teams():
    return jsonify(get_pl_teams())


@app.route("/api/positions")
def get_positions():
    """Return the 4 positions with their sub-positions for the UI."""
    return jsonify([
        {"code": "D",  "label": "Defenders",   "sub": GROUP_SUBPOSITIONS["D"]},
        {"code": "M",  "label": "Midfielders", "sub": GROUP_SUBPOSITIONS["M"]},
        {"code": "F",  "label": "Forwards",    "sub": GROUP_SUBPOSITIONS["F"]},
    ])


@app.route("/api/analyze/<path:team_name>")
def analyze(team_name):
    try:
        results, players = fetch_team(team_name)
        overview, pos_scores, priority_pos = analyse_team(team_name, results, players)
        archetype, style_data, style_metrics = classify_team_style(overview, pos_scores)
        return jsonify({
            "team":             team_name,
            "overview":         overview,
            "positions":        pos_scores,
            "priority_position": priority_pos,
            "priority_label":   POSITION_MAP.get(priority_pos, priority_pos),
            "style":            {**style_data, "archetype": archetype, "metrics": style_metrics},
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/recommend")
def recommend():
    team   = request.args.get("team", "")
    pos    = request.args.get("position", "")
    budget = float(request.args.get("budget", 50))

    try:
        results, players = fetch_team(team)
        games_played = len([r for r in results if r.get("isResult")])
        overview, pos_scores, _ = analyse_team(team, results, players)
        archetype, style_data, style_metrics = classify_team_style(overview, pos_scores)
        all_players  = get_all_league_players()
        recs, scouting_report = recommend_transfers(
            team, pos, budget, all_players, games_played, style_info=style_data
        )
        pos_w = STYLE_WEIGHTS_BY_POS.get(archetype, {}).get(pos)
        return jsonify({
            "recommendations": recs,
            "scouting_report": scouting_report,
            "style":           {**style_data, "archetype": archetype, "metrics": style_metrics},
            "weights_used":    pos_w or style_data,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/clear_cache", methods=["POST"])
def clear_cache():
    """Dev endpoint to force-refresh the players cache."""
    if os.path.exists(PLAYERS_CACHE_FILE):
        os.remove(PLAYERS_CACHE_FILE)
    return jsonify({"ok": True})


@app.route("/api/optimize_budget")
def optimize_budget_route():
    team         = request.args.get("team", "")
    total_budget = float(request.args.get("budget", 100))
    auto_mode    = request.args.get("auto", "false").lower() == "true"
    max_signings = 6 if auto_mode else int(request.args.get("max_signings", 3))

    try:
        exclude_raw = request.args.get("exclude", "")
        excluded    = [n.strip() for n in exclude_raw.split(",") if n.strip()]
        results, players = fetch_team(team)
        games_played = len([r for r in results if r.get("isResult")])
        overview, pos_scores, _ = analyse_team(team, results, players)
        _, style_data, _ = classify_team_style(overview, pos_scores)
        all_players = get_all_league_players()
        strategies = optimize_budget(team, total_budget, max_signings, pos_scores, all_players, games_played, excluded, style_info=style_data, auto_mode=auto_mode)
        return jsonify({"strategies": strategies, "excluded_count": len(excluded)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/save_shortlist", methods=["POST"])
def save_shortlist():
    body = request.get_json(force=True)
    entry = {
        "date":     datetime.utcnow().strftime("%Y-%m-%d"),
        "season":   SEASON,
        "team":     body.get("team"),
        "position": body.get("position"),
        "budget":   body.get("budget"),
        "picks":    body.get("picks", []),
    }
    history = []
    if os.path.exists(SHORTLIST_FILE):
        try:
            with open(SHORTLIST_FILE) as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(entry)
    try:
        with open(SHORTLIST_FILE, "w") as f:
            json.dump(history, f, indent=2)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"ok": True, "total": len(history)})


@app.route("/api/shortlist_history")
def shortlist_history_route():
    if not os.path.exists(SHORTLIST_FILE):
        return jsonify({"history": []})
    try:
        with open(SHORTLIST_FILE) as f:
            history = json.load(f)
    except Exception:
        return jsonify({"history": []})

    # Cross-reference saved picks against current EPL data (cached — fast)
    try:
        epl_players = get_all_league_players()
        epl_by_name = {p["player_name"].lower(): p
                       for p in epl_players if p.get("league") == "EPL"}
        epl_names = set(epl_by_name.keys())
    except Exception:
        epl_by_name = {}
        epl_names = set()

    for entry in history:
        for pick in entry.get("picks", []):
            was_foreign = pick.get("source_league", "EPL") != "EPL"
            name_key = pick.get("name", "").lower()
            pick["now_in_epl"] = was_foreign and (name_key in epl_names)

            # Enrich with actual EPL performance stats for players who made the move
            if pick["now_in_epl"]:
                actual = epl_by_name.get(name_key, {})
                act_mins = safe_int(actual.get("time", 0))
                if act_mins >= 90:
                    pick["actual_games"]         = safe_int(actual.get("games", 0))
                    pick["actual_minutes"]        = act_mins
                    pick["actual_chain_per90"]    = round(per90(safe_float(actual.get("xGChain", 0)), act_mins), 3)
                    pick["actual_xg_per90"]       = round(per90(safe_float(actual.get("xG", 0)),      act_mins), 3)
                    pick["actual_xa_per90"]       = round(per90(safe_float(actual.get("xA", 0)),      act_mins), 3)
                    pick["actual_goals"]          = safe_int(actual.get("goals", 0))
                    pick["actual_assists"]        = safe_int(actual.get("assists", 0))
                    # Compare predicted chain to actual — positive = exceeded expectation
                    pred_chain = pick.get("pre_chain_per90")
                    if pred_chain and pred_chain > 0:
                        pick["actual_vs_predicted_pct"] = round(
                            (pick["actual_chain_per90"] / pred_chain - 1) * 100, 1)

    return jsonify({"history": list(reversed(history))})  # newest first


# ── Position-aware squad scoring ─────────────────────────────────────────────
# Outfield fallback (used when FPL data is unavailable for non-EPL players)
_SQUAD_SCORE_WEIGHTS = {
    "GK": (0.10, 0.60, 0.30),
    "D":  (0.45, 0.28, 0.27),
    "M":  (0.55, 0.20, 0.25),
    "F":  (0.25, 0.18, 0.57),
}

def _squad_score(shirt_num, ch_p90, xg_p90, xa_p90, avail, fpl=None):
    """
    Score a player for squad selection purposes.
    GK and DEF use FPL defensive stats when available (EPL only).
    Non-EPL players fall back to chain/avail/xg formula.
    """
    grp = shirt_group(shirt_num)

    if grp == "GK" and fpl:
        # GK: saves/90 (shot-stopping) + goals_prevented (over-performance) + CS rate
        # All normalised so ~0.5 = average EPL GK
        saves_score  = min(1.0, (fpl.get("saves_per90") or 0) / 3.5)     # 3.5 saves/90 = top end
        cs_score     = min(1.0, (fpl.get("clean_sheet_rate") or 0))       # already 0-1
        gp           = fpl.get("goals_prevented") or 0
        gp_score     = min(1.0, max(0.0, 0.5 + gp / 5))                  # +5 goals prevented = perfect
        form_score   = min(1.0, (fpl.get("fpl_form") or 0) / 12)         # 12 = max form ~
        return round(saves_score * 0.38 + cs_score * 0.32 + gp_score * 0.18 + form_score * 0.12, 4)

    if grp == "D" and fpl:
        # DEF: defensive actions/90 + clean sheet rate + xGC allowed (lower = better) + form
        # Normalise each component to ~0–1 scale
        def_score  = min(1.0, (fpl.get("def_actions_p90") or 0) / 8.0)   # 8/90 = elite CB level
        cs_score   = min(1.0, (fpl.get("clean_sheet_rate") or 0))
        xgc        = fpl.get("xgc_per90") or 1.5
        xgc_score  = max(0.0, 1.0 - xgc / 2.5)                           # 0 xGC/90 = 1.0, 2.5 = 0.0
        form_score = min(1.0, (fpl.get("fpl_form") or 0) / 12)
        return round(def_score * 0.35 + cs_score * 0.28 + xgc_score * 0.25 + form_score * 0.12, 4)

    # Outfield fallback (also used for MID/FWD always)
    cw, aw, xw = _SQUAD_SCORE_WEIGHTS.get(grp, (0.50, 0.20, 0.30))
    base = ch_p90 * cw + avail * aw + (xg_p90 + xa_p90) * xw

    # Blend in FPL form signal if available (±15% adjustment)
    if fpl and fpl.get("fpl_form"):
        form_mult = max(0.85, min(1.15, 0.85 + (fpl["fpl_form"] / 12) * 0.30))
        base = base * form_mult

    return round(base, 4)


@app.route("/api/squad")
def squad_route():
    """Return strongest-11, bench, and sell labels for the current squad."""
    team = request.args.get("team", "")
    try:
        # Force refresh TM cache so shirt_number() sees latest data
        global _tm_cache_data
        _tm_cache_data = None

        results, players = fetch_team(team)
        games_played = max(len([r for r in results if r.get("isResult")]), 1)

        # Score every player with enough minutes
        squad = []
        for p in players:
            us_pos = (p.get("position", "") or "").strip()
            pos = primary_position(us_pos)
            if pos is None:
                continue
            minutes = safe_int(p.get("time", 0))
            if minutes < 90:
                continue
            name     = p.get("player_name", "")
            shirt    = shirt_number(name, us_pos)
            group    = shirt_group(shirt)
            chain    = safe_float(p.get("xGChain", 0))
            gms      = safe_int(p.get("games", 0))
            ch_p90   = per90(chain, minutes)
            avail    = round(gms / games_played, 3)
            xg_p90   = per90(safe_float(p.get("xG", 0)), minutes)
            xa_p90   = per90(safe_float(p.get("xA", 0)), minutes)
            npxg_p90 = per90(safe_float(p.get("npxG", 0)), minutes)

            # TM-specific position label + photo
            tm_entry    = _tm_cache().get(name.lower(), {})
            _tm_pos_raw = tm_entry.get("tm_position") or sub_position_label(us_pos)
            # Normalise position labels for display
            _TM_DISPLAY_NORM = {
                "Second Striker": "Striker",
                "Left Midfield":  "Left Winger",
                "Right Midfield": "Right Winger",
            }
            tm_pos = _TM_DISPLAY_NORM.get(_tm_pos_raw, _tm_pos_raw)
            # Build TM photo URL from profile_url if available
            _profile_url = tm_entry.get("profile_url", "")
            _tm_id       = _profile_url.split("/")[-1] if _profile_url else None
            photo_url = (
                f"https://img.a.transfermarkt.technology/portrait/header/{_tm_id}@2x.jpg"
                if _tm_id and _tm_id.isdigit() else None
            )

            # FPL enrichment (EPL players only — returns {} for non-EPL)
            fpl_e = get_fpl_enrichment(name)

            squad.append({
                "name":         name,
                "position":     group,        # GK/D/M/F group
                "shirt_number": shirt,        # 1–11
                "pitch_slot":   SHIRT_LABEL[shirt],  # e.g. "LB", "CDM", "RW"
                "tm_position":  tm_pos,       # descriptive e.g. "Left-Back"
                "photo_url":    photo_url,    # TM CDN image URL (or None)
                "games":        gms,
                "minutes":      minutes,
                "goals":        safe_int(p.get("goals", 0)),
                "assists":      safe_int(p.get("assists", 0)),
                "xg_per90":    round(xg_p90, 3),
                "xa_per90":    round(xa_p90, 3),
                "npxg_per90":  round(npxg_p90, 3),
                "chain_per90": round(ch_p90, 3),
                "availability": avail,
                "score":        _squad_score(shirt, ch_p90, xg_p90, xa_p90, avail, fpl=fpl_e),
                # FPL enrichment fields (present only for EPL players)
                "saves_per90":       fpl_e.get("saves_per90"),
                "clean_sheet_rate":  fpl_e.get("clean_sheet_rate"),
                "goals_prevented":   fpl_e.get("goals_prevented"),
                "def_actions_p90":   fpl_e.get("def_actions_p90"),
                "xgc_per90":         fpl_e.get("xgc_per90"),
                "fpl_form":          fpl_e.get("fpl_form"),
                "chance_playing":    fpl_e.get("chance_playing"),
                "injury_news":       fpl_e.get("injury_news"),
            })

        # Merge sell data (TM value, age, sell label)
        sell_list = get_sell_candidates(team, players, games_played)
        sell_map  = {s["name"]: s for s in sell_list}
        for p in squad:
            s = sell_map.get(p["name"], {})
            p["tm_value_m"]    = s.get("tm_value_m")
            p["age"]           = s.get("age")
            p["sell_label"]    = s.get("sell_label", "Keep")
            p["sell_reasoning"]= s.get("sell_reasoning", "")

        # Formation is detected after the XI is picked (below) so we can read
        # from the actual selected players. Set placeholder now.
        formation = "4-3-3"  # updated after XI selection

        # ── Pick strongest 11 using shirt numbers ────────────────────────────
        # Target formation: 1 GK, 4 D (shirts 2/3/4/4), 3 M (6/8/10 or 6/8/8),
        #                   1 LW (7), 1 ST (9), 1 RW (11)
        SHIRT_SLOTS = [
            (1,  "GK",  1),   # (shirt_number, pitch_label, count)
            (4,  "CB",  2),   # 2 CBs
            (3,  "LB",  1),
            (2,  "RB",  1),
            (6,  "CDM", 1),
            (8,  "CM",  1),
            (10, "CAM", 1),
            (7,  "LW",  1),
            (9,  "ST",  1),
            (11, "RW",  1),
        ]

        # Group squad by shirt number, sorted by score
        by_shirt = {}
        for sp in squad:
            sn = sp["shirt_number"]
            by_shirt.setdefault(sn, []).append(sp)
        for sn in by_shirt:
            by_shirt[sn].sort(key=lambda x: -x["score"])

        # Fallback order: only allow positionally sensible substitutions.
        # CDM (6) does NOT fall back to CM (8) — a forward-thinking CM is wrong there.
        # LB/RB can swap in a pinch; wingers are interchangeable; ST has no fallback.
        FALLBACK_ORDER = {
            1:  [1],          # GK: no fallback
            4:  [4, 5],       # CB: Sweeper is acceptable backup
            3:  [3],          # LB: don't force RB into LB — different roles
            2:  [2],          # RB: same reason
            6:  [6],          # CDM: no fallback — wrong to put CM here
            8:  [8, 10, 6],   # CM: CAM or CDM as cover (positionally adjacent)
            10: [10, 8],      # CAM: CM as cover
            7:  [7, 11],      # LW: RW as cover
            9:  [9],          # ST: no fallback
            11: [11, 7],      # RW: LW as cover
        }

        strongest_11 = []
        used_names   = set()

        for shirt_target, pitch_label, count in SHIRT_SLOTS:
            filled = 0
            order  = FALLBACK_ORDER.get(shirt_target, [shirt_target])
            for try_shirt in order:
                for candidate in by_shirt.get(try_shirt, []):
                    if candidate["name"] not in used_names and filled < count:
                        used_names.add(candidate["name"])
                        strongest_11.append({**candidate, "pitch_slot": pitch_label})
                        filled += 1
                if filled >= count:
                    break

        # If still < 11, fill from highest-scoring unused players
        if len(strongest_11) < 11:
            remaining = sorted(
                [sp for sp in squad if sp["name"] not in used_names],
                key=lambda x: -x["score"])
            for sp in remaining:
                if len(strongest_11) >= 11:
                    break
                used_names.add(sp["name"])
                strongest_11.append(sp)

        bench = sorted(
            [sp for sp in squad if sp["name"] not in used_names],
            key=lambda x: -x["score"])

        # ── Formation from actual XI ─────────────────────────────────────────
        if len(strongest_11) < 11:
            formation = "Unknown"
        xi_defs = sum(1 for sp in strongest_11 if sp["shirt_number"] in (2, 3, 4, 5))
        xi_mids = sum(1 for sp in strongest_11 if sp["shirt_number"] in (6, 8, 10))
        xi_wins = sum(1 for sp in strongest_11 if sp["shirt_number"] in (7, 11))
        xi_fwds = sum(1 for sp in strongest_11 if sp["shirt_number"] == 9)
        # 4-3-3 means wingers count as forwards; 4-2-3-1 / 4-5-1 etc keep wingers in midfield
        if xi_wins == 2 and xi_fwds == 1:
            formation = f"{xi_defs}-{xi_mids}-{xi_wins + xi_fwds}"  # e.g. 4-3-3
        elif xi_wins == 2 and xi_fwds == 2:
            formation = f"{xi_defs}-{xi_mids}-{xi_wins + xi_fwds}"  # e.g. 4-2-4
        elif xi_wins > 0:
            formation = f"{xi_defs}-{xi_mids + xi_wins}-{xi_fwds}"  # e.g. 4-5-1
        else:
            formation = f"{xi_defs}-{xi_mids}-{xi_fwds}"

        # ── Weak position detection ──────────────────────────────────────────
        # Group XI by shirt, skip GK (xGChain always low — not a fair comparison)
        xi_by_shirt = {}
        for sp in strongest_11:
            sn = sp["shirt_number"]
            if sn == 1:
                continue  # exclude GK from weakness ranking
            xi_by_shirt.setdefault(sn, []).append(sp)

        position_weaknesses = []
        for sn, players_at_pos in xi_by_shirt.items():
            avg_score = sum(p["score"] for p in players_at_pos) / len(players_at_pos)
            avg_avail = sum(p["availability"] for p in players_at_pos) / len(players_at_pos)
            avg_chain = sum(p["chain_per90"] for p in players_at_pos) / len(players_at_pos)
            group     = shirt_group(sn)
            position_weaknesses.append({
                "shirt_number": sn,
                "pitch_slot":   SHIRT_LABEL.get(sn, "?"),
                "group":        group,
                "avg_score":    round(avg_score, 4),
                "avg_avail":    round(avg_avail, 3),
                "avg_chain":    round(avg_chain, 3),
                "players":      [p["name"] for p in players_at_pos],
            })
        # Sort by score ascending — weakest first
        position_weaknesses.sort(key=lambda x: x["avg_score"])

        return jsonify({
            "strongest_11":       strongest_11,
            "bench":              bench[:12],
            "squad_size":         len(squad),
            "formation":          formation,
            "position_weaknesses": position_weaknesses,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/sell_candidates")
def sell_candidates_route():
    team = request.args.get("team", "")
    try:
        results, players = fetch_team(team)
        games_played = len([r for r in results if r.get("isResult")])
        candidates = get_sell_candidates(team, players, games_played)
        return jsonify({"sell_candidates": candidates})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/similar")
def find_similar():
    name         = request.args.get("name", "")
    position     = request.args.get("position", "")   # GK/D/M/F
    budget       = safe_float(request.args.get("budget", 9999), 9999)
    games_played = max(1, safe_int(request.args.get("games", 30), 30))

    all_players = get_all_league_players()

    # Find the target player in the all-league pool
    target = next(
        (p for p in all_players
         if p.get("player_name") == name
         and primary_position(p.get("position", "")) == position),
        None
    )
    if not target:
        return jsonify({"similar": [], "error": "Player not found in current data"})

    t_mins = safe_int(target.get("time", 0))
    if t_mins < 45:
        return jsonify({"similar": []})

    def _vec(p, mins):
        # Extended 6-dim similarity vector: npxG, xA, chain, shots, key_passes, availability
        # Using npxG for forwards is more honest; shots and key_passes add stylistic nuance
        return [
            per90(safe_float(p.get("npxG", 0)) or safe_float(p.get("xG", 0)), mins),
            per90(safe_float(p.get("xA", 0)), mins),
            per90(safe_float(p.get("xGChain", 0)), mins),
            per90(safe_float(p.get("shots", 0)), mins),
            per90(safe_float(p.get("key_passes", 0)), mins),
            safe_int(p.get("games", 0)) / games_played if games_played else 0,
        ]

    tv = _vec(target, t_mins)

    candidates = []
    for p in all_players:
        if p.get("player_name") == name:
            continue
        if primary_position(p.get("position", "")) != position:
            continue
        mins = safe_int(p.get("time", 0))
        if mins < 450:
            continue
        candidates.append((p, _vec(p, mins)))

    if not candidates:
        return jsonify({"similar": []})

    # Normalize all vectors together so each dimension is on [0,1]
    all_vecs = [tv] + [cv for _, cv in candidates]
    n_dims   = len(tv)
    dim_max  = [max(v[i] for v in all_vecs) or 1 for i in range(n_dims)]
    tv_n     = [tv[i] / dim_max[i] for i in range(n_dims)]

    # Cosine similarity
    def _cosine(a, b):
        dot  = sum(a[i] * b[i] for i in range(len(a)))
        na   = sum(x**2 for x in a) ** 0.5
        nb   = sum(x**2 for x in b) ** 0.5
        return round(dot / (na * nb), 3) if na and nb else 0.0

    scored = sorted(
        [(p, _cosine(tv_n, [cv[i] / dim_max[i] for i in range(n_dims)])) for p, cv in candidates],
        key=lambda x: -x[1]
    )

    top20   = scored[:20]
    tm_data = bulk_get_values([p.get("player_name") for p, _ in top20])

    results = []
    for p, sim in top20:
        pname  = p.get("player_name")
        entry  = tm_data.get(pname, {})
        if not isinstance(entry, dict):
            entry = {"value_m": entry, "age": None}
        tm_val = entry.get("value_m")
        age    = entry.get("age")

        if tm_val is not None and tm_val > budget:
            continue

        league = p.get("league", "EPL")
        mins   = safe_int(p.get("time", 0))
        gms    = safe_int(p.get("games", 0))
        results.append({
            "name":         pname,
            "team":         p.get("team_title"),
            "league":       LEAGUE_LABELS.get(league, league),
            "league_code":  league,
            "age":          age,
            "tm_value_m":   tm_val,
            "games":        gms,
            "xg_per90":     per90(safe_float(p.get("xG", 0)), mins),
            "xa_per90":     per90(safe_float(p.get("xA", 0)), mins),
            "chain_per90":  per90(safe_float(p.get("xGChain", 0)), mins),
            "availability": round(gms / games_played, 3) if games_played else 0,
            "similarity":   round(sim * 100),
        })
        if len(results) >= 8:
            break

    return jsonify({"similar": results, "target": name})


@app.route("/api/gems")
def hidden_gems():
    """
    Market-wide player discovery — no team context needed.
    Returns the best value players for a given position and budget,
    ranked by quality_score (league-difficulty adjusted), then value-for-money.

    Query params:
        position  — GK / D / M / F (default M)
        budget    — max TM value in £m (default 50)
        league    — filter to one league code, or "all" (default all)
        sort      — "quality" | "value" (default value — best bang-per-£m)
    """
    position = request.args.get("position", "M")
    budget   = float(request.args.get("budget", 50))
    league   = request.args.get("league", "all")
    sort_by  = request.args.get("sort", "value")
    max_age_raw = request.args.get("max_age", "")
    max_age  = int(max_age_raw) if max_age_raw.strip().isdigit() else None

    all_players = get_all_league_players()

    # Approximate current games played from EPL data
    epl_players = [p for p in all_players if p.get("league") == "EPL"]
    games_played = max((safe_int(p.get("games", 0)) for p in epl_players), default=30)

    # Flat generic weights — not team-style-specific, suitable for open scouting
    GEMS_WEIGHTS = {
        "GK": {"chain_w": 0.25, "avail_w": 0.55, "xg_xa_w": 0.20},
        "D":  {"chain_w": 0.45, "avail_w": 0.35, "xg_xa_w": 0.20},
        "M":  {"chain_w": 0.45, "avail_w": 0.25, "xg_xa_w": 0.30},
        "F":  {"chain_w": 0.20, "avail_w": 0.20, "xg_xa_w": 0.60},
    }
    w = GEMS_WEIGHTS.get(position, GEMS_WEIGHTS["M"])

    pool = []
    for p in all_players:
        pos = primary_position(p.get("position", ""))
        if pos != position:
            continue
        if league != "all" and p.get("league") != league:
            continue
        minutes = safe_int(p.get("time", 0))
        if minutes < 360:
            continue
        lg      = p.get("league", "EPL")
        npxg    = safe_float(p.get("npxG", 0))
        xg      = safe_float(p.get("xG", 0))
        xa      = safe_float(p.get("xA", 0))
        chain   = safe_float(p.get("xGChain", 0))
        gms     = safe_int(p.get("games", 0))

        scoring_xg = npxg if (pos == "F" and npxg > 0) else xg
        xg_p90 = per90(scoring_xg, minutes)
        xa_p90 = per90(xa, minutes)
        ch_p90 = per90(chain, minutes)
        avail  = round(gms / games_played, 3) if games_played else 0

        diff      = LEAGUE_DIFFICULTY.get(lg, 0.85)
        raw_score = ch_p90 * w["chain_w"] + avail * w["avail_w"] + (xg_p90 + xa_p90) * w["xg_xa_w"]
        quality   = round(raw_score * diff, 4)

        pool.append({
            "name":          p.get("player_name"),
            "player_id":     p.get("id"),
            "team":          p.get("team_title"),
            "league":        LEAGUE_LABELS.get(lg, lg),
            "league_code":   lg,
            "position":      POSITION_MAP.get(pos, pos),
            "sub_position":  sub_position_label(p.get("position", "")),
            "games":         gms,
            "minutes":       minutes,
            "goals":         safe_int(p.get("goals", 0)),
            "np_goals":      safe_int(p.get("npg", 0)),
            "assists":       safe_int(p.get("assists", 0)),
            "xg_per90":      per90(xg, minutes),
            "npxg_per90":    per90(npxg, minutes),
            "xa_per90":      xa_p90,
            "chain_per90":   ch_p90,
            "shots_per90":   per90(safe_float(p.get("shots", 0)), minutes),
            "key_passes_per90": per90(safe_float(p.get("key_passes", 0)), minutes),
            "availability":  avail,
            "quality_score": quality,
            "league_difficulty": diff,
        })

    # Sort by raw quality first to pick top 80 for TM lookup
    pool.sort(key=lambda x: -x["quality_score"])
    # Per-club cap so no single big club floods results
    top_pool, club_count = [], {}
    for p in pool:
        c = p["team"]
        if club_count.get(c, 0) < 3:
            top_pool.append(p)
            club_count[c] = club_count.get(c, 0) + 1
        if len(top_pool) >= 100:
            break

    tm_data = bulk_get_values([p["name"] for p in top_pool])

    results = []
    for p in top_pool:
        entry  = tm_data.get(p["name"], {})
        if not isinstance(entry, dict):
            entry = {"value_m": entry, "age": None}
        tm_val = entry.get("value_m")
        age    = entry.get("age")
        p["tm_value_m"] = tm_val
        p["age"]        = age
        p["age_factor_applied"] = age_factor(age)

        if tm_val is not None and tm_val > budget:
            continue
        if max_age is not None and age is not None and age > max_age:
            continue

        p["value_for_money"] = round(p["quality_score"] / tm_val * 100, 2) if tm_val else None

        # Photo from TM cache (same CDN URL construction as squad endpoint)
        name_key = (p.get("name") or "").lower()
        _tc_entry   = _tm_cache().get(name_key, {})
        _tc_profile = _tc_entry.get("profile_url", "") or ""
        _tc_id      = _tc_profile.split("/")[-1] if _tc_profile else None
        p["photo_url"] = (
            f"https://img.a.transfermarkt.technology/portrait/header/{_tc_id}@2x.jpg"
            if _tc_id and _tc_id.isdigit() else None
        )
        # TM position from cache if available
        p["tm_position"] = _tc_entry.get("tm_position") or p.get("sub_position")

        # FPL enrichment for EPL GK/DEF
        if p.get("league_code") == "EPL" and position in ("GK", "D"):
            fpl_e = get_fpl_enrichment(p["name"])
            if fpl_e:
                p["saves_per90"]      = fpl_e.get("saves_per90")
                p["clean_sheet_rate"] = fpl_e.get("clean_sheet_rate")
                p["goals_prevented"]  = fpl_e.get("goals_prevented")
                p["def_actions_p90"]  = fpl_e.get("def_actions_p90")
                p["xgc_per90"]        = fpl_e.get("xgc_per90")
                p["fpl_form"]         = fpl_e.get("fpl_form")
                p["chance_playing"]   = fpl_e.get("chance_playing")
                p["injury_news"]      = fpl_e.get("injury_news")
                shirt = shirt_number(p["name"], "GK" if position == "GK" else "D")
                fpl_score = _squad_score(shirt, 0, 0, 0, p.get("availability", 1.0), fpl=fpl_e)
                if position == "GK" and fpl_e.get("saves_per90") is not None:
                    p["quality_score"] = round(fpl_score, 4)
                elif position == "D" and fpl_e.get("def_actions_p90") is not None:
                    p["quality_score"] = round(p["quality_score"] * 0.50 + fpl_score * 0.50, 4)
                # Update value_for_money with revised quality
                p["value_for_money"] = round(p["quality_score"] / p["tm_value_m"] * 100, 2) if p.get("tm_value_m") else None

        results.append(p)

    # Sort
    if sort_by == "quality":
        results.sort(key=lambda x: -x["quality_score"])
    else:  # value — best quality per £m
        results.sort(key=lambda x: -(x["value_for_money"] or 0))

    final = results[:20]

    # Enrich with trajectory
    try:
        prev_season   = str(int(SEASON) - 1)
        hist_players  = get_history_players(prev_season)
        hist_index    = build_history_index(hist_players)
        for p in final:
            enrich_trajectory(p, hist_index)
    except Exception:
        for p in final:
            p.setdefault("trajectory", None)
            p.setdefault("trajectory_pct", None)

    return jsonify({
        "gems":          final,
        "position":      position,
        "budget":        budget,
        "league_filter": league,
        "sort":          sort_by,
        "total_pool":    len(pool),
    })


@app.route("/api/data_status")
def data_status():
    """
    Return a snapshot of all cache populations so you can see exactly how
    complete the data is at any moment.
    """
    import glob as _glob

    # Players cache
    players_total = 0
    players_season = None
    players_ts = None
    if os.path.exists(PLAYERS_CACHE_FILE):
        try:
            with open(PLAYERS_CACHE_FILE) as f:
                pc = json.load(f)
            players_total  = len(pc.get("players", []))
            players_season = pc.get("season")
            players_ts     = pc.get("ts")
        except Exception:
            pass

    # TM cache
    tm_total = tm_with_value = tm_with_profile = tm_with_injuries = 0
    if os.path.exists(os.path.join(os.path.dirname(__file__), "tm_cache.json")):
        from transfermarkt import _load_cache as _tm_load
        tm = _tm_load()
        tm_total        = len(tm)
        tm_with_value   = sum(1 for v in tm.values() if isinstance(v, dict) and v.get("value_m") is not None)
        tm_with_profile = sum(1 for v in tm.values() if isinstance(v, dict) and v.get("profile_scraped"))
        tm_with_injuries = sum(1 for v in tm.values() if isinstance(v, dict) and v.get("injuries_scraped"))

    # History cache
    history_seasons = []
    if os.path.exists(HISTORY_CACHE_FILE):
        try:
            with open(HISTORY_CACHE_FILE) as f:
                hc = json.load(f)
            for season, data in hc.items():
                history_seasons.append({
                    "season": season,
                    "players": len(data.get("players", [])),
                })
        except Exception:
            pass

    # Form cache
    form_entries = 0
    if os.path.exists(FORM_CACHE_FILE):
        try:
            with open(FORM_CACHE_FILE) as f:
                fc = json.load(f)
            form_entries = len(fc)
        except Exception:
            pass

    return jsonify({
        "current_season": SEASON,
        "players_cache": {
            "total_players": players_total,
            "season": players_season,
            "coverage_pct": round(tm_with_value * 100 / players_total, 1) if players_total else 0,
        },
        "tm_cache": {
            "total_entries":    tm_total,
            "with_value":       tm_with_value,
            "with_profile":     tm_with_profile,
            "with_injuries":    tm_with_injuries,
            "pct_valued":       round(tm_with_value * 100 / max(players_total, 1), 1),
        },
        "history_cache": {
            "seasons_cached": history_seasons,
        },
        "form_cache": {
            "entries": form_entries,
        },
        "ml_model": {
            "available": _ML_AVAILABLE,
            "training_instances": 182 if _ML_AVAILABLE else 0,
        },
    })


_POSITION_MAP_SIMPLE = {
    "GK": "GK", "GK S": "GK",
    "D": "D", "D S": "D",
    "D M": "M", "D M S": "M",   # defensive mids are midfielders, not defenders
    "M": "M", "M S": "M", "D F M S": "M", "D F M": "M",
    "F": "F", "F S": "F", "F M": "F", "F M S": "F", "D F S": "F",
}


def _training_data_breakdown():
    """Read transfer_dataset.csv and return league/position/season breakdown."""
    dataset_path = os.path.join(os.path.dirname(__file__), "ml", "transfer_dataset.csv")
    if not os.path.exists(dataset_path):
        return None
    try:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        df["pos_group"] = df["position"].apply(
            lambda x: _POSITION_MAP_SIMPLE.get(str(x).strip(), "M")
        )
        cross = df[df["source_league"] != "EPL"]
        by_league = cross["source_league"].value_counts().to_dict()
        by_pos    = cross["pos_group"].value_counts().to_dict()
        season_range = [int(df["transfer_season"].min()), int(df["transfer_season"].max())]
        return {
            "total":           int(len(df)),
            "cross_league":    int(len(cross)),
            "domestic_epl":    int(len(df) - len(cross)),
            "by_league":       {k: int(v) for k, v in sorted(by_league.items(), key=lambda x: -x[1])},
            "by_position":     {k: int(v) for k, v in sorted(by_pos.items(), key=lambda x: -x[1])},
            "season_range":    season_range,
        }
    except Exception:
        return None


@app.route("/api/model_info")
def model_info():
    """Return ML model availability, training metrics, calibrated weights, and data breakdown."""
    cal_summary = {}
    if _CALIBRATED_WEIGHTS:
        for pos, w in _CALIBRATED_WEIGHTS.items():
            cal_summary[pos] = {
                "chain_w":     w.get("chain_w"),
                "avail_w":     w.get("avail_w"),
                "xg_xa_w":     w.get("xg_xa_w"),
                "n":           w.get("n"),
                "cv_spearman": w.get("cv_spearman"),
                "blend_ratio": w.get("blend_ratio"),
                "ci_lo":       w.get("ci_lo"),
                "ci_hi":       w.get("ci_hi"),
            }

    breakdown = _training_data_breakdown()

    m    = model_metrics()    if _ML_AVAILABLE else None
    m_cl = model_metrics_cl() if _ML_AVAILABLE else None
    # Normalise keys for frontend (both use cv_r2_mean / cv_mae_mean)
    def _norm(met):
        if not met: return None
        return {
            "cv_r2":  met.get("cv_r2_mean"),
            "cv_mae": met.get("cv_mae_mean"),
        }

    return jsonify({
        "ml_available":    _ML_AVAILABLE,
        "metrics":         _norm(m),
        "metrics_cl":      _norm(m_cl),
        "training_data":   breakdown,
        "calibrated_weights":      cal_summary or None,
        "calibrated_weights_note": (
            "Scoring weights optimised from {} cross-league transfer instances using "
            "Spearman rank correlation. Blended {:.0f}–{:.0f}% with style heuristics based on CV signal strength.".format(
                sum(w.get("n", 0) for w in _CALIBRATED_WEIGHTS.values()),
                min(w.get("blend_ratio", 0) for w in _CALIBRATED_WEIGHTS.values()) * 100,
                max(w.get("blend_ratio", 0) for w in _CALIBRATED_WEIGHTS.values()) * 100,
            )
        ) if cal_summary else None,
    })


if __name__ == "__main__":
    app.run(debug=True, port=4003)
