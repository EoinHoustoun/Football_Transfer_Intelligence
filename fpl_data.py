# -*- coding: utf-8 -*-
"""
FPL API data fetcher for TransferScout.
Pulls goalkeeper and defender stats from the official Fantasy Premier League API
(free, no authentication required for bootstrap data).

Provides per-player enrichment for EPL players:
  GK:  saves/90, clean_sheet_rate, goals_conceded/90, xGC/90, save_pct
  DEF: clean_sheet_rate, goals_conceded/90, xGC/90, defensive_actions/90 (CBI+T)
  ALL: form (rolling FPL form score), chance_playing_next, ict_index
"""

import json
import os
import time
import unicodedata
import requests

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_CACHE_FILE    = os.path.join(os.path.dirname(__file__), "fpl_cache.json")
FPL_CACHE_TTL     = 4 * 3600   # 4 hours — FPL updates stats after each GW

# FPL element_type → position group
FPL_POS_MAP = {1: "GK", 2: "D", 3: "M", 4: "F"}


def _norm(name: str) -> str:
    """Normalise a player name for fuzzy matching."""
    name = unicodedata.normalize("NFD", name or "")
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    return name.lower().strip()


def _fetch_fpl_bootstrap() -> dict:
    """Fetch and parse FPL bootstrap-static. Returns raw dict."""
    resp = requests.get(FPL_BOOTSTRAP_URL, timeout=15, headers={
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
    })
    resp.raise_for_status()
    return resp.json()


def _load_fpl_cache() -> dict:
    if os.path.exists(FPL_CACHE_FILE):
        try:
            with open(FPL_CACHE_FILE) as f:
                cached = json.load(f)
            if time.time() - cached.get("ts", 0) < FPL_CACHE_TTL:
                return cached.get("data", {})
        except Exception:
            pass
    return {}


def _save_fpl_cache(data: dict):
    try:
        with open(FPL_CACHE_FILE, "w") as f:
            json.dump({"ts": time.time(), "data": data}, f)
    except Exception:
        pass


def get_fpl_player_data() -> dict:
    """
    Returns a dict keyed by normalised player name → enrichment dict.
    Covers all EPL players in the current FPL season.
    """
    cached = _load_fpl_cache()
    if cached:
        return cached

    try:
        raw = _fetch_fpl_bootstrap()
    except Exception:
        return {}

    # Build team_id → team_name mapping
    team_map = {t["id"]: t["name"] for t in raw.get("teams", [])}

    result = {}
    for p in raw.get("elements", []):
        minutes = p.get("minutes") or 0
        if minutes < 90:
            continue

        pos  = FPL_POS_MAP.get(p.get("element_type"), "M")
        mins = max(minutes, 1)

        # ── Core computed per-90 stats ─────────────────────────────────────
        saves_p90  = round(float(p.get("saves", 0) or 0) / mins * 90, 2)
        cs_rate    = round(float(p.get("clean_sheets_per_90") or 0), 3)
        gc_p90     = round(float(p.get("goals_conceded_per_90") or 0), 3)
        xgc_p90    = round(float(p.get("expected_goals_conceded_per_90") or 0), 3)

        # Defensive actions per 90: clearances+blocks+interceptions + tackles
        cbi        = float(p.get("clearances_blocks_interceptions") or 0)
        tackles    = float(p.get("tackles") or 0)
        def_actions_p90 = round((cbi + tackles) / mins * 90, 2)

        # Goals prevented proxy (saves vs shots on target faced estimate).
        # FPL doesn't give shots on target directly, but xGC vs actual gives
        # goalkeeper over/under-performance: positive = preventing more than xGC
        xgc_total = float(p.get("expected_goals_conceded") or 0)
        gc_actual = float(p.get("goals_conceded") or 0)
        goals_prevented = round(xgc_total - gc_actual, 2) if xgc_total > 0 else None

        # Form — FPL's rolling points-per-game over recent games
        form      = round(float(p.get("form") or 0), 1)
        ict       = round(float(p.get("ict_index") or 0), 1)
        bonus_p90 = round(float(p.get("bonus") or 0) / mins * 90, 2)

        # Availability — FPL's injury/suspension probability
        chance    = p.get("chance_of_playing_next_round")  # 0-100 or None
        news      = p.get("news") or ""

        entry = {
            "fpl_id":            p.get("id"),
            "fpl_position":      pos,
            "fpl_team":          team_map.get(p.get("team"), ""),
            "fpl_web_name":      p.get("web_name", ""),
            "fpl_minutes":       minutes,
            "fpl_form":          form,
            "fpl_ict":           ict,
            "fpl_bonus_p90":     bonus_p90,
            "chance_playing":    chance,      # None = no concern, 0-100 = %
            "injury_news":       news if news else None,
            # GK-specific
            "saves":             int(p.get("saves") or 0),
            "saves_per90":       saves_p90,
            "clean_sheets":      int(p.get("clean_sheets") or 0),
            "clean_sheet_rate":  cs_rate,
            "goals_conceded":    int(gc_actual),
            "goals_conceded_p90": gc_p90,
            "xgc_per90":         xgc_p90,
            "goals_prevented":   goals_prevented,  # + = keeper saving more than xGC predicts
            # DEF-specific
            "def_actions_p90":   def_actions_p90,
            "cbi":               int(cbi),
            "tackles":           int(tackles),
        }
        # Index by both first+last name and last name for flexible matching
        full_norm = _norm(f"{p.get('first_name','')} {p.get('second_name','')}")
        web_norm  = _norm(p.get("web_name", ""))
        last_norm = _norm(p.get("second_name", ""))
        result[full_norm] = entry
        if web_norm and web_norm not in result:
            result[web_norm] = entry
        if last_norm and last_norm not in result:
            result[last_norm] = entry

    _save_fpl_cache(result)
    return result


# Module-level cache — loaded once per process, refreshed when file TTL expires
_fpl_data_cache = None

def fpl_data() -> dict:
    global _fpl_data_cache
    if _fpl_data_cache is None:
        _fpl_data_cache = get_fpl_player_data()
    return _fpl_data_cache


def get_fpl_enrichment(player_name: str) -> dict:
    """
    Look up FPL enrichment for a single player by name.
    Returns empty dict if not found (non-EPL player, or name mismatch).
    """
    d = fpl_data()
    n = _norm(player_name)
    if n in d:
        return d[n]
    # Try last word only
    last = n.split()[-1] if n.split() else ""
    return d.get(last, {})


def invalidate_fpl_cache():
    """Force a fresh fetch on next access."""
    global _fpl_data_cache
    _fpl_data_cache = None
    if os.path.exists(FPL_CACHE_FILE):
        os.remove(FPL_CACHE_FILE)
