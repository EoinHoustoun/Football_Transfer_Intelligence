# -*- coding: utf-8 -*-
"""
ML data collector for TransferScout.

Five data-expansion strategies vs the original:

  1. More seasons    — back to 2014 (was 2015)
  2. More leagues    — added RFPL (Russian Premier League) as a source
  3. Looser minutes  — MIN_MINUTES_PRE 500→400, MIN_MINUTES_POST 500→360
  4. N+2 gap window  — player in source league at year N, joins EPL at N+2
                       (captures players who had a loan/intermediate year first)
  5. EPL→EPL         — domestic transfers (difficulty=1.0) add consistency signal

Output: ml/transfer_dataset.csv
"""

import asyncio
import json
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:
    import aiohttp
    from understat import Understat
except ImportError:
    print("understat/aiohttp not found. Run: pip3 install understat aiohttp")
    sys.exit(1)

SEASONS        = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
SOURCE_LEAGUES = ["La_liga", "Bundesliga", "Serie_A", "Ligue_1", "RFPL"]
TARGET_LEAGUE  = "EPL"
ALL_LEAGUES    = SOURCE_LEAGUES + [TARGET_LEAGUE]

MIN_MINUTES_PRE  = 400   # was 500
MIN_MINUTES_POST = 360   # was 500

# Max seasons gap between source-league season and EPL debut
MAX_GAP = 2   # captures N+1 and N+2 transfers

LEAGUE_DIFFICULTY = {
    "EPL":        1.00,
    "La_liga":    0.88,
    "Bundesliga": 0.87,
    "Serie_A":    0.82,
    "Ligue_1":    0.78,
    "RFPL":       0.72,
}

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "transfer_dataset.csv")
CACHE_FILE  = os.path.join(os.path.dirname(__file__), "collector_cache.json")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def _per90(stat, minutes):
    if not minutes or minutes < 1:
        return 0.0
    return round(stat * 90 / minutes, 4)


def _player_features(p):
    mins    = float(p.get("time",       0))
    games   = int  (p.get("games",      0))
    goals   = float(p.get("goals",      0))
    assists = float(p.get("assists",    0))
    xg      = float(p.get("xG",         0))
    xa      = float(p.get("xA",         0))
    xgc     = float(p.get("xGChain",    0))
    xgb     = float(p.get("xGBuildup",  0))
    npxg    = float(p.get("npxG",       0))
    shots   = float(p.get("shots",      0))
    kp      = float(p.get("key_passes", 0))
    return {
        "games":            games,
        "minutes":          mins,
        "goals_per90":      _per90(goals,   mins),
        "assists_per90":    _per90(assists, mins),
        "xg_per90":         _per90(xg,      mins),
        "xa_per90":         _per90(xa,      mins),
        "chain_per90":      _per90(xgc,     mins),
        "buildup_per90":    _per90(xgb,     mins),
        "npxg_per90":       _per90(npxg,    mins),
        "shots_per90":      _per90(shots,   mins),
        "key_passes_per90": _per90(kp,      mins),
        "availability":     round(mins / (games * 90), 3) if games > 0 else 0,
    }


async def _fetch_league_season(understat, league, season, cache):
    key = f"{league}_{season}"
    if key in cache:
        return cache[key]
    print(f"  Fetching {league} {season}-{(season%100)+1}...", flush=True)
    try:
        players = await understat.get_league_players(league, season)
        slim = [
            {
                "id":          p.get("id"),
                "name":        p.get("player_name") or p.get("name", ""),
                "position":    p.get("position", ""),
                "time":        p.get("time",       0),
                "games":       p.get("games",      0),
                "goals":       p.get("goals",      0),
                "assists":     p.get("assists",    0),
                "xG":          p.get("xG",         0),
                "xA":          p.get("xA",         0),
                "xGChain":     p.get("xGChain",    0),
                "xGBuildup":   p.get("xGBuildup",  0),
                "npxG":        p.get("npxG",       0),
                "shots":       p.get("shots",      0),
                "key_passes":  p.get("key_passes", 0),
                "team":        p.get("team_title", ""),
            }
            for p in players
        ]
        cache[key] = slim
        return slim
    except Exception as e:
        print(f"    WARN: {league} {season} — {e}")
        return []


def _make_row(name, source_league, post_season, position, pre, post,
              pre_trend, pre_trend_available, gap_years):
    return {
        "name":            name,
        "source_league":   source_league,
        "transfer_season": post_season,
        "gap_years":       gap_years,          # 1 = N+1, 2 = N+2
        "position":        position,
        "league_difficulty": LEAGUE_DIFFICULTY.get(source_league, 0.80),

        "pre_games":              pre["games"],
        "pre_minutes":            pre["minutes"],
        "pre_goals_per90":        pre["goals_per90"],
        "pre_assists_per90":      pre["assists_per90"],
        "pre_xg_per90":           pre["xg_per90"],
        "pre_xa_per90":           pre["xa_per90"],
        "pre_chain_per90":        pre["chain_per90"],
        "pre_buildup_per90":      pre["buildup_per90"],
        "pre_npxg_per90":         pre["npxg_per90"],
        "pre_shots_per90":        pre["shots_per90"],
        "pre_key_passes_per90":   pre["key_passes_per90"],
        "pre_availability":       pre["availability"],

        "pre_trend":           round(pre_trend, 4),
        "pre_trend_available": int(pre_trend_available),
        "age_at_transfer":     None,   # enriched from TM cache below

        "post_games":       post["games"],
        "post_minutes":     post["minutes"],
        "post_chain_per90": post["chain_per90"],
        "post_xg_per90":    post["xg_per90"],
        "post_xa_per90":    post["xa_per90"],
        "post_availability":post["availability"],
    }


async def collect():
    cache = _load_cache()

    # ── Step 1: fetch all league/season combos ─────────────────────────────────
    all_data = {}

    # All EPL seasons we might need as post-transfer targets
    epl_seasons_needed = set()
    for s in SEASONS:
        for gap in range(1, MAX_GAP + 1):
            epl_seasons_needed.add(s + gap)

    async with aiohttp.ClientSession() as session:
        understat = Understat(session)

        for season in SEASONS:
            for league in ALL_LEAGUES:
                players = await _fetch_league_season(understat, league, season, cache)
                all_data[(league, season)] = players

        for season in sorted(epl_seasons_needed - set(SEASONS)):
            players = await _fetch_league_season(understat, TARGET_LEAGUE, season, cache)
            all_data[(TARGET_LEAGUE, season)] = players

    _save_cache(cache)
    print("All fetches complete.\n")

    # ── Step 2: build EPL index {name_lower: {season: player_dict}} ───────────
    epl_index = {}
    for season in sorted(epl_seasons_needed):
        for p in all_data.get((TARGET_LEAGUE, season), []):
            nk = p["name"].lower().strip()
            epl_index.setdefault(nk, {})[season] = p

    # ── Step 3: cross-league transfers (N → N+gap, gap=1 or 2) ───────────────
    rows = []
    seen = set()   # (name, post_season) — avoid double-counting same player/season

    for season in SEASONS:
        for league in SOURCE_LEAGUES:
            source_players = all_data.get((league, season), [])

            for p in source_players:
                # RFPL transfers post-2022 no longer happen (sanctions cutoff)
                if league == "RFPL" and season >= 2022:
                    continue

                name     = p["name"].strip()
                nk       = name.lower()
                mins_pre = float(p.get("time", 0))
                if mins_pre < MIN_MINUTES_PRE:
                    continue

                # Was player already in EPL this season? (skip return loans etc.)
                epl_this_season = {q["name"].lower().strip()
                                   for q in all_data.get((TARGET_LEAGUE, season), [])}
                if nk in epl_this_season:
                    continue

                for gap in range(1, MAX_GAP + 1):
                    post_season = season + gap
                    if (nk, post_season) in seen:
                        continue

                    epl_entry = epl_index.get(nk, {}).get(post_season)
                    if not epl_entry:
                        continue

                    mins_post = float(epl_entry.get("time", 0))
                    if mins_post < MIN_MINUTES_POST:
                        continue

                    # For N+2: player must NOT have been in EPL in the intermediate year
                    if gap == 2:
                        epl_middle = {q["name"].lower().strip()
                                      for q in all_data.get((TARGET_LEAGUE, season + 1), [])}
                        if nk in epl_middle:
                            continue   # already came to EPL at N+1 — duplicate

                    # Pre-transfer trend vs previous season
                    prev_p = {q["name"].lower().strip(): q
                               for q in all_data.get((league, season - 1), [])}.get(nk)
                    if prev_p and float(prev_p.get("time", 0)) >= MIN_MINUTES_PRE:
                        pf = _player_features(prev_p)
                        pre_trend = ((p_feats := _player_features(p))["chain_per90"] - pf["chain_per90"]) / pf["chain_per90"] if pf["chain_per90"] > 0 else 0.0
                        pre_trend_available = True
                    else:
                        p_feats = _player_features(p)
                        pre_trend = 0.0
                        pre_trend_available = False

                    row = _make_row(
                        name, league, post_season, p.get("position", ""),
                        p_feats if "p_feats" in dir() else _player_features(p),
                        _player_features(epl_entry),
                        pre_trend, pre_trend_available, gap,
                    )
                    rows.append(row)
                    seen.add((nk, post_season))

    # ── Step 4: EPL→EPL domestic transfers (difficulty=1.0) ───────────────────
    epl_dom = 0
    for season in SEASONS:
        epl_pre  = all_data.get((TARGET_LEAGUE, season),     [])
        epl_post = all_data.get((TARGET_LEAGUE, season + 1), [])
        post_by_name = {p["name"].lower().strip(): p for p in epl_post}

        for p in epl_pre:
            nk       = p["name"].lower().strip()
            mins_pre = float(p.get("time", 0))
            if mins_pre < MIN_MINUTES_PRE:
                continue

            post_p = post_by_name.get(nk)
            if not post_p:
                continue
            mins_post = float(post_p.get("time", 0))
            if mins_post < MIN_MINUTES_POST:
                continue

            # Only include if they changed clubs (otherwise it's just same player next year)
            if p.get("team", "?") == post_p.get("team", "??"):
                continue

            if (nk, season + 1) in seen:
                continue

            pre_feats  = _player_features(p)
            post_feats = _player_features(post_p)

            # Trend vs the season before
            epl_prev = {q["name"].lower().strip(): q
                        for q in all_data.get((TARGET_LEAGUE, season - 1), [])}
            prev_p = epl_prev.get(nk)
            if prev_p and float(prev_p.get("time", 0)) >= MIN_MINUTES_PRE:
                pf = _player_features(prev_p)
                pre_trend = (pre_feats["chain_per90"] - pf["chain_per90"]) / pf["chain_per90"] if pf["chain_per90"] > 0 else 0.0
                pre_trend_available = True
            else:
                pre_trend = 0.0
                pre_trend_available = False

            row = _make_row(
                p["name"].strip(), "EPL", season + 1, p.get("position", ""),
                pre_feats, post_feats, pre_trend, pre_trend_available, 1,
            )
            rows.append(row)
            seen.add((nk, season + 1))
            epl_dom += 1

    print(f"EPL domestic transfers added: {epl_dom}")

    # ── Step 5: age enrichment from TM cache ──────────────────────────────────
    import datetime as _dt
    CURRENT_SEASON_YEAR = _dt.datetime.now().year
    try:
        tm_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tm_cache.json")
        with open(tm_path) as f:
            tm_cache = json.load(f)
        enriched = 0
        for row in rows:
            key = row["name"].lower().strip()
            entry = tm_cache.get(key, {})
            current_age = entry.get("age") if isinstance(entry, dict) else None
            if current_age and isinstance(current_age, (int, float)) and 15 < current_age < 50:
                years_ago = CURRENT_SEASON_YEAR - (row["transfer_season"] - 1)
                row["age_at_transfer"] = max(15, min(42, int(current_age) - years_ago))
                enriched += 1
        print(f"Age enriched: {enriched}/{len(rows)} from TM cache")
    except Exception as e:
        print(f"Age enrichment skipped: {e}")

    df = pd.DataFrame(rows)

    # ── Step 6: merge FBref transfer instances (Championship/Eredivisie/Primeira Liga) ──
    fbref_instances_path = os.path.join(os.path.dirname(__file__), "fbref_transfer_instances.csv")
    if os.path.exists(fbref_instances_path):
        try:
            df_fbref = pd.read_csv(fbref_instances_path)
            before = len(df)
            df = pd.concat([df, df_fbref], ignore_index=True).drop_duplicates(
                subset=["name", "transfer_season", "source_league"]
            )
            print(f"Merged FBref instances: +{len(df) - before} rows (from {len(df_fbref)} total FBref)")
        except Exception as e:
            print(f"FBref merge skipped: {e}")

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nDataset saved: {OUTPUT_FILE}")
    print(f"Total instances: {len(df)}")
    print(f"\nSource breakdown:\n{df['source_league'].value_counts().to_string()}")
    print(f"\nGap breakdown:\n{df['gap_years'].value_counts().sort_index().to_string()}")
    print(f"\nSeason breakdown:\n{df['transfer_season'].value_counts().sort_index().to_string()}")
    print(f"\nPost EPL chain_per90:\n{df['post_chain_per90'].describe().to_string()}")
    return df


if __name__ == "__main__":
    asyncio.run(collect())
