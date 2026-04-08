#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-cache Transfermarkt Phase 1 (market value + age) for every player
in players_cache.json that hasn't been scraped yet.

Run once to populate tm_cache.json for the full ~2,600-player pool.
Subsequent runs are near-instant (skips already-cached entries).

Usage:
    python3 pre_cache_tm.py            # skip already-cached players
    python3 pre_cache_tm.py --all      # re-scrape every player (slow)
    python3 pre_cache_tm.py --status   # just show cache stats, don't scrape

At ~0.7s/player the first full run takes ~30 minutes.
Progress is saved every 25 players — safe to interrupt with Ctrl+C and resume.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from transfermarkt import _scrape_search, _migrate_entry, _load_cache, _save_cache, EUR_TO_GBP

PLAYERS_CACHE = os.path.join(os.path.dirname(__file__), "players_cache.json")
SAVE_INTERVAL = 25


def load_all_player_names():
    if not os.path.exists(PLAYERS_CACHE):
        print("players_cache.json not found — start the app once to populate it.")
        sys.exit(1)
    with open(PLAYERS_CACHE) as f:
        pc = json.load(f)
    players = pc.get("players", [])
    # Deduplicate by name (players can appear in multiple leagues e.g. mid-season transfers)
    seen, names = set(), []
    for p in players:
        name = p.get("player_name", "").strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names, pc.get("season", "unknown")


def print_status(tm_cache, total_names):
    has_value    = sum(1 for v in tm_cache.values() if isinstance(v, dict) and v.get("value_m") is not None)
    has_profile  = sum(1 for v in tm_cache.values() if isinstance(v, dict) and v.get("profile_scraped"))
    has_injuries = sum(1 for v in tm_cache.values() if isinstance(v, dict) and v.get("injuries_scraped"))
    cached_total = len(tm_cache)

    print(f"\n{'='*55}")
    print(f"  TM Cache Status")
    print(f"{'='*55}")
    print(f"  Understat players (all leagues): {total_names:,}")
    print(f"  Players in TM cache:             {cached_total:,}  ({cached_total*100//max(total_names,1)}%)")
    print(f"    with market value:             {has_value:,}  ({has_value*100//max(cached_total,1)}%)")
    print(f"    with contract/nationality:     {has_profile:,}")
    print(f"    with injury history:           {has_injuries:,}")

    uncached = total_names - sum(1 for n in [None] * total_names if False)  # placeholder
    not_in_cache = sum(1 for n in [None] * total_names if False)
    print(f"{'='*55}\n")


def main():
    force_all     = "--all"    in sys.argv
    status_only   = "--status" in sys.argv

    all_names, season = load_all_player_names()
    tm_cache = _load_cache()

    print(f"\nUnderstat season: {season}")
    print(f"Total unique players: {len(all_names):,}")

    has_value   = sum(1 for v in tm_cache.values() if isinstance(v, dict) and v.get("value_m") is not None)
    cached_keys = set(tm_cache.keys())
    print(f"TM cache: {len(tm_cache):,} entries, {has_value:,} with market value")

    if status_only:
        print_status(tm_cache, len(all_names))
        return

    if force_all:
        to_scrape = all_names
        print(f"--all flag: re-scraping all {len(to_scrape):,} players")
    else:
        to_scrape = [n for n in all_names if n.lower().strip() not in cached_keys]
        print(f"Not yet cached: {len(to_scrape):,} players")

    if not to_scrape:
        print("\nAll players already cached! Run with --all to force a refresh.")
        print_status(tm_cache, len(all_names))
        return

    est_mins = len(to_scrape) * 0.7 / 60
    print(f"Estimated time: ~{est_mins:.0f} minutes")
    print(f"Saving every {SAVE_INTERVAL} players (safe to interrupt)\n")
    print(f"{'─'*55}")

    found = 0
    not_found = 0
    start = time.time()

    try:
        for i, name in enumerate(to_scrape, 1):
            key = name.lower().strip()
            eur_m, age, profile_url = _scrape_search(name)
            gbp_m = round(eur_m * EUR_TO_GBP, 1) if eur_m is not None else None

            entry = _migrate_entry({
                "value_m":     gbp_m,
                "age":         age,
                "profile_url": profile_url,
            })
            tm_cache[key] = entry

            if eur_m is not None:
                found += 1
                print(f"[{i:>4}/{len(to_scrape)}] ✓ {name:<35} £{gbp_m}m  age {age}")
            else:
                not_found += 1
                print(f"[{i:>4}/{len(to_scrape)}] – {name:<35} not found on TM")

            # Save periodically
            if i % SAVE_INTERVAL == 0:
                _save_cache(tm_cache)
                elapsed  = time.time() - start
                rate     = i / elapsed
                remaining_s = (len(to_scrape) - i) / rate
                remaining_m = remaining_s / 60
                pct = i * 100 // len(to_scrape)
                print(f"\n{'─'*55}")
                print(f"  Saved  ·  {i}/{len(to_scrape)} ({pct}%)  ·  ~{remaining_m:.0f}m remaining")
                print(f"{'─'*55}\n")

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving progress...")

    _save_cache(tm_cache)
    elapsed = time.time() - start

    print(f"\n{'='*55}")
    print(f"  Done in {elapsed/60:.1f} minutes")
    print(f"  Found:     {found:,} players with TM values")
    print(f"  Not found: {not_found:,} (name mismatches / not on TM)")
    print(f"  TM cache now has {len(tm_cache):,} entries")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
