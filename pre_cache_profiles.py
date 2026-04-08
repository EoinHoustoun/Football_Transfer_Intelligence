#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-cache Transfermarkt Phase 2 (contract, nationality, granular position)
for every player in tm_cache.json that has a profile_url but hasn't had
their profile scraped yet.

Run after pre_cache_tm.py has completed Phase 1 for the full player pool.

What this adds per player:
  - contract_expires   (e.g. "30/06/2026")
  - contract_urgency   (expired/urgent/soon/medium/long)
  - nationality        (e.g. "Spain")
  - tm_position        (e.g. "Centre-Back", "Attacking Midfield", "Left Winger")
  - position_code      (CB / CAM / LW etc.)

Having granular positions for 2,500+ players (not just the final 15 recommendations)
means sub-position filtering works on the full candidate pool.

Usage:
    python3 pre_cache_profiles.py            # skip already-scraped players
    python3 pre_cache_profiles.py --all      # re-scrape all profiles
    python3 pre_cache_profiles.py --status   # show stats only

At ~0.7s/player this takes ~30 minutes for the full pool.
Safe to interrupt — saves every 25 players.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from transfermarkt import (
    _scrape_profile, _migrate_entry, _load_cache, _save_cache,
    contract_urgency,
)

SAVE_INTERVAL = 25


def main():
    force_all   = "--all"    in sys.argv
    status_only = "--status" in sys.argv

    cache = _load_cache()

    has_url      = [(k, v) for k, v in cache.items()
                    if isinstance(v, dict) and v.get("profile_url")]
    has_scraped  = [(k, v) for k, v in has_url if v.get("profile_scraped")]

    print(f"\n{'='*55}")
    print(f"  TM Phase 2 Profile Cache Status")
    print(f"{'='*55}")
    print(f"  Players with profile URL:    {len(has_url):,}")
    print(f"  Already profile-scraped:     {len(has_scraped):,}")
    print(f"  Remaining to scrape:         {len(has_url) - len(has_scraped):,}")
    print(f"{'='*55}\n")

    if status_only:
        return

    if force_all:
        to_scrape = has_url
    else:
        to_scrape = [(k, v) for k, v in has_url if not v.get("profile_scraped")]

    if not to_scrape:
        print("All profiles already scraped!")
        return

    est_mins = len(to_scrape) * 0.7 / 60
    print(f"To scrape: {len(to_scrape):,} players  (~{est_mins:.0f} minutes)")
    print(f"Saving every {SAVE_INTERVAL} players — safe to interrupt\n")
    print(f"{'─'*55}")

    found = 0
    not_found = 0
    start = time.time()

    try:
        for i, (key, entry) in enumerate(to_scrape, 1):
            profile_url = entry.get("profile_url")
            contract_expires, nationality, tm_position = _scrape_profile(profile_url)

            entry["contract_expires"] = contract_expires
            entry["nationality"]      = nationality
            entry["tm_position"]      = tm_position
            entry["profile_scraped"]  = True
            entry["contract_urgency"] = contract_urgency(contract_expires)
            cache[key] = entry

            name_display = key[:35]
            if contract_expires or nationality:
                found += 1
                nat_str = nationality or "?"
                exp_str = contract_expires or "?"
                pos_str = tm_position or "?"
                print(f"[{i:>4}/{len(to_scrape)}] ✓ {name_display:<36} {nat_str:<12} {pos_str:<22} {exp_str}")
            else:
                not_found += 1
                print(f"[{i:>4}/{len(to_scrape)}] – {name_display:<36} profile not parsed")

            if i % SAVE_INTERVAL == 0:
                _save_cache(cache)
                elapsed = time.time() - start
                rate = i / elapsed
                remaining_m = (len(to_scrape) - i) / rate / 60
                pct = i * 100 // len(to_scrape)
                print(f"\n{'─'*55}")
                print(f"  Saved · {i}/{len(to_scrape)} ({pct}%) · ~{remaining_m:.0f}m remaining")
                print(f"{'─'*55}\n")

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving progress...")

    _save_cache(cache)
    elapsed = time.time() - start

    print(f"\n{'='*55}")
    print(f"  Done in {elapsed/60:.1f} minutes")
    print(f"  Profiles parsed: {found:,}")
    print(f"  Not parsed:      {not_found:,}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
