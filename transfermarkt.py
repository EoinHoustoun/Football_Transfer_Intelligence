# -*- coding: utf-8 -*-
"""
Transfermarkt scraper — three-phase approach:
  Phase 1 (search page)   — value, age, profile_url              → cached permanently
  Phase 2 (profile page)  — contract_expires, nationality        → cached permanently
  Phase 3 (injuries page) — injury history, risk score           → cached permanently

Cache format per player:
  {value_m, age, profile_url,
   contract_expires, nationality, profile_scraped,
   injuries, injury_summary, injuries_scraped}
"""
import re
import json
import os
import time
import threading
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# Semaphore limits concurrent outbound TM requests to avoid hammering the server.
# 4 workers * 0.3s sleep ≈ same effective rate as old sequential 0.6s but 4× faster.
_TM_SEMAPHORE = threading.Semaphore(4)

CACHE_FILE = os.path.join(os.path.dirname(__file__), "tm_cache.json")
EUR_TO_GBP = 0.86
TM_BASE    = "https://www.transfermarkt.com"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) Gecko/20100101 Firefox/124.0"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": TM_BASE + "/",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}

_session = None


def _get_session():
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update(HEADERS)
        try:
            _session.get(TM_BASE + "/", timeout=8)
        except Exception:
            pass
    return _session


def _load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_cache(cache):
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass


def _migrate_entry(entry):
    """Ensure cache entry is a dict with all expected keys."""
    if not isinstance(entry, dict):
        entry = {"value_m": entry, "age": None}
    entry.setdefault("profile_url",      None)
    entry.setdefault("contract_expires", None)
    entry.setdefault("nationality",      None)
    entry.setdefault("profile_scraped",  False)
    entry.setdefault("photo_url",        None)
    entry.setdefault("injuries",         None)   # list of records or None
    entry.setdefault("injury_summary",   None)   # computed summary dict
    entry.setdefault("injuries_scraped", False)
    return entry


# ─── Parsing helpers ──────────────────────────────────────────────────────────

def _parse_value_eur(text):
    text = text.strip().replace("\xa0", "").replace(",", ".")
    m = re.search(r"€\s*([\d.]+)\s*(k|m|bn)?", text, re.IGNORECASE)
    if not m:
        return None
    num  = float(m.group(1))
    unit = (m.group(2) or "m").lower()
    if unit == "k":   return num / 1000
    if unit == "bn":  return num * 1000
    return num


def contract_urgency(expires_str):
    """
    Given a DD/MM/YYYY string, return one of:
      'expired' | 'urgent' (<6 months) | 'soon' (6-18 months) |
      'medium' (18-36 months) | 'long' (>36 months) | None
    """
    if not expires_str:
        return None
    try:
        exp = datetime.strptime(expires_str, "%d/%m/%Y")
        months_left = (exp - datetime.utcnow()).days / 30.4
        if months_left < 0:    return "expired"
        if months_left < 6:    return "urgent"    # bargain — will leave for free soon
        if months_left < 18:   return "soon"      # leverage to negotiate lower fee
        if months_left < 36:   return "medium"
        return "long"
    except Exception:
        return None


# ─── Phase 1: search page ─────────────────────────────────────────────────────

def _scrape_search(player_name):
    """Return (eur_m, age, profile_url) from TM search page."""
    try:
        with _TM_SEMAPHORE:
            time.sleep(0.35)
            sess = _get_session()
            resp = sess.get(
                TM_BASE + "/schnellsuche/ergebnis/schnellsuche",
                params={"query": player_name, "x": 0, "y": 0},
                timeout=10,
            )
        if resp.status_code != 200:
            return None, None, None
        return _parse_search_page(BeautifulSoup(resp.text, "html.parser"))
    except Exception:
        return None, None, None


def _parse_search_page(soup):
    tables = soup.find_all("table", class_="items")
    if not tables:
        return None, None, None

    player_table = None
    for tbl in tables:
        prev = tbl.find_previous(["h2", "div"])
        if prev and any(w in prev.get_text() for w in ("Player", "Spieler", "player")):
            player_table = tbl
            break
    if player_table is None:
        player_table = tables[0]

    rows = player_table.find_all("tr", class_=["odd", "even"])
    if not rows:
        return None, None, None

    row = rows[0]

    # Market value
    value_cell = row.select_one("td.rechts.hauptlink")
    eur_m = _parse_value_eur(value_cell.get_text(strip=True)) if value_cell else None

    # Age — 3rd <td class="zentriert"> (index 2)
    age = None
    zentriert = row.find_all("td", class_="zentriert")
    if len(zentriert) >= 3:
        try:
            age = int(zentriert[2].get_text(strip=True))
        except (ValueError, TypeError):
            pass

    # Profile URL — from <td class="hauptlink"> anchor
    profile_url = None
    hl_cell = row.find("td", class_="hauptlink")
    if hl_cell:
        a = hl_cell.find("a", href=True)
        if a:
            profile_url = a["href"]  # e.g. "/fermin-lopez/profil/spieler/636703"

    return eur_m, age, profile_url


# ─── Phase 2: profile page ────────────────────────────────────────────────────

def _scrape_profile(profile_url):
    """Return (contract_expires, nationality, tm_position, photo_url) from player profile page."""
    try:
        with _TM_SEMAPHORE:
            time.sleep(0.35)
            sess = _get_session()
            resp = sess.get(TM_BASE + profile_url, timeout=10)
        if resp.status_code != 200:
            return None, None, None, None
        return _parse_profile_page(BeautifulSoup(resp.text, "html.parser"))
    except Exception:
        return None, None, None, None


def _parse_profile_page(soup):
    contract_expires = None
    nationality      = None
    tm_position      = None
    photo_url        = None

    # Player photo — prefer og:image (most reliable, doesn't depend on CDN path format)
    og = soup.find("meta", property="og:image")
    if og and og.get("content"):
        photo_url = og["content"]

    # Contract expiry
    for span in soup.find_all("span", class_="data-header__label"):
        if "Contract expires" in span.get_text():
            content = span.find("span", class_="data-header__content")
            if content:
                contract_expires = content.get_text(strip=True)
            break

    # Nationality and position from the info list items
    for li in soup.select(".data-header__items li, li.data-header__detail-position"):
        text = li.get_text(strip=True)
        if "Citizenship:" in text:
            nationality = text.split("Citizenship:")[-1].strip()
        if "Position:" in text:
            tm_position = text.split("Position:")[-1].strip()

    return contract_expires, nationality, tm_position, photo_url


# ─── Public API ───────────────────────────────────────────────────────────────

def bulk_get_values(player_names):
    """
    Phase 1 for a list of names.
    Returns {name: {"value_m", "age", "profile_url", ...}}
    """
    cache = _load_cache()
    result = {}
    to_scrape = []

    for name in player_names:
        key = name.lower().strip()
        if key in cache:
            result[name] = _migrate_entry(cache[key])
        else:
            to_scrape.append(name)

    def _fetch_one(name):
        eur_m, age, profile_url = _scrape_search(name)
        gbp_m = round(eur_m * EUR_TO_GBP, 1) if eur_m is not None else None
        return name, _migrate_entry({"value_m": gbp_m, "age": age, "profile_url": profile_url})

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(_fetch_one, name): name for name in to_scrape}
        for future in as_completed(futures):
            try:
                name, entry = future.result()
                cache[name.lower().strip()] = entry
                result[name] = entry
            except Exception:
                pass

    _save_cache(cache)
    return result


# ─── Phase 3: injuries page ───────────────────────────────────────────────────

def _injuries_url(profile_url):
    """Convert profile URL to injuries URL by swapping 'profil' → 'verletzungen'."""
    return profile_url.replace("/profil/", "/verletzungen/") if profile_url else None


def _parse_days(text):
    """Parse TM duration string like '7 days', '3 months' → int days."""
    text = text.strip().lower()
    m = re.search(r"(\d+)\s*(day|week|month)", text)
    if not m:
        return 0
    n, unit = int(m.group(1)), m.group(2)
    if unit == "week":  return n * 7
    if unit == "month": return n * 30
    return n


def _parse_injuries_page(soup):
    """
    Returns list of dicts: {season, injury_type, days_out, games_missed}
    Only records from the last 2 seasons are returned.
    """
    table = soup.find("table", class_="items")
    if not table:
        return []

    # Current and previous TM season strings e.g. "25/26", "24/25"
    now = datetime.utcnow()
    season_start = now.year if now.month >= 6 else now.year - 1
    recent_seasons = {
        f"{str(season_start)[2:]}/{str(season_start+1)[2:]}",
        f"{str(season_start-1)[2:]}/{str(season_start)[2:]}",
    }

    records = []
    for row in table.find_all("tr", class_=["odd", "even"]):
        cols = [td.get_text(strip=True) for td in row.find_all("td")]
        if len(cols) < 6:
            continue
        season, inj_type, _, _, duration, games = cols[:6]
        if season not in recent_seasons:
            continue
        days = _parse_days(duration)
        try:
            games_missed = int(games)
        except (ValueError, TypeError):
            games_missed = 0
        records.append({
            "season":       season,
            "injury_type":  inj_type,
            "days_out":     days,
            "games_missed": games_missed,
        })
    return records


def _summarise_injuries(records, current_season_str):
    """Compute summary stats and risk label from a list of injury records."""
    if not records:
        return {
            "count_2y":        0,
            "days_2y":         0,
            "count_current":   0,
            "days_current":    0,
            "longest_spell":   0,
            "risk_label":      "Low",
            "injury_factor":   1.0,
        }

    count_2y      = len(records)
    days_2y       = sum(r["days_out"] for r in records)
    current       = [r for r in records if r["season"] == current_season_str]
    count_current = len(current)
    days_current  = sum(r["days_out"] for r in current)
    longest_spell = max(r["days_out"] for r in records) if records else 0

    # Risk label
    if days_2y >= 180 or longest_spell >= 120:
        risk_label = "Very High"
    elif days_2y >= 90 or count_2y >= 5:
        risk_label = "High"
    elif days_2y >= 45 or count_2y >= 3:
        risk_label = "Moderate"
    else:
        risk_label = "Low"

    # Fit score multiplier — penalise injury-prone players
    if days_2y >= 180 or longest_spell >= 120:
        factor = 0.75
    elif days_2y >= 90 or count_2y >= 5:
        factor = 0.83
    elif days_2y >= 45 or count_2y >= 3:
        factor = 0.91
    elif days_2y >= 20 or count_2y >= 2:
        factor = 0.96
    else:
        factor = 1.0

    return {
        "count_2y":      count_2y,
        "days_2y":       days_2y,
        "count_current": count_current,
        "days_current":  days_current,
        "longest_spell": longest_spell,
        "risk_label":    risk_label,
        "injury_factor": factor,
    }


def _scrape_injuries(profile_url):
    """Scrape TM injuries page and return (records, summary)."""
    url = _injuries_url(profile_url)
    if not url:
        return [], None
    try:
        with _TM_SEMAPHORE:
            time.sleep(0.35)
            sess = _get_session()
            resp = sess.get(TM_BASE + url, timeout=10)
        if resp.status_code != 200:
            return [], None
        records = _parse_injuries_page(BeautifulSoup(resp.text, "html.parser"))

        now = datetime.utcnow()
        sy  = now.year if now.month >= 6 else now.year - 1
        current_season_str = f"{str(sy)[2:]}/{str(sy+1)[2:]}"
        summary = _summarise_injuries(records, current_season_str)
        return records, summary
    except Exception:
        return [], None


def bulk_get_injuries(player_names):
    """
    Phase 3: scrape injury history for final recommendations.
    Only scrapes players whose injuries haven't been cached yet.
    Returns {name: injury_summary_dict}
    """
    cache = _load_cache()
    result = {}
    to_scrape = []

    for name in player_names:
        key   = name.lower().strip()
        entry = _migrate_entry(cache.get(key, {}))
        if not entry.get("injuries_scraped") and entry.get("profile_url"):
            to_scrape.append((name, key, entry))
        else:
            result[name] = entry.get("injury_summary") or {
                "count_2y": 0, "days_2y": 0, "count_current": 0,
                "days_current": 0, "longest_spell": 0,
                "risk_label": "Unknown", "injury_factor": 1.0,
            }

    def _fetch_injuries(name, key, entry):
        records, summary = _scrape_injuries(entry["profile_url"])
        entry["injuries"]         = records
        entry["injury_summary"]   = summary
        entry["injuries_scraped"] = True
        return name, key, entry

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(_fetch_injuries, n, k, e): n for n, k, e in to_scrape}
        for future in as_completed(futures):
            try:
                name, key, entry = future.result()
                cache[key] = entry
                result[name] = entry.get("injury_summary") or {
                    "count_2y": 0, "days_2y": 0, "count_current": 0,
                    "days_current": 0, "longest_spell": 0,
                    "risk_label": "Unknown", "injury_factor": 1.0,
                }
            except Exception:
                pass

    _save_cache(cache)
    return result


def bulk_get_profiles(player_names):
    """
    Phase 2: scrape profile pages for contract + nationality.
    Only hits TM for players whose profile hasn't been scraped yet.
    Mutates and returns the cache entries for the given names.
    Returns {name: {"contract_expires", "nationality", "contract_urgency", ...}}
    """
    cache = _load_cache()
    result = {}
    to_scrape = []

    for name in player_names:
        key   = name.lower().strip()
        entry = _migrate_entry(cache.get(key, {}))
        if not entry.get("profile_scraped") and entry.get("profile_url"):
            to_scrape.append((name, key, entry))
        else:
            entry["contract_urgency"] = contract_urgency(entry.get("contract_expires"))
            result[name] = entry
            cache[key] = entry

    def _fetch_profile(name, key, entry):
        contract_expires, nationality, tm_position, photo_url = _scrape_profile(entry["profile_url"])
        entry["contract_expires"] = contract_expires
        entry["nationality"]      = nationality
        entry["tm_position"]      = tm_position
        entry["photo_url"]        = photo_url
        entry["profile_scraped"]  = True
        entry["contract_urgency"] = contract_urgency(contract_expires)
        return name, key, entry

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(_fetch_profile, n, k, e): n for n, k, e in to_scrape}
        for future in as_completed(futures):
            try:
                name, key, entry = future.result()
                cache[key] = entry
                result[name] = entry
            except Exception:
                pass

    _save_cache(cache)
    return result
