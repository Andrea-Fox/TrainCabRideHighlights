#!/usr/bin/env python3
"""
route_stations.py — find all intermediate stations on a train route

Given an origin and destination station, queries OpenStreetMap (Overpass API)
to find the railway route relation and returns the ordered list of stops.

Handles the case where the ride is only a SUBSET of a longer line: each
candidate route is trimmed to the origin->destination segment, and the segment
whose estimated travel time best matches the video duration is selected.

Output is saved as a JSON file that the rest of the pipeline can load.

Usage
-----
    python route_stations.py --origin "London Paddington" --destination "Bristol Temple Meads"
    python route_stations.py --origin "Milano Centrale" --destination "Roma Termini"
    python route_stations.py            # interactive: asks for origin and destination
"""

import argparse
import json
import math
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

# ── Constants ────────────────────────────────────────────────────────────────

OVERPASS_URLS = [
    'https://overpass.kumi.systems/api/interpreter',
    'https://overpass.osm.ch/api/interpreter',            # Swiss instance
    'https://overpass-api.de/api/interpreter',
    'https://maps.mail.ru/osm/tools/overpass/api/interpreter',
]
NOMINATIM_URL = 'https://nominatim.openstreetmap.org/search'
USER_AGENT    = 'TrainCabHighlights/1.0 (route_stations; contact=github.com/Andrea-Fox)'

BASE_DIR = Path.home() / 'train_highlights_data'

# OSM member roles that indicate a stopping point (not just a track segment)
STOP_ROLES = {'stop', 'stop_entry_only', 'stop_exit_only'}

# Typical average speed for regional trains including stops, in km/h.
# Used only to convert segment distance -> estimated travel time when no
# OSM duration tag is available for the sub-segment.
DEFAULT_AVG_SPEED_KMH = 60.0


# ── Video duration ───────────────────────────────────────────────────────────

def get_video_duration(video_path: str) -> Optional[float]:
    """
    Return the duration of a video file in seconds using ffprobe.
    Returns None if ffprobe is unavailable or the file cannot be read.
    """
    try:
        result = subprocess.run(
            [
                'ffprobe', '-v', 'error',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                video_path,
            ],
            capture_output=True, text=True, timeout=15,
        )
        return float(result.stdout.strip())
    except Exception:
        return None


# ── Overpass helpers ─────────────────────────────────────────────────────────

def _overpass(query: str, retries: int = 2) -> dict:
    """
    Execute an Overpass QL query and return parsed JSON.

    Rotates through the mirrors in OVERPASS_URLS: each mirror is tried up to
    *retries* times before moving to the next. This is important because the
    main instance (overpass-api.de) frequently returns 504 Gateway Timeout
    under load, while mirrors like kumi.systems or the Swiss instance often
    succeed on the same query.
    """
    last_err: Optional[Exception] = None
    for url in OVERPASS_URLS:
        host = url.split('/')[2]
        for attempt in range(1, retries + 1):
            try:
                data = urllib.parse.urlencode({'data': query}).encode()
                req  = urllib.request.Request(
                    url, data=data, headers={'User-Agent': USER_AGENT}
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    return json.loads(resp.read())
            except Exception as e:
                last_err = e
                print(f'  Overpass [{host}] attempt {attempt}/{retries} failed: {e}')
        print(f'  Mirror [{host}] exhausted — trying next mirror …')
    # All mirrors failed
    raise last_err if last_err else RuntimeError('Overpass query failed (no mirrors)')


def _geocode(name: str, country_code: Optional[str] = None) -> Optional[tuple[float, float]]:
    """Return (lat, lon) for a place name via Nominatim, or None on failure."""
    params: dict = {'q': name, 'format': 'json', 'limit': 1}
    if country_code:
        params['countrycodes'] = country_code.lower()
    url = NOMINATIM_URL + '?' + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            results = json.loads(r.read())
            if results:
                return float(results[0]['lat']), float(results[0]['lon'])
    except Exception as e:
        print(f'  Nominatim lookup for "{name}" failed: {e}')
    return None


def _find_routes_through_both(origin: str, dest: str,
                              country_code: Optional[str] = None) -> list[dict]:
    """
    Find railway route relations that physically stop at both origin and dest.

    Strategy:
      1. Nominatim: geocode both station names to lat/lon.
      2. Overpass: find railway stop nodes within radius of each coordinate.
      3. Overpass: find route relations that contain a node from BOTH sets.
      4. If no results, fall back to a wider bbox query filtered by route name.
      5. Last resort: global name-based search.
    """
    def esc(s: str) -> str:
        return re.sub(r'([.+*?^${}()|[\]\\])', r'\\\1', s)

    print('    Geocoding stations via Nominatim …')
    origin_ll = _geocode(origin, country_code)
    dest_ll   = _geocode(dest,   country_code)

    # ── Strategy 1: node-intersection (precise) ───────────────────────────
    if origin_ll and dest_ll:
        olat, olon = origin_ll
        dlat, dlon = dest_ll
        radius = 800  # metres — large enough for nearby platforms/entrances
        query = f"""[out:json][timeout:60];
(
  node(around:{radius},{olat},{olon})["railway"~"station|halt|stop"];
  node(around:{radius},{olat},{olon})["public_transport"="stop_position"];
)->.a;
(
  node(around:{radius},{dlat},{dlon})["railway"~"station|halt|stop"];
  node(around:{radius},{dlat},{dlon})["public_transport"="stop_position"];
)->.b;
rel(bn.a)["type"="route"]["route"~"^(train|railway|rail|light_rail)$"]->.ra;
rel(bn.b)["type"="route"]["route"~"^(train|railway|rail|light_rail)$"]->.rb;
rel.ra.rb;
out body;
"""
        try:
            result = _overpass(query)
            matched = result.get('elements', [])
            if matched:
                print(f'    Node-intersection found {len(matched)} route(s) '
                      f'stopping at BOTH endpoints.')
                for r in matched:
                    r['_found_by'] = 'node-intersection'
                return matched
            print('    Node-intersection query found 0 routes — trying bbox fallback …')
        except Exception as e:
            print(f'  Node-intersection query failed: {e} — trying bbox fallback …')

    # ── Strategy 2: bbox + route-name filter (broader fallback) ───────────
    if origin_ll and dest_ll:
        pad     = 0.5
        min_lat = min(origin_ll[0], dest_ll[0]) - pad
        max_lat = max(origin_ll[0], dest_ll[0]) + pad
        min_lon = min(origin_ll[1], dest_ll[1]) - pad
        max_lon = max(origin_ll[1], dest_ll[1]) + pad
        bbox    = f'{min_lat:.4f},{min_lon:.4f},{max_lat:.4f},{max_lon:.4f}'
        print(f'    Bbox fallback ({bbox}) …')
        try:
            result = _overpass(f"""[out:json][timeout:60];
rel({bbox})["type"="route"]["route"~"^(train|railway|rail|light_rail)$"];
out body;
""")
            all_routes = result.get('elements', [])
        except Exception as e:
            print(f'  Bbox query failed: {e}')
            all_routes = []

        # Filter by route name tag (the only field reliably populated in out body)
        origin_pat = re.compile(re.escape(origin), re.IGNORECASE)
        dest_pat   = re.compile(re.escape(dest),   re.IGNORECASE)
        matched = [r for r in all_routes
                   if origin_pat.search(r.get('tags', {}).get('name', ''))
                   and dest_pat.search(r.get('tags', {}).get('name', ''))]
        if matched:
            print(f'    Bbox name-filter matched {len(matched)} route(s).')
            for r in matched:
                r['_found_by'] = 'bbox-name'
            return matched

        # Last resort within bbox: return all routes and let selection decide
        if all_routes:
            print(f'  No routes matched by name in bbox — '
                  f'passing all {len(all_routes)} for segment disambiguation.')
            for r in all_routes:
                r['_found_by'] = 'bbox-all'
            return all_routes

    # ── Strategy 3: global name-based search (no coordinates) ─────────────
    print('  Falling back to global name-based Overpass search …')
    query = f"""[out:json][timeout:90];
(
  node["name"~"{esc(origin)}",i]["railway"~"station|halt|stop"];
  node["name"~"{esc(origin)}",i]["public_transport"="stop_position"];
)->.a;
(
  node["name"~"{esc(dest)}",i]["railway"~"station|halt|stop"];
  node["name"~"{esc(dest)}",i]["public_transport"="stop_position"];
)->.b;
rel(bn.a)["type"="route"]["route"~"^(train|railway|rail|light_rail)$"]->.ra;
rel(bn.b)["type"="route"]["route"~"^(train|railway|rail|light_rail)$"]->.rb;
rel.ra.rb;
out body;
"""
    try:
        result = _overpass(query)
        elements = result.get('elements', [])
        print(f'    Global name search found {len(elements)} route(s) '
              f'stopping at both endpoints.')
        for r in elements:
            r['_found_by'] = 'global-name'
        return elements
    except Exception as e:
        print(f'  Global name search failed: {e}')
        return []


def _get_route_stops(route_id: int) -> list[dict]:
    """
    Fetch a route relation by ID and return the ordered list of stops.

    Each stop is a dict with keys: name, lat, lon.

    Uses a single lightweight query: fetch the relation, recurse down to its
    node members, and return both the relation (for member order) and the
    stop nodes (with coordinates) together. Asking only for nodes — rather than
    `out body` on the whole relation, which for a long S-Bahn line includes
    hundreds of way segments — keeps the payload small and avoids timeouts.
    """
    # Single query: relation members (for ordering) + node geometry in one go.
    # `rel(...); out body;` gives the ordered member list; `node(r);out body;`
    # (recurse into the relation's node members) gives their names/coords.
    try:
        result = _overpass(
            f'[out:json][timeout:90];'
            f'rel({route_id});'
            f'out body;'
            f'node(r);'
            f'out body;'
        )
    except Exception as e:
        print(f'  Could not fetch relation {route_id}: {e}')
        return []

    elements = result.get('elements', [])
    relation = next((e for e in elements if e['type'] == 'relation'), None)
    if not relation:
        return []

    # Build id -> node lookup from the recursed node results (same response)
    id_to_node: dict[int, dict] = {}
    for elem in elements:
        if elem.get('type') != 'node':
            continue
        name = elem.get('tags', {}).get('name')
        if name:
            id_to_node[elem['id']] = {
                'name': name,
                'lat' : elem.get('lat'),
                'lon' : elem.get('lon'),
            }

    # Collect stop node IDs in route order (deduplicate consecutive same IDs)
    stop_member_ids: list[int] = []
    seen_consecutive: Optional[int] = None
    for m in relation.get('members', []):
        if m['type'] != 'node':
            continue
        role = m.get('role', '')
        if role not in STOP_ROLES:
            continue
        nid = m['ref']
        if nid != seen_consecutive:
            stop_member_ids.append(nid)
            seen_consecutive = nid

    if not stop_member_ids:
        return []

    # Rebuild ordered list, dropping unnamed nodes, deduplicating consecutive
    stops: list[dict] = []
    for nid in stop_member_ids:
        node = id_to_node.get(nid)
        if node and (not stops or stops[-1]['name'] != node['name']):
            stops.append(node)

    return stops


def _parse_osm_duration(tag: str) -> Optional[float]:
    """
    Parse an OSM ``duration`` tag to seconds.
    Accepted formats: "HH:MM", "HH:MM:SS", plain integer minutes, "PTxHyM".
    Returns None if the tag cannot be parsed.
    """
    tag = tag.strip()
    # ISO 8601 duration: PT1H30M, PT90M, PT2H, etc.
    iso = re.fullmatch(
        r'PT(?:([0-9]+)H)?(?:([0-9]+)M)?(?:([0-9]+)S)?', tag, re.IGNORECASE
    )
    if iso and (iso.group(1) or iso.group(2) or iso.group(3)):
        h = int(iso.group(1) or 0)
        m = int(iso.group(2) or 0)
        s = int(iso.group(3) or 0)
        return h * 3600 + m * 60 + s
    # HH:MM or HH:MM:SS
    hms = re.fullmatch(r'([0-9]+):([0-9]{2})(?::([0-9]{2}))?', tag)
    if hms:
        h = int(hms.group(1))
        m = int(hms.group(2))
        s = int(hms.group(3) or 0)
        return h * 3600 + m * 60 + s
    # Plain integer (minutes)
    if re.fullmatch(r'[0-9]+', tag):
        return int(tag) * 60
    return None


# ── Distance / travel-time estimation ────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometres."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (math.sin(dp / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def _segment_distance_km(stations: list[dict]) -> Optional[float]:
    """
    Cumulative great-circle distance along a list of stations (dicts with
    lat/lon). Returns None if fewer than 2 stations have coordinates.

    Great-circle underestimates real rail distance (which curves), so a
    correction factor is applied.
    """
    pts = [(s['lat'], s['lon']) for s in stations
           if isinstance(s, dict) and s.get('lat') is not None
           and s.get('lon') is not None]
    if len(pts) < 2:
        return None
    total = sum(
        _haversine_km(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        for i in range(len(pts) - 1)
    )
    # Rail lines are rarely straight; empirically ~1.2-1.3x the crow-flies
    # distance. Apply a modest correction so time estimates aren't biased low.
    return total * 1.25


def _estimate_segment_seconds(stations: list[dict]) -> Optional[float]:
    """
    Estimate travel time in seconds for a trimmed station segment, based on
    cumulative distance and a default average speed (incl. station dwell).
    Returns None if distance cannot be computed.
    """
    dist = _segment_distance_km(stations)
    if dist is None:
        return None
    hours = dist / DEFAULT_AVG_SPEED_KMH
    # Add ~45s dwell per intermediate stop to better match real ride time
    dwell = max(0, len(stations) - 2) * 45
    return hours * 3600 + dwell


# ── Route selection ──────────────────────────────────────────────────────────

def _pick_best_route_by_segment(
    routes: list[dict],
    origin: str,
    dest: str,
    video_duration_sec: float,
    origin_ll: Optional[tuple[float, float]] = None,
    dest_ll: Optional[tuple[float, float]] = None,
) -> Optional[dict]:
    """
    For each candidate route: fetch its stops, trim to the origin->dest segment,
    estimate that segment's travel time, and pick the route whose trimmed
    segment best matches the video duration.

    This correctly handles rides that are only a portion of a longer line:
    a 25-min Biel->Delle video will match the Biel->Delle *segment* of a longer
    route, even though the full route might be 55 min.

    When origin_ll/dest_ll are provided, endpoints are matched within each
    route by physical proximity rather than name string — this avoids picking
    the wrong occurrence on long relations with duplicate/similar station
    names or branch points.

    Returns the best route dict (with a '_precomputed_segment' key holding the
    trimmed segment so the caller can reuse it), or None if no candidate yields
    a usable, sufficiently-close segment.
    """
    best_route   = None
    best_frac    = float('inf')
    best_segment = None

    for r in routes:
        name = r.get('tags', {}).get('name', f'id={r["id"]}')

        stops = _get_route_stops(r['id'])
        if not stops:
            print(f'    · {name}: skipped (could not fetch stops / no named stops)')
            continue

        # Both endpoints must actually appear in this route's stop list,
        # otherwise it's not the right line for this ride. Prefer proximity
        # matching when coordinates are available.
        oi = _closest_index(stops, origin_ll, origin)
        di = _closest_index(stops, dest_ll, dest)
        if oi == -1 or di == -1:
            missing = []
            if oi == -1:
                missing.append(f'origin "{origin}"')
            if di == -1:
                missing.append(f'dest "{dest}"')
            print(f'    · {name}: skipped ({len(stops)} stops, '
                  f'but {" and ".join(missing)} not on this line)')
            continue

        segment = _trim_to_endpoints(stops, origin, dest, origin_ll, dest_ll)
        if len(segment) < 2:
            print(f'    · {name}: skipped (segment too short after trim)')
            continue

        est = _estimate_segment_seconds(segment)
        if est is None:
            print(f'    · {name}: skipped (segment {len(segment)} stops '
                  f'but no coordinates to estimate time)')
            continue

        frac = abs(est - video_duration_sec) / max(video_duration_sec, 1)
        print(f'    · {name}: segment {len(segment)} stops, '
              f'~{est/60:.0f} min vs video {video_duration_sec/60:.0f} min '
              f'(diff {frac*100:.0f}%)')

        if frac < best_frac:
            best_frac, best_route, best_segment = frac, r, segment

    # Only trust the segment match if it's reasonably close (< 50%).
    if best_route is not None and best_frac < 0.5:
        name = best_route.get('tags', {}).get('name', f'id={best_route["id"]}')
        print(f'  Selected by SEGMENT travel-time match: {name} '
              f'(diff {best_frac*100:.0f}%)')
        best_route['_precomputed_segment'] = best_segment
        return best_route

    return None


def _pick_best_route(
    routes: list[dict],
    origin: str,
    dest: str,
    video_duration_sec: Optional[float] = None,
) -> dict:
    """
    Among several candidate routes choose the one most likely to represent the
    journey shown in the video (fallback when segment matching is unavailable).

    Selection priority:
      1. If video_duration_sec is given and routes carry an OSM `duration` tag,
         pick the route whose whole-line travel time is closest.
      2. Fall back to: name/ref tag match > most stops heuristic.
    """
    if len(routes) == 1:
        return routes[0]

    # ── Step 1: whole-line duration tag match ───────────────────────────────
    if video_duration_sec is not None:
        osm_times: dict[int, float] = {}
        for r in routes:
            raw = r.get('tags', {}).get('duration', '')
            if raw:
                parsed = _parse_osm_duration(raw)
                if parsed:
                    osm_times[r['id']] = parsed

        if osm_times:
            def time_diff(r: dict) -> float:
                t = osm_times.get(r['id'])
                if t is None:
                    return float('inf')
                return abs(t - video_duration_sec) / max(video_duration_sec, 1)

            best = min(routes, key=time_diff)
            best_diff = time_diff(best)

            if best_diff < 0.4:
                best_name = best.get('tags', {}).get('name', f'id={best["id"]}')
                best_min  = osm_times.get(best['id'], 0) / 60
                vid_min   = video_duration_sec / 60
                print(
                    f'  Selected by whole-line travel-time match: {best_name}'
                    f'  (route ≈ {best_min:.0f} min, video = {vid_min:.0f} min)'
                )
                return best
            else:
                print(
                    f'  Whole-line travel-time match inconclusive '
                    f'(best diff = {best_diff*100:.0f}%); falling back to heuristic.'
                )

    # ── Step 2: heuristic fallback ──────────────────────────────────────────
    def heuristic_score(r: dict) -> int:
        members    = r.get('members', [])
        stop_count = sum(1 for m in members if m.get('role', '') in STOP_ROLES)
        tags       = r.get('tags', {})
        name_hit   = int(
            origin.lower()[:4] in (tags.get('name', '') + tags.get('ref', '')).lower()
            or dest.lower()[:4] in (tags.get('name', '') + tags.get('ref', '')).lower()
        )
        return stop_count + 100 * name_hit

    return max(routes, key=heuristic_score)


# ── Trim to the requested segment ────────────────────────────────────────────

def _closest_index(
    stations: list,
    target_ll: Optional[tuple[float, float]],
    target_name: str,
    max_km: float = 3.0,
) -> int:
    """
    Return the index of the station in *stations* that best matches the
    target endpoint — preferring physical proximity (via target_ll) over
    name matching, since a long route relation can contain duplicate/similar
    station names or branch points that confuse pure substring matching.

    Falls back to _fuzzy_index (name-based) if no coordinates are available,
    none of the stations have coordinates, or the closest station is farther
    than *max_km* away (meaning the route likely doesn't actually pass
    through the requested station).
    """
    if target_ll is not None:
        lat, lon = target_ll
        best_idx  = -1
        best_dist = float('inf')
        for i, s in enumerate(stations):
            if not isinstance(s, dict) or s.get('lat') is None or s.get('lon') is None:
                continue
            d = _haversine_km(lat, lon, s['lat'], s['lon'])
            if d < best_dist:
                best_dist, best_idx = d, i
        if best_idx != -1 and best_dist < max_km:
            return best_idx

    # Fallback: name-based fuzzy match
    return _fuzzy_index(stations, target_name)


def _fuzzy_index(stations: list, target: str) -> int:
    """
    Return index of first station whose name fuzzy-matches *target*, or -1.
    Accepts a list of str or list of dicts with a 'name' key.
    """
    def name_of(s) -> str:
        return s['name'] if isinstance(s, dict) else s

    target_low = target.strip().lower()
    # Exact match
    for i, s in enumerate(stations):
        if name_of(s).lower() == target_low:
            return i
    # Substring match
    for i, s in enumerate(stations):
        n = name_of(s).lower()
        if target_low in n or n in target_low:
            return i
    # Match on first significant word
    parts = target_low.split()
    if parts:
        first_word = parts[0]
        for i, s in enumerate(stations):
            if first_word in name_of(s).lower().split():
                return i
    return -1


def _trim_to_endpoints(
    stations: list, origin: str, dest: str,
    origin_ll: Optional[tuple[float, float]] = None,
    dest_ll: Optional[tuple[float, float]] = None,
) -> list:
    """
    Trim the full-line station list to just the segment between origin and dest.
    Works with both list[str] and list[dict] (with a 'name' key).
    Handles both travel directions.

    When origin_ll/dest_ll (geocoded coordinates) are provided, endpoints are
    matched by physical proximity rather than name string — this avoids
    picking the wrong occurrence when a long route relation has duplicate or
    similar-looking station names.
    """
    orig_idx = _closest_index(stations, origin_ll, origin)
    dest_idx = _closest_index(stations, dest_ll, dest)

    if orig_idx == -1 and dest_idx == -1:
        return stations  # can't trim

    if orig_idx == -1:
        orig_idx = 0
    if dest_idx == -1:
        dest_idx = len(stations) - 1

    if orig_idx <= dest_idx:
        return stations[orig_idx : dest_idx + 1]
    else:
        return list(reversed(stations[dest_idx : orig_idx + 1]))


# ── Main entry point ──────────────────────────────────────────────────────────

def find_stations(
    origin: str,
    destination: str,
    video_duration_sec: Optional[float] = None,
    country_code: Optional[str] = None,
) -> list[dict]:
    """
    Return the ordered list of all stations on the railway line from
    *origin* to *destination* (both endpoints included).

    When *video_duration_sec* is provided and multiple OSM route candidates
    are found, each candidate is trimmed to the origin->destination segment and
    the segment whose estimated travel time best matches the video duration is
    chosen. This correctly handles rides that cover only part of a longer line.

    Parameters
    ----------
    origin, destination:
        Station names (free-text; fuzzy-matched against OSM).
    video_duration_sec:
        Duration of the source video in seconds.
    country_code:
        ISO 3166-1 alpha-2 country code (e.g. 'CZ', 'DE'), scopes geocoding.

    Returns
    -------
    list[dict]
        Ordered station dicts with keys name/lat/lon (endpoints included).
    """
    print(f'\n  Route lookup: {origin}  →  {destination}')
    if country_code:
        print(f'  Country scope: {country_code.upper()}')
    if video_duration_sec is not None:
        print(f'  Video duration: {video_duration_sec/60:.1f} min '
              f'(used to disambiguate routes)')
    print('  Querying OpenStreetMap Overpass API …')

    routes = _find_routes_through_both(origin, destination, country_code=country_code)

    if not routes:
        print('  No OSM route relations found — route lookup failed.')
        return []

    print(f'  Found {len(routes)} candidate route(s) in OSM:')
    for r in routes:
        tags = r.get('tags', {})
        name = tags.get('name', '(unnamed)')
        ref  = tags.get('ref', '')
        dur  = tags.get('duration', '')
        found_by = r.get('_found_by', '?')
        n_stops = sum(1 for m in r.get('members', []) if m.get('role', '') in STOP_ROLES)
        parsed_dur = _parse_osm_duration(dur) if dur else None
        dur_str = f', ~{parsed_dur/60:.0f} min' if parsed_dur else ''
        print(f'    • {name}' + (f' [{ref}]' if ref else '')
              + f'  ({n_stops} stops{dur_str}, id={r["id"]}, via {found_by})')

    # Geocode both endpoints ONCE here — reused for proximity-based endpoint
    # matching everywhere below, so a long/branching route relation can't
    # accidentally pick the wrong occurrence of a duplicate/similar station name.
    origin_ll = _geocode(origin, country_code)
    dest_ll   = _geocode(destination, country_code)
    if origin_ll is None or dest_ll is None:
        print('  Warning: could not geocode one or both endpoints — '
              'falling back to name-based station matching (less robust).')

    # ── Route selection ──────────────────────────────────────────────────────
    # When we know the video duration, evaluate each candidate by the travel
    # time of its TRIMMED segment (origin→dest), not the whole line. This
    # handles cases where the ride is only a subset of a longer route.
    best = None
    if video_duration_sec is not None and len(routes) > 1:
        print('  Evaluating candidates by trimmed-segment travel time …')
        best = _pick_best_route_by_segment(
            routes, origin, destination, video_duration_sec,
            origin_ll=origin_ll, dest_ll=dest_ll,
        )
    if best is None:
        best = _pick_best_route(routes, origin, destination, video_duration_sec)

    best_name = best.get('tags', {}).get('name', f'id={best["id"]}')
    print(f'\n  Using route: {best_name}  (id={best["id"]})')

    # Reuse the segment computed during selection, if available
    if best.get('_precomputed_segment'):
        return best['_precomputed_segment']

    print('  Fetching stop sequence …')
    stop_dicts = _get_route_stops(best['id'])
    if not stop_dicts:
        print('  Could not extract stops from OSM — route lookup failed.')
        return []

    return _trim_to_endpoints(stop_dicts, origin, destination, origin_ll, dest_ll)


# ── Interactive confirmation ──────────────────────────────────────────────────

def _station_name(s) -> str:
    """Accept either a plain string or a dict with a 'name' key."""
    return s['name'] if isinstance(s, dict) else s


def confirm_station_list(stations: list, origin: str, dest: str) -> list:
    """Print the found stations and ask the user to accept, reject, or edit."""
    print(f'\n{"─" * 60}')
    print(f'  Stations found: {len(stations)}')
    print(f'{"─" * 60}')
    for i, s in enumerate(stations):
        name = _station_name(s)
        tag  = '  <- origin' if i == 0 else ('  <- destination' if i == len(stations) - 1 else '')
        coord = ''
        if isinstance(s, dict) and s.get('lat'):
            coord = f'  ({s["lat"]:.4f}, {s["lon"]:.4f})'
        print(f'  {i+1:3d}.  {name}{coord}{tag}')
    print(f'{"─" * 60}')

    answer = input('\n  Accept this list? [y / n / edit]: ').strip().lower()

    if answer == 'y':
        return stations

    if answer == 'edit':
        print('  Enter one station name per line. Empty line when done.')
        new: list[str] = []
        while True:
            line = input('  > ').strip()
            if not line:
                break
            new.append(line)
        return new if new else stations

    print('  List rejected — returning empty list.')
    return []


# ── Save / load helpers ───────────────────────────────────────────────────────

def get_project_dir(origin: str, dest: str) -> Path:
    """
    Return (and create) the project folder for this route under BASE_DIR,
    using the same naming convention as main.py.
    e.g. ~/train_highlights_data/Milano_Centrale_to_Roma_Termini/
    """
    safe = lambda s: re.sub(r'[^\w\-]', '_', s).strip('_')
    folder = BASE_DIR / f'{safe(origin)}_to_{safe(dest)}'
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _uniform_schedule(station_dicts: list[dict]) -> list[dict]:
    """Fill scheduled_min with uniform spacing as a fallback."""
    n = len(station_dicts)
    for i, s in enumerate(station_dicts):
        if isinstance(s, dict):
            s.setdefault('scheduled_min', i / (n - 1) * 100 if n > 1 else 0)
    return station_dicts


def save_route(
    stations: list,
    origin: str,
    dest: str,
    project_dir: Optional[Path] = None,
    output_path: Optional[str] = None,
) -> str:
    """
    Save the station list as a JSON file and return the file path.

    ``stations`` may be either list[str] or list[dict] (with name/lat/lon).
    Both formats are preserved; the 'stations' key always holds the full objects.
    A parallel 'station_names' key holds a plain list[str] for convenience.

    Resolution order for the output location:
      1. ``output_path`` — explicit full path (overrides everything)
      2. ``project_dir`` / route.json — inside a given project folder
      3. ~/train_highlights_data/<origin>_to_<dest>/route.json  (default)
    """
    if output_path:
        dest_path = Path(output_path)
    else:
        if project_dir is None:
            project_dir = get_project_dir(origin, dest)
        dest_path = project_dir / 'route.json'

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Normalise: ensure every station is a dict
    station_dicts = [
        s if isinstance(s, dict) else {'name': s, 'lat': None, 'lon': None}
        for s in stations
    ]

    # Fill scheduled times with uniform spacing if not already present
    if not any(s.get('scheduled_min') is not None for s in station_dicts):
        station_dicts = _uniform_schedule(station_dicts)

    station_names = [s['name'] for s in station_dicts]

    payload = {
        'origin'        : origin,
        'destination'   : dest,
        'stations'      : station_dicts,   # full objects with lat/lon + scheduled_min
        'station_names' : station_names,   # plain list for quick access
        'count'         : len(station_dicts),
    }
    with open(dest_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    n_with_coords = sum(1 for s in station_dicts if s.get('lat') is not None)
    print(f'\n  Saved to: {dest_path}  '
          f'({n_with_coords}/{len(station_dicts)} stations have coordinates)')
    return str(dest_path)


def load_route(path: str) -> dict:
    """Load a previously saved route JSON file."""
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Find all stations on a train route between two endpoints.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--origin',      '-o', metavar='STATION',
                        help='Origin station name')
    parser.add_argument('--destination', '-d', metavar='STATION',
                        help='Destination station name')
    parser.add_argument('--project',     '-p', metavar='DIR',
                        help='Project directory (default: ~/train_highlights_data/<origin>_to_<dest>/)')
    parser.add_argument('--output',      '-O', metavar='FILE',
                        help='Explicit output JSON path (overrides --project)')
    parser.add_argument('--video',       '-v', metavar='FILE',
                        help='Video file path — duration used to disambiguate routes')
    parser.add_argument('--duration',          metavar='SECONDS', type=float,
                        help='Video duration in seconds (alternative to --video)')
    parser.add_argument('--country',           metavar='CC',
                        help='ISO country code to scope geocoding (e.g. CZ, DE)')
    parser.add_argument('--no-confirm',        action='store_true',
                        help='Skip interactive confirmation step')
    args = parser.parse_args()

    origin      = (args.origin      or input('  Origin station      : ')).strip()
    destination = (args.destination or input('  Destination station : ')).strip()

    video_duration_sec: Optional[float] = args.duration
    if video_duration_sec is None and args.video:
        video_duration_sec = get_video_duration(args.video)
        if video_duration_sec is None:
            print(f'  Warning: could not read duration from "{args.video}"')
        else:
            print(f'  Video duration: {video_duration_sec/60:.1f} min')

    stations = find_stations(
        origin, destination,
        video_duration_sec=video_duration_sec,
        country_code=args.country,
    )

    if not stations:
        print('\n  No stations found. Check the station names and try again.')
        return

    if not args.no_confirm:
        stations = confirm_station_list(stations, origin, destination)

    if stations:
        project_dir = Path(args.project) if args.project else None
        path = save_route(stations, origin, destination, project_dir, args.output)
        print(f'\n  Route: {_station_name(stations[0])}  →  {_station_name(stations[-1])}')
        print(f'  Total stops: {len(stations)}')
        print(f'  File: {path}')


if __name__ == '__main__':
    main()