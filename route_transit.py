#!/usr/bin/env python3
"""
route_transit.py — find the ordered station list for a route using a REAL
public-transport journey-planning API (Transitous, running MOTIS), instead of
inferring it from OpenStreetMap route relations or physical track topology.

Why this exists
---------------
route_stations.py's relation-based approach (_find_routes_through_both) works
well for branch lines but explodes on busy trunk corridors, where every
long-distance service touching both endpoints gets its own OSM relation
(hundreds of candidates for something like Praha -> Breclav). The physical-
track pathfinding approach in route_stations.py (find_stations_by_pathfinding)
avoids that but still has to disambiguate between geometrically plausible
paths using only duration as a heuristic.

This module sidesteps both problems by querying a REAL timetable-based
journey planner (Transitous, https://transitous.org, built on the open-source
MOTIS routing engine, using GTFS data). It returns actual scheduled services
with their real stopping patterns — no relation-counting, no track-graph
pathfinding, no distance/speed estimation. Disambiguation among several
plausible services (there's rarely more than a handful for a given
origin/destination/time window) is still done by matching video duration,
same principle as the other two approaches, but against real timetabled
travel times rather than an estimate.

API details (Transitous / MOTIS v6 plan endpoint)
--------------------------------------------------
- Free, no API key required. Usage policy: https://transitous.org/api/
  requires a descriptive User-Agent identifying the app, version, and a
  contact method — see USER_AGENT below. Not for high-volume/commercial use;
  fine for this project's low request volume.
- `via` parameter accepts STOP IDS ONLY (no coordinates), max 2 per query.
  For more than 2 waypoints, this module chains pairwise /plan queries leg by
  leg instead (same combinatorial duration-matching idea used in
  route_stations.find_stations_by_pathfinding, applied to real itineraries).
- `viaMinimumStay=0` allows the via stop to be passed through within the same
  trip (no forced transfer) — the correct setting for a station the train
  simply stops at along the way.

Response schema caveat
-----------------------
The exact field names inside each Itinerary/Leg object weren't fully visible
from the published OpenAPI spec at the time this was written (MOTIS/OTP-family
APIs commonly use startTime/endTime/legs/intermediateStops, so parsing here
targets those names with a few fallbacks). If parsing fails on live data,
_debug_dump_itinerary() prints the raw keys once so field names can be
corrected quickly — this is expected to need a small adjustment after the
first real run.

Usage
-----
    python route_transit.py --origin "Praha" --destination "Breclav" \\
        --duration 9000 --waypoint "Brno"
"""

import argparse
import datetime
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometres."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (math.sin(dp / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


# ── Constants ────────────────────────────────────────────────────────────────

MOTIS_BASE = 'https://api.transitous.org'
PLAN_PATH_VERSIONS = ['/api/v6/plan', '/api/v5/plan', '/api/v4/plan',
                      '/api/v3/plan', '/api/v2/plan', '/api/v1/plan']
TRIP_PATH_VERSIONS = ['/api/v6/trip', '/api/v5/trip', '/api/v4/trip',
                      '/api/v3/trip', '/api/v2/trip', '/api/v1/trip']
GEOCODE_PATH = '/api/v1/geocode'

# Required by the Transitous usage policy: app name, version, contact.
# https://transitous.org/api/
USER_AGENT = ('TrainCabRideHighlights/1.0 '
              '(+https://github.com/Andrea-Fox/TrainCabRideHighlights; '
              'contact=github.com/Andrea-Fox)')

MAX_VIA_PER_QUERY = 2   # hard API limit
DEFAULT_NUM_ITINERARIES = 8
REQUEST_TIMEOUT_SEC = 30
RETRIES = 2

# Candidate rail-only transit modes to try first (reduces bus/tram noise in
# results). If the API rejects this enum (422), we retry without any
# transitModes restriction rather than fail outright — exact enum values
# aren't confirmed from documentation alone.
RAIL_MODES_CANDIDATES = [
    'RAIL', 'HIGHSPEED_RAIL', 'LONG_DISTANCE', 'NIGHT_RAIL',
    'REGIONAL_FAST_RAIL', 'REGIONAL_RAIL',
]


# ── Low-level HTTP helper ────────────────────────────────────────────────────

def _motis_get(path: str, params: dict, retries: int = RETRIES) -> tuple[int, Optional[dict]]:
    """
    GET request against the MOTIS/Transitous API. Returns (status_code, json)
    — json is None if the response wasn't valid JSON or the request failed
    entirely after retries.
    """
    url = MOTIS_BASE + path + '?' + urllib.parse.urlencode(params, doseq=True)
    last_status = 0
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            last_status = e.code
            try:
                body = json.loads(e.read())
            except Exception:
                body = None
            print(f'    MOTIS [{path}] attempt {attempt}/{retries} '
                  f'HTTP {e.code}: {body if body else e.reason}')
            # 422/400 usually means a bad parameter (e.g. unsupported mode
            # enum) — not worth retrying identically.
            if e.code in (400, 422):
                return e.code, body
        except Exception as e:
            print(f'    MOTIS [{path}] attempt {attempt}/{retries} failed: {e}')
        if attempt < retries:
            time.sleep(2)
    return last_status, None


# ── Geocoding (MOTIS's own geocoder, not Nominatim) ─────────────────────────

def geocode_stop(name: str, country_code: Optional[str] = None) -> list[dict]:
    """
    Search for a stop by name via MOTIS's geocoder. Returns a list of
    candidate dicts with (at least) 'id' and 'name', plus lat/lon when
    available. Using MOTIS's own geocoder (rather than Nominatim) is
    important here: the returned 'id' is what the `via` parameter and
    fromPlace/toPlace stop-id form require — an address-level Nominatim
    coordinate would need re-matching to a stop anyway.
    """
    params: dict = {'text': name}
    if country_code:
        params['language'] = country_code.lower()  # best-effort; harmless if ignored

    status, data = _motis_get(GEOCODE_PATH, params)
    if data is None:
        return []

    # Response shape isn't fully confirmed — try common key names.
    candidates = data if isinstance(data, list) else data.get('results', data.get('features', []))
    if not isinstance(candidates, list):
        return []

    parsed = []
    for c in candidates:
        # Try a few plausible shapes: flat dict, or GeoJSON-like with properties/geometry
        if 'properties' in c:  # GeoJSON-ish
            props = c.get('properties', {})
            coords = c.get('geometry', {}).get('coordinates', [None, None])
            parsed.append({
                'id': props.get('id') or props.get('stopId') or c.get('id'),
                'name': props.get('name', name),
                'lat': coords[1] if len(coords) > 1 else props.get('lat'),
                'lon': coords[0] if len(coords) > 1 else props.get('lon'),
                'type': props.get('type') or c.get('type'),
                'importance': props.get('importance') or c.get('importance'),
            })
        else:  # flat dict
            parsed.append({
                'id': c.get('id') or c.get('stopId'),
                'name': c.get('name', name),
                'lat': c.get('lat'),
                'lon': c.get('lon'),
                'type': c.get('type'),
                'importance': c.get('importance'),
            })
    return [p for p in parsed if p.get('id')]


# OSM entity references (node/way/relation IDs) are NOT valid /plan timetable
# locations — only real GTFS-style stop IDs work there. The geocoder mixes
# both kinds of results (general places/POIs vs. actual transit stops), so
# candidates must be ranked to prefer genuine stops.
_OSM_ENTITY_ID_RE = re.compile(r'^(node|way|relation)/')


def _is_osm_entity_id(stop_id: str) -> bool:
    """True if this looks like a raw OSM node/way/relation reference rather
    than a GTFS timetable stop ID (which /plan's fromPlace/toPlace/via
    parameters require)."""
    return bool(_OSM_ENTITY_ID_RE.match(stop_id or ''))


def _id_matches_country(stop_id: str, country_code: str) -> bool:
    """
    Best-effort check whether a stop ID belongs to a given country's GTFS
    feed. Observed Transitous stop ID pattern embeds the country as a lower-
    case ISO 3166-1 alpha-2 code delimited by '_', '-', or ':', e.g.
    "at-Railway-Current-Reference-Data-2026_cz:0:5433295:0:1" (Czech feed)
    vs. "ee-kaugliinid-rahvusvaheline_38164" (Estonian feed) — this is what
    caused "Brno" to silently resolve to an unrelated Estonian entry. This
    heuristic isn't guaranteed to match every feed's naming convention, but
    catches the common case and is far better than no filtering at all.
    """
    cc = country_code.lower()
    return bool(re.search(rf'(?:^|[_\-:]){re.escape(cc)}(?:[_\-:]|$)', stop_id or ''))


def _filter_and_rank_candidates(
    candidates: list[dict], country_code: Optional[str] = None
) -> list[dict]:
    """
    Apply the country hard-filter (see _id_matches_country) and reduce to the
    "usable" pool (prefer explicitly stop-typed candidates, then anything
    that isn't a raw OSM node/way/relation reference — those aren't valid
    /plan locations at all). Returns the surviving pool ranked by importance
    descending (MOTIS's own relevance/size score — higher generally means a
    bigger, more significant station), which is what makes "pick the largest
    station" possible when a query is ambiguous (e.g. a city name matching
    several stations).

    Falls back to the unfiltered candidate list (still importance-ranked) if
    country-filtering or type-filtering would eliminate everything — a
    weaker match is better than no match at all.
    """
    if not candidates:
        return []

    pool = candidates
    if country_code:
        country_matches = [c for c in candidates
                           if _id_matches_country(c.get('id', ''), country_code)]
        if country_matches:
            pool = country_matches
        else:
            print(f'    Warning: no candidates matched country "{country_code}" — '
                  f'falling back to all {len(candidates)} candidate(s).')

    def is_stop_typed(c: dict) -> bool:
        t = (c.get('type') or '').upper()
        return t in ('STOP', 'STATION', 'TRANSIT_STOP')

    typed_stops = [c for c in pool if is_stop_typed(c)]
    timetable_like = [c for c in pool if not _is_osm_entity_id(c.get('id', ''))]

    usable = typed_stops or timetable_like or pool

    return sorted(usable, key=lambda c: c.get('importance') or 0, reverse=True)


def resolve_stop_id(
    name: str, country_code: Optional[str] = None,
    interactive: bool = True, max_candidates: int = 15,
) -> Optional[dict]:
    """
    Geocode a station name and return its best-matching stop dict, or None.

    If country_code is given, only candidates from that country's feed are
    considered (see _id_matches_country).

    If the name exactly matches exactly one usable candidate's name (e.g.
    the caller typed a precise station name like "Praha hlavní nádraží"),
    that's used directly without prompting — it's unambiguous.

    Otherwise (a generic/ambiguous query, e.g. just a city name like "Praha"
    which could mean any of several stations in that city) the usable
    candidates are ranked by importance (MOTIS's relevance score, roughly
    correlating with station size/significance) and:
      - interactive=True (default): the top candidates are printed and the
        largest/most important is offered as the default, but you can pick
        a different one — this is the "ask me if that's the one" behavior
        for cases where you only know the city, not the specific station.
      - interactive=False: the largest/most important candidate is chosen
        automatically (still printed, for visibility).
    """
    candidates = geocode_stop(name, country_code)
    if not candidates:
        print(f'    Could not resolve stop id for "{name}".')
        return None

    ranked = _filter_and_rank_candidates(candidates, country_code)
    if not ranked:
        print(f'    Could not resolve stop id for "{name}".')
        return None

    # Unambiguous case: exactly one usable candidate has this exact name.
    target_low = name.strip().lower()
    exact_matches = [c for c in ranked if c.get('name', '').strip().lower() == target_low]
    if len(exact_matches) == 1:
        best = exact_matches[0]
        print(f'    "{name}" -> stop id {best["id"]} ("{best.get("name")}")')
        _warn_if_osm_entity(best, candidates)
        return best

    # Ambiguous case: multiple plausible stations (e.g. a bare city name).
    # Rank by importance and either prompt or auto-pick the largest.
    top = ranked[:max_candidates]
    print(f'\n    "{name}" is ambiguous — {len(top)} candidate station(s) '
          f'found, ranked by size/importance:')
    for i, c in enumerate(top, 1):
        marker = '  <- largest / most likely' if i == 1 else ''
        print(f'      [{i}] {c.get("name")}  (id={c["id"]}){marker}')

    idx = 0
    if interactive and len(top) > 1:
        choice = input(f'    Which station did the train depart from/arrive at? '
                       f'[1-{len(top)}] (default 1 = largest): ').strip()
        if choice.isdigit() and 1 <= int(choice) <= len(top):
            idx = int(choice) - 1

    best = top[idx]
    print(f'    Using: "{best.get("name")}" (id={best["id"]})')
    _warn_if_osm_entity(best, candidates)
    return best


def _warn_if_osm_entity(best: dict, all_candidates: list[dict]) -> None:
    """Warn if the chosen candidate is a raw OSM place rather than a real
    timetable stop, listing better alternatives if any exist."""
    if _is_osm_entity_id(best.get('id', '')):
        others = [c for c in all_candidates if not _is_osm_entity_id(c.get('id', ''))]
        print(f'    Warning: chosen match is a raw OSM place, not a timetable '
              f'stop — /plan will likely reject it. '
              f'{len(others)} other candidate(s) available: '
              + ', '.join(f'{c["id"]} ({c.get("name")})' for c in all_candidates[:5]))


# ── Journey planning ─────────────────────────────────────────────────────────

def _default_departure_time() -> str:
    """
    Return an ISO datetime string for 'next Tuesday at 09:00' — a
    representative weekday daytime slot, avoiding weekend-only or night-only
    service patterns skewing which itineraries come back. Only used when no
    explicit departure_time is given; the exact date rarely matters since
    route/stopping patterns are normally stable across a timetable period.
    """
    today = datetime.date.today()
    days_ahead = (1 - today.weekday()) % 7  # Tuesday = weekday() 1
    days_ahead = days_ahead or 7
    target_date = today + datetime.timedelta(days=days_ahead)
    return f'{target_date.isoformat()}T09:00:00Z'


def _ensure_timezone(time_iso: str) -> str:
    """
    MOTIS requires a full RFC3339 timestamp with a timezone designator — a
    bare "2026-07-07T09:00:00" is rejected with a 500 error. If the caller
    (or --time on the CLI) supplies a timestamp with no 'Z' or +HH:MM offset,
    append 'Z' (UTC) so the request doesn't fail on a technicality.
    """
    if re.search(r'(Z|[+-]\d{2}:\d{2})$', time_iso):
        return time_iso
    return time_iso + 'Z'


def _query_plan(
    from_id: str,
    to_id: str,
    via_ids: Optional[list[str]] = None,
    time_iso: Optional[str] = None,
    num_itineraries: int = DEFAULT_NUM_ITINERARIES,
) -> list[dict]:
    """
    Query the MOTIS /plan endpoint for itineraries between two stop IDs,
    optionally passing through up to MAX_VIA_PER_QUERY via stop IDs.

    Tries each versioned /plan path in PLAN_PATH_VERSIONS until one responds
    successfully (handles the API evolving without hardcoding a single
    version). Tries restricting to rail-like transitModes first; if the API
    rejects that (422 — unsupported enum value), retries without the
    restriction rather than failing outright.

    Returns the raw list of itinerary dicts (possibly empty).
    """
    if via_ids and len(via_ids) > MAX_VIA_PER_QUERY:
        raise ValueError(
            f'_query_plan supports at most {MAX_VIA_PER_QUERY} via stops per '
            f'query (got {len(via_ids)}) — chain multiple queries instead.'
        )

    base_params = {
        'fromPlace': from_id,
        'toPlace': to_id,
        'time': time_iso or _default_departure_time(),
        'numItineraries': num_itineraries,
        'timetableView': 'true',
    }
    if via_ids:
        base_params['via'] = ','.join(via_ids)
        base_params['viaMinimumStay'] = ','.join('0' for _ in via_ids)

    for path in PLAN_PATH_VERSIONS:
        # Attempt 1: rail-only modes
        params = dict(base_params)
        params['transitModes'] = ','.join(RAIL_MODES_CANDIDATES)
        status, data = _motis_get(path, params)

        if status == 404:
            continue  # this version of the endpoint doesn't exist here, try next

        if status in (400, 422):
            # Likely our transitModes enum guess was wrong — retry without it.
            params.pop('transitModes', None)
            status, data = _motis_get(path, params)

        if data is not None and 'itineraries' in data:
            itins = data.get('itineraries', [])
            print(f'    {path}: got {len(itins)} itinerary option(s).')
            return itins

    print('    No working /plan endpoint version responded successfully.')
    return []


def _query_trip(trip_id: str) -> Optional[dict]:
    """
    Query the MOTIS /trip endpoint for the full details of one specific GTFS
    trip (a single physical vehicle run), identified by the tripId found in
    a /plan leg. Unlike /plan (which may report only via-relevant stops in
    intermediateStops when a via constraint was used), /trip is a direct
    lookup of one trip's own complete stop_times, so its intermediateStops
    should reflect every station the vehicle actually calls at — this is
    what's needed to get stops like Pardubice that a via=Brno query alone
    won't surface.

    Passes withScheduledSkippedStops=true so stations the train physically
    PASSES but does not stop at (no scheduled pickup/dropoff — e.g. a small
    halt an express service runs straight through) are included too, not
    just stations where passengers can board/alight. Without this flag,
    those pass-through stations are silently dropped by the API.

    Returns the raw Itinerary dict (same shape as a /plan itinerary), or
    None if no version of the endpoint responds successfully.
    """
    params = {'tripId': trip_id, 'withScheduledSkippedStops': 'true'}
    for path in TRIP_PATH_VERSIONS:
        status, data = _motis_get(path, params)
        if status == 404:
            continue
        if data is not None and 'legs' in data:
            return data
        if data is not None and 'itineraries' in data and data['itineraries']:
            # Some versions might wrap it the same way /plan does
            return data['itineraries'][0]
    print(f'    Could not fetch full trip details for tripId={trip_id}.')
    return None


# ── Itinerary parsing ────────────────────────────────────────────────────────

def _parse_epoch_or_iso(value) -> Optional[float]:
    """Parse a timestamp that might be epoch milliseconds, epoch seconds, or
    an ISO 8601 string, returning epoch seconds as a float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        # Heuristic: values > 10^12 are almost certainly milliseconds
        return value / 1000.0 if value > 1e12 else float(value)
    if isinstance(value, str):
        try:
            cleaned = value.replace('Z', '+00:00')
            return datetime.datetime.fromisoformat(cleaned).timestamp()
        except ValueError:
            return None
    return None


def _itinerary_duration_sec(itin: dict) -> Optional[float]:
    """Get an itinerary's total duration in seconds, trying several
    plausible field names/shapes."""
    if 'duration' in itin and isinstance(itin['duration'], (int, float)):
        return float(itin['duration'])

    start = _parse_epoch_or_iso(itin.get('startTime'))
    end = _parse_epoch_or_iso(itin.get('endTime'))
    if start is not None and end is not None:
        return end - start

    return None


def _itinerary_dwell_seconds(itin: dict) -> float:
    """
    Sum the scheduled dwell time (departure - arrival) at every intermediate
    stop across all transit legs of an itinerary. Cab ride videos typically
    cut out the time spent sitting at intermediate stations, so the video's
    runtime corresponds to the train's REAL scheduled travel time minus this
    dwell — comparing raw itinerary duration against video length without
    this correction biases selection toward trains that are faster than the
    one actually filmed.

    Note: this only sums dwell at intermediate stops actually present in
    *this* itinerary object. When queried without via stops (or with fewer
    via stops than the train's real number of intermediate stops), /plan may
    list few or none, understating true dwell — it's still strictly better
    than not correcting for dwell at all, and improves further once more
    waypoints are supplied via `via`.
    """
    total = 0.0
    for leg in itin.get('legs', []):
        mode = (leg.get('mode') or '').upper()
        if mode in ('WALK', 'BIKE', 'CAR', 'BIKE_SHARING'):
            continue
        intermediate = (
            leg.get('intermediateStops')
            or leg.get('intermediate_stops')
            or leg.get('stops')
            or []
        )
        for s in intermediate:
            arr = _parse_epoch_or_iso(s.get('arrival') or s.get('scheduledArrival'))
            dep = _parse_epoch_or_iso(s.get('departure') or s.get('scheduledDeparture'))
            if arr is not None and dep is not None and dep >= arr:
                total += dep - arr
    return total


def _effective_duration_sec(itin: dict) -> Optional[float]:
    """
    Itinerary duration with scheduled intermediate-stop dwell time subtracted
    — this is what should be compared against a cab ride video's runtime,
    since the video typically skips the time spent stopped at stations.
    Returns None if the base duration can't be determined.
    """
    dur = _itinerary_duration_sec(itin)
    if dur is None:
        return None
    dwell = _itinerary_dwell_seconds(itin)
    return max(0.0, dur - dwell)


def _leg_stops(leg: dict) -> list[dict]:
    """
    Extract the ordered list of station dicts (name/lat/lon/stopId/stops_here)
    covered by a single leg, including its 'from', any intermediate stops
    (including pass-through stations when withScheduledSkippedStops=true was
    used to fetch the trip), and its 'to'. Tries several plausible key names
    for the intermediate-stops list.

    'stops_here' is True unless the API explicitly marks both pickup and
    dropoff as unavailable (pickupType/dropoffType == 'NONE'), which is how
    a station the train physically passes but does not serve is represented —
    defaults to True when these fields are absent, since 'from'/'to' and
    genuine calling points normally have them set to NORMAL anyway.
    """
    def place_to_dict(p: dict) -> Optional[dict]:
        if not p:
            return None
        # Handle possible nesting: some schemas wrap intermediate stop info
        # under a 'place' or 'stop' sub-object rather than flat fields.
        if 'name' not in p:
            p = p.get('place') or p.get('stop') or p
        name = p.get('name')
        if not name:
            return None
        pickup  = (p.get('pickupType') or '').upper()
        dropoff = (p.get('dropoffType') or '').upper()
        stops_here = not (pickup == 'NONE' and dropoff == 'NONE')
        arrival_sec = _parse_epoch_or_iso(p.get('arrival') or p.get('scheduledArrival'))
        departure_sec = _parse_epoch_or_iso(p.get('departure') or p.get('scheduledDeparture'))
        return {'name': name, 'lat': p.get('lat'), 'lon': p.get('lon'),
                'stopId': p.get('stopId'), 'stops_here': stops_here,
                'arrival_sec': arrival_sec, 'departure_sec': departure_sec}

    stops: list[dict] = []
    frm = place_to_dict(leg.get('from', {}))
    if frm:
        stops.append(frm)

    intermediate = (
        leg.get('intermediateStops')
        or leg.get('intermediate_stops')
        or leg.get('stops')
        or []
    )
    for s in intermediate:
        d = place_to_dict(s)
        if d:
            stops.append(d)

    to = place_to_dict(leg.get('to', {}))
    if to:
        stops.append(to)

    return stops


def _trim_by_stop_id(stations: list[dict], from_id: Optional[str],
                     to_id: Optional[str]) -> list[dict]:
    """
    Trim a full trip's station list down to the portion between from_id and
    to_id (matched by stopId, not name — safe even with duplicate/similar
    station names). Handles either direction. Falls back to returning the
    full list unchanged if either ID isn't found (better to over-include
    than to silently return nothing).
    """
    if not from_id or not to_id:
        return stations

    ids = [s.get('stopId') for s in stations]
    if from_id not in ids or to_id not in ids:
        return stations

    i, j = ids.index(from_id), ids.index(to_id)
    if i <= j:
        return stations[i:j + 1]
    return list(reversed(stations[j:i + 1]))


# Keywords indicating a stop is a BUS station/interchange, not the rail
# station — these can slip into results from a short walk/transfer leg at a
# hub, and should never appear in a "stations along this train line" list.
_BUS_STATION_KEYWORDS = (
    'autobusové nádraží', 'autobusni nadrazi', 'bus station', 'busbahnhof',
    'bus terminal', 'autobusová stanice',
)


def _is_bus_station_name(name: str) -> bool:
    n = name.lower()
    return any(kw in n for kw in _BUS_STATION_KEYWORDS)


def dedup_nearby_stations(stations: list[dict], max_km: float = 0.3) -> list[dict]:
    """
    Merge consecutive stations that are within max_km of each other — these
    are almost always the same physical station complex represented by
    multiple stop IDs (e.g. separate rail/tram/bus platform entries, or a
    parent/child station split in the GTFS data), not genuinely different
    stops along the line.

    When merging a pair, prefers whichever one is NOT a bus-station entry
    (see _is_bus_station_name) — a rail line's station list should show the
    rail station, not an adjacent bus interchange that happened to appear
    from a short transfer/walk leg. Otherwise keeps the first occurrence.
    """
    if not stations:
        return stations

    result = [stations[0]]
    for s in stations[1:]:
        prev = result[-1]
        same_place = False
        if (prev.get('lat') is not None and prev.get('lon') is not None
                and s.get('lat') is not None and s.get('lon') is not None):
            d = _haversine_km(prev['lat'], prev['lon'], s['lat'], s['lon'])
            same_place = d < max_km

        if same_place:
            if _is_bus_station_name(prev['name']) and not _is_bus_station_name(s['name']):
                result[-1] = s  # replace with the non-bus entry
            # otherwise keep what's already there — drop this near-duplicate
            continue

        result.append(s)

    return result


def _fix_endpoint_labels(
    stations: list[dict], resolved_origin: dict, resolved_destination: dict,
    max_km: float = 1.0,
) -> list[dict]:
    """
    Overwrite the first/last entries of the final station list with the
    already-verified origin/destination names from geocoding (resolve_stop_id),
    if they're within max_km of what's currently there.

    Why this is needed: a train's raw GTFS trip data can label its terminal
    stop differently from the station name that was actually searched for and
    resolved — e.g. a combined rail+bus terminal complex tagged as
    "Břeclav, autobusové nádraží" (bus station) in stop_times even though the
    geocoder correctly resolved "Břeclav" to the proper rail stop earlier.
    Since geocoding already went through country-filtering and stop-type
    ranking, its result is more trustworthy for the endpoint labels than
    whatever raw label a specific trip happens to carry — this just makes the
    displayed name consistent with what was actually asked for.
    """
    if not stations:
        return stations

    def close_enough(s: dict, target: dict) -> bool:
        if s.get('lat') is None or target.get('lat') is None:
            return True  # can't verify — don't block the fix
        return _haversine_km(s['lat'], s['lon'], target['lat'], target['lon']) < max_km

    fixed = list(stations)
    if close_enough(fixed[0], resolved_origin):
        # Copy-and-override rather than rebuilding from scratch, so fields
        # added elsewhere (arrival_sec/departure_sec, offsets, etc.) survive
        # this fix instead of being silently dropped.
        updated = dict(fixed[0])
        updated['name'] = resolved_origin.get('name', updated['name'])
        updated['lat'] = resolved_origin.get('lat', updated.get('lat'))
        updated['lon'] = resolved_origin.get('lon', updated.get('lon'))
        updated['stops_here'] = True  # an endpoint is always a real stop
        fixed[0] = updated
    if len(fixed) > 1 and close_enough(fixed[-1], resolved_destination):
        updated = dict(fixed[-1])
        updated['name'] = resolved_destination.get('name', updated['name'])
        updated['lat'] = resolved_destination.get('lat', updated.get('lat'))
        updated['lon'] = resolved_destination.get('lon', updated.get('lon'))
        updated['stops_here'] = True
        fixed[-1] = updated
    return fixed


def resolve_full_calling_pattern(itin: dict) -> list[dict]:
    """
    Build the station list for an itinerary using each leg's REAL, complete
    calling pattern rather than /plan's (possibly via-truncated)
    intermediateStops — for each transit leg, looks up its tripId via /trip
    to get that specific vehicle's full stop_times, then trims it to the
    leg's own from/to boundaries (a real train's GTFS trip commonly extends
    further than the queried leg, e.g. continuing on to another country).

    Falls back to /plan's own leg data (via _leg_stops) if a trip lookup
    fails or a tripId is missing.
    """
    legs = itin.get('legs', [])
    all_stations: list[dict] = []

    for leg in legs:
        mode = (leg.get('mode') or '').upper()
        if mode in ('WALK', 'BIKE', 'CAR', 'BIKE_SHARING'):
            continue

        trip_id = leg.get('tripId')
        from_id = leg.get('from', {}).get('stopId')
        to_id = leg.get('to', {}).get('stopId')
        leg_stations: Optional[list[dict]] = None

        if trip_id:
            trip_itin = _query_trip(trip_id)
            if trip_itin:
                trip_legs = trip_itin.get('legs', [trip_itin])  # tolerate either shape
                full_pattern: list[dict] = []
                for tleg in trip_legs:
                    for s in _leg_stops(tleg):
                        if not full_pattern or full_pattern[-1]['name'] != s['name']:
                            full_pattern.append(s)
                trimmed = _trim_by_stop_id(full_pattern, from_id, to_id)
                if len(trimmed) >= 2:
                    print(f'    Trip {trip_id}: full calling pattern has '
                          f'{len(full_pattern)} stops, trimmed to {len(trimmed)} '
                          f'for this leg.')
                    leg_stations = trimmed
                else:
                    print(f'    Trip {trip_id}: trim by stopId failed '
                          f'({len(full_pattern)} stops fetched) — '
                          f'falling back to /plan leg data. Raw /trip response:')
                    print('    [debug] /trip top-level keys:', list(trip_itin.keys()))
                    if trip_legs:
                        print('    [debug] /trip first leg keys:',
                              list(trip_legs[0].keys()) if isinstance(trip_legs[0], dict) else trip_legs[0])

        if leg_stations is None:
            leg_stations = _leg_stops(leg)

        for s in leg_stations:
            if not all_stations or all_stations[-1]['name'] != s['name']:
                all_stations.append(s)

    return all_stations


# ── Multi-leg chaining for waypoints beyond the API's via limit ────────────

def _rank_itineraries_by_duration_match(
    itineraries: list[dict], target_duration_sec: float, max_candidates: int = 5,
    continuous_video: bool = True,
) -> list[dict]:
    """
    Rank itineraries by closeness to target_duration_sec.

    When continuous_video is True (default — most cab ride footage is
    continuous, unedited raw recording), compares against RAW scheduled
    duration ONLY, since the video includes the time spent stopped at
    stations just like the real timetable does.

    When continuous_video is False, checks BOTH raw scheduled duration and
    effective (dwell-subtracted) duration for each candidate, taking
    whichever is closer — use this when the video is known to have been
    edited to cut station dwell time, or when it's unknown either way.
    Comparing only against raw duration for an edited video would bias
    selection toward a train that's scheduled slower than the one actually
    filmed, since the video's shorter runtime would look like a mismatch
    against a train that really did stop for that long.

    For the top max_candidates survivors, also fetches each one's REAL full
    calling pattern via /trip (see resolve_full_calling_pattern) — /plan's
    own intermediateStops can be misleadingly sparse when a via constraint
    was used (e.g. only showing the requested via stop, not the train's
    actual full stopping pattern), which would make the candidate list
    misleading right when it matters most for a manual choice. This costs a
    handful of extra API calls (bounded by max_candidates), acceptable for
    an interactive, occasional lookup — and the result is cached on each
    entry so it can be reused directly if that candidate is chosen, without
    fetching it again.

    Returns up to max_candidates dicts (sorted best-first), each with:
      'itin', 'raw' (seconds or None), 'eff' (seconds or None),
      'diff' (seconds), 'diff_kind' ('raw' or 'eff', whichever was used),
      'stations' (the real full calling pattern, via resolve_full_calling_pattern).
    """
    scored = []
    for itin in itineraries:
        raw = _itinerary_duration_sec(itin)
        eff = _effective_duration_sec(itin)
        if raw is None and eff is None:
            continue

        if continuous_video:
            if raw is None:
                continue
            diff_kind, diff = 'raw', abs(raw - target_duration_sec)
        else:
            candidates = []
            if raw is not None:
                candidates.append(('raw', abs(raw - target_duration_sec)))
            if eff is not None:
                candidates.append(('eff', abs(eff - target_duration_sec)))
            diff_kind, diff = min(candidates, key=lambda x: x[1])

        scored.append({'itin': itin, 'raw': raw, 'eff': eff,
                       'diff': diff, 'diff_kind': diff_kind})

    scored.sort(key=lambda x: x['diff'])
    top = scored[:max_candidates]

    for entry in top:
        entry['stations'] = resolve_full_calling_pattern(entry['itin'])

    return top


def _describe_itinerary_option(entry: dict, idx: int, target_duration_sec: float) -> str:
    """
    Multi-line human-readable summary of a ranked itinerary candidate,
    including the real intermediate stop names (from entry['stations'],
    fetched via /trip — not /plan's possibly-incomplete intermediateStops),
    for the interactive selection prompt / non-interactive log output.
    """
    itin = entry['itin']
    legs = [l for l in itin.get('legs', [])
            if (l.get('mode') or '').upper() not in ('WALK', 'BIKE', 'CAR', 'BIKE_SHARING')]
    route_names = ', '.join(dict.fromkeys(
        l.get('routeShortName') or l.get('displayName') or l.get('mode', '?') for l in legs
    ))

    stations = entry.get('stations') or []
    intermediate = stations[1:-1] if len(stations) > 2 else []
    n_stops = len(intermediate)
    n_pass_through = sum(1 for s in intermediate if not s.get('stops_here', True))
    # Mark pass-through stations (train doesn't actually stop) with an
    # asterisk, so it's clear at a glance which are real stops vs stations
    # the physical route just runs through.
    intermediate_names = [
        s['name'] + ('*' if not s.get('stops_here', True) else '')
        for s in intermediate
    ]
    stops_str = ' → '.join(intermediate_names) if intermediate_names else '(none)'
    pass_note = f'  [* = passes through without stopping, {n_pass_through} of {n_stops}]' if n_pass_through else ''

    raw_str = f"{entry['raw']/60:.0f} min" if entry['raw'] is not None else '?'
    eff_str = f"{entry['eff']/60:.0f} min" if entry['eff'] is not None else '?'
    diff_min = entry['diff'] / 60
    return (f"  [{idx}] {route_names or '?'} — scheduled {raw_str}, "
            f"excl. station dwell {eff_str}  "
            f"(video {target_duration_sec/60:.0f} min, diff {diff_min:.0f} min "
            f"via {entry['diff_kind']} duration)\n"
            f"       {n_stops} intermediate stop(s): {stops_str}{pass_note}")


def select_itinerary(
    itineraries: list[dict],
    target_duration_sec: float,
    max_candidates: int = 5,
    interactive: bool = True,
    continuous_video: bool = True,
) -> Optional[tuple[dict, float, list[dict]]]:
    """
    Rank itineraries by duration match (see _rank_itineraries_by_duration_match)
    and either prompt the user to pick among the close candidates
    (interactive=True — the default, matching route_stations.py's
    confirm_station_list UX) or automatically take the closest one
    (interactive=False, for non-interactive/pipeline use).

    Always prints the ranked list so even in non-interactive mode it's clear
    what alternatives existed and why one was chosen.

    Returns (itinerary, raw_duration_sec, stations), or None if nothing had a
    usable duration at all. `stations` is the chosen candidate's real full
    calling pattern (already fetched during ranking — see
    _rank_itineraries_by_duration_match), so the caller doesn't need to fetch
    it again.
    """
    ranked = _rank_itineraries_by_duration_match(
        itineraries, target_duration_sec, max_candidates, continuous_video=continuous_video,
    )
    if not ranked:
        return None

    compare_desc = ('scheduled duration only, since the video is continuous'
                    if continuous_video else
                    'both scheduled and dwell-excluded duration')
    print(f'\n  {len(ranked)} candidate itinerary option(s), ranked by closeness '
          f'to video length (checking {compare_desc}):')
    for i, entry in enumerate(ranked, 1):
        print(_describe_itinerary_option(entry, i, target_duration_sec))

    idx = 0
    if interactive and len(ranked) > 1:
        choice = input(f'  Select an option [1-{len(ranked)}] (default 1): ').strip()
        if choice.isdigit() and 1 <= int(choice) <= len(ranked):
            idx = int(choice) - 1

    chosen = ranked[idx]
    print(f'\n  ✓ Selected: {_describe_itinerary_option(chosen, idx + 1, target_duration_sec).strip()}')
    compute_expected_video_offsets(chosen['stations'], continuous_video=continuous_video)
    print_station_list(chosen['stations'],
                       header='Full station list for the chosen trip (including stations passed without stopping):')
    return chosen['itin'], chosen['raw'], chosen['stations']


def filter_real_stops_only(stations: list[dict]) -> list[dict]:
    """
    Drop stations the train passes through without stopping (stops_here ==
    False), keeping only genuine stops plus the origin/destination.

    Used on the FINAL station list returned to callers — pass-through
    stations are still useful during itinerary selection (they help confirm
    "yes, this is the train I remember, it runs past X without stopping"),
    but downstream consumers (progress bar, station-timeline matching,
    main.py) only care about stations the video could actually show the
    train stopped at.

    Should be called AFTER compute_expected_video_offsets, not before —
    the dwell/offset math still needs the full calling pattern to be
    accurate (pass-through stops contribute ~0 dwell, but excluding them
    upfront would need re-deriving cumulative dwell some other way).
    """
    return [s for s in stations if s.get('stops_here', True)]


def print_station_list(stations: list[dict], header: str = 'Stations:') -> None:
    """
    Print every station in an ordered station list, in order, marking any
    with stops_here=False (a station the train physically passes but does
    not stop at) so it's clear which are real stops vs pass-through points.
    If expected_video_offset_sec has been computed (see
    compute_expected_video_offsets), shows the expected mm:ss into the video
    at which each station should appear.
    """
    print(f'\n  {header}')
    for i, s in enumerate(stations, 1):
        marker = '' if s.get('stops_here', True) else '  (passes through, no stop)'
        offset = s.get('expected_video_offset_sec')
        time_str = ''
        if offset is not None:
            m, sec = divmod(max(0, int(round(offset))), 60)
            time_str = f'  [~{m:02d}:{sec:02d}]'
        print(f'    {i:3d}. {s["name"]}{time_str}{marker}')


def compute_expected_video_offsets(
    stations: list[dict], continuous_video: bool = True,
) -> list[dict]:
    """
    For each station with a known scheduled arrival/departure time (see
    _leg_stops — populated when the station list came from a real /trip
    lookup), compute:

      'scheduled_offset_sec'      — real elapsed seconds since the train's
                                     departure from the first station,
                                     according to the timetable.
      'expected_video_offset_sec' — the estimated position in the VIDEO's
                                     own timeline. When continuous_video is
                                     False (default), this is
                                     scheduled_offset_sec with the
                                     cumulative dwell time of all EARLIER
                                     real stops subtracted, since cab ride
                                     videos often cut the time spent sitting
                                     at each station. When continuous_video
                                     is True, no subtraction happens at all
                                     — this equals scheduled_offset_sec,
                                     since the video is known to be
                                     continuous footage that includes
                                     station dwell time too.

    Stations without usable timestamps (e.g. the schedule data didn't
    include one) get None for both fields and are simply skipped when
    accumulating dwell — they don't break the calculation for stations after
    them, they just can't be matched against the video themselves.

    Mutates and returns the same list (station dicts gain the two new keys).
    """
    if not stations:
        return stations

    # Anchor t0: the origin's departure time (falls back to its arrival if
    # departure is somehow missing, e.g. an unusual feed).
    t0 = stations[0].get('departure_sec')
    if t0 is None:
        t0 = stations[0].get('arrival_sec')

    cumulative_dwell = 0.0
    for s in stations:
        arr = s.get('arrival_sec')
        dep = s.get('departure_sec')
        anchor = arr if arr is not None else dep

        if t0 is None or anchor is None:
            s['scheduled_offset_sec'] = None
            s['expected_video_offset_sec'] = None
        else:
            raw_offset = anchor - t0
            s['scheduled_offset_sec'] = raw_offset
            s['expected_video_offset_sec'] = (
                raw_offset if continuous_video else raw_offset - cumulative_dwell
            )

        # Accumulate this station's own dwell (0 for pass-through stops,
        # where arrival == departure) for stations coming after it. Only
        # matters when continuous_video is False, but harmless to compute
        # either way.
        if arr is not None and dep is not None and dep >= arr:
            cumulative_dwell += (dep - arr)

    return stations


def match_expected_to_detected_stops(
    stations: list[dict],
    detected_timestamps_sec: list[float],
    max_shift_sec: float = 180.0,
    only_real_stops: bool = True,
) -> list[dict]:
    """
    Match each station's expected video-timeline offset (see
    compute_expected_video_offsets) against a list of timestamps where the
    video was independently detected to show the train stopped (e.g. from a
    stationary/optical-flow detector scanning the actual footage).

    Both sequences are chronological, so this uses a simple greedy
    left-to-right alignment: for each station in order, take the closest
    remaining unmatched detected timestamp, but only accept it as a match if
    it's within max_shift_sec — otherwise the station is left unmatched
    (schedule estimate drifted too far, or the video simply doesn't show a
    detectable stop there). This keeps the match monotonic (a later station
    can't match an earlier detected timestamp than a previous station did),
    which is important since GPS/schedule noise could otherwise cause
    crossed matches.

    Parameters
    ----------
    stations:
        Station list with expected_video_offset_sec already computed.
    detected_timestamps_sec:
        Timestamps (seconds into the video) where the video independently
        appears to show a stop — e.g. from station_detector.py's own
        stationary-frame detection, passed in by the caller.
    max_shift_sec:
        Maximum allowed difference between expected and detected time for a
        match to be accepted.
    only_real_stops:
        When True (default), only stations with stops_here=True are
        considered for matching — a pass-through station has no dwell for
        the video to show, so matching a detected stop to it wouldn't make
        sense. Pass-through stations still keep their computed
        expected_video_offset_sec for reference, just aren't matched here.

    Returns a new list of match dicts (one per matchable station, in
    station order), each with:
      'name', 'expected_sec', 'detected_sec' (None if unmatched), 'diff_sec'
      (None if unmatched).
    """
    remaining = sorted(detected_timestamps_sec)
    results = []

    for s in stations:
        if only_real_stops and not s.get('stops_here', True):
            continue
        expected = s.get('expected_video_offset_sec')
        if expected is None:
            results.append({'name': s['name'], 'expected_sec': None,
                            'detected_sec': None, 'diff_sec': None})
            continue

        best_idx, best_diff = None, float('inf')
        for i, t in enumerate(remaining):
            diff = abs(t - expected)
            if diff < best_diff:
                best_diff, best_idx = diff, i

        if best_idx is not None and best_diff <= max_shift_sec:
            matched_t = remaining.pop(best_idx)
            # Discard any earlier remaining candidates to keep matches
            # monotonic (this station's match can't be "behind" a previous
            # station's — those earlier candidates are stale by this point).
            remaining = [t for t in remaining if t > matched_t]
            results.append({'name': s['name'], 'expected_sec': expected,
                            'detected_sec': matched_t, 'diff_sec': matched_t - expected})
        else:
            results.append({'name': s['name'], 'expected_sec': expected,
                            'detected_sec': None, 'diff_sec': None})

    return results


def print_stop_matches(matches: list[dict]) -> None:
    """Human-readable printout of match_expected_to_detected_stops results."""
    print('\n  Expected vs. detected station stops in video:')
    for m in matches:
        if m['expected_sec'] is None:
            print(f"    {m['name']}: no schedule data")
            continue
        em, es = divmod(max(0, int(round(m['expected_sec']))), 60)
        exp_str = f'{em:02d}:{es:02d}'
        if m['detected_sec'] is not None:
            dm, ds = divmod(max(0, int(round(m['detected_sec']))), 60)
            det_str = f'{dm:02d}:{ds:02d}'
            print(f"    {m['name']}: expected ~{exp_str}, detected {det_str} "
                  f"(diff {m['diff_sec']:+.0f}s)")
        else:
            print(f"    {m['name']}: expected ~{exp_str}, NOT matched to a detected stop")


RELIABLE_MATCH_MAX_SHIFT_SEC = 60.0  # matches this close are trusted as ground truth

# If the best-matching timetable itinerary's duration exceeds the video
# duration by more than this ratio, the expected station offsets will be too
# far off to be useful — return nothing rather than misleading positions.
# E.g. 1.5 means: abort if the route is more than 50 % longer than the video.
ROUTE_RELIABILITY_MAX_RATIO = 1.5

# If the video is shorter than the route by more than this fraction, it almost
# certainly has at least one station-dwell cut.  At that point:
#   - continuous_video is forced to False so expected offsets subtract dwell.
#   - the inferred total cut time (route_dur - video_dur) is stored on each
#     station dict as 'inferred_cut_sec' for calibrate_timeline_with_anchors
#     to widen its matching tolerance proportionally.
DWELL_CUT_DETECTION_RATIO = 0.95  # video < route * 0.95  →  assume cuts


def calibrate_timeline_with_anchors(
    stations: list[dict],
    detected_timestamps_sec: list[float],
    reliable_max_shift_sec: float = RELIABLE_MATCH_MAX_SHIFT_SEC,
    only_real_stops: bool = True,
) -> list[dict]:
    """
    Build a calibrated video timeline for the WHOLE station list using
    detected video timestamps as ground-truth anchors wherever they line up
    closely with a station's schedule-based expected time.

    Approach
    --------
    1. Greedily, monotonically match stations to detected_timestamps_sec (same
       alignment logic as match_expected_to_detected_stops, but keeping every
       station's position in the full list so interpolation below can use
       ALL of them, not just the matched ones).
    2. A match is treated as a RELIABLE ANCHOR only if the difference is
       within reliable_max_shift_sec (default 60s) — close enough that it's
       almost certainly the same real-world event, not a coincidental nearby
       detection. Matches farther than that are discarded rather than
       trusted, since a large diff more likely means a wrong candidate stop,
       a missed detection elsewhere, or schedule drift.
    3. Every station gets a 'calibrated_offset_sec':
         - A reliable anchor station uses its own detected time exactly.
         - A station between two reliable anchors gets its time LINEARLY
           INTERPOLATED between them, proportional to where its schedule-based
           expected_video_offset_sec falls between the anchors' own expected
           offsets. This corrects for cumulative schedule drift using real
           evidence, rather than trusting the raw estimate uniformly across
           the whole route.
         - A station with only one nearby anchor (before OR after, not both)
           is corrected by a constant shift: that anchor's own
           (detected - expected) offset, applied uniformly. Weaker than
           interpolation but still grounded in real evidence.
         - A station with no anchors at all (e.g. no detections were close
           enough anywhere) falls back to its unmodified
           expected_video_offset_sec — the schedule-only estimate.

    Parameters
    ----------
    stations:
        Station list with expected_video_offset_sec already computed (see
        compute_expected_video_offsets). Mutated in place.
    detected_timestamps_sec:
        Timestamps (seconds into the video) where the video was independently
        detected to show a stop.
    reliable_max_shift_sec:
        Maximum diff for a match to be trusted as a ground-truth anchor.
    only_real_stops:
        When True (default), only stations with stops_here=True are eligible
        to BECOME anchors (a pass-through station has no dwell for a
        stationary-frame detector to find) — but pass-through stations still
        get their own time corrected via interpolation between neighboring
        anchors, same as any other station.

    Returns the same list, with each station gaining:
      'calibrated_offset_sec' — the corrected estimate (always present when
          expected_video_offset_sec was available; None otherwise).
      'is_reliable_anchor' — True if this exact station matched a detected
          timestamp within reliable_max_shift_sec.
    """
    remaining = sorted(detected_timestamps_sec)
    anchors: list[tuple[int, float, float]] = []  # (station_index, expected, detected)

    # If cuts were inferred during route lookup, the expected offsets can be
    # off by up to the total cut time.  Widen the anchor-match tolerance to
    # account for this drift, but cap the expansion so it doesn't become
    # meaninglessly large on very long routes.
    inferred_cut = max(
        (s.get('inferred_cut_sec') or 0.0 for s in stations), default=0.0
    )
    if inferred_cut > 0:
        reliable_max_shift_sec = reliable_max_shift_sec + min(inferred_cut, 600.0)
        print(f'  Inferred cut time: {inferred_cut/60:.0f} min '
              f'— widening anchor tolerance to {reliable_max_shift_sec:.0f}s.')

    for i, s in enumerate(stations):
        s['is_reliable_anchor'] = False
        if only_real_stops and not s.get('stops_here', True):
            continue
        expected = s.get('expected_video_offset_sec')
        if expected is None or not remaining:
            continue

        best_idx, best_diff = None, float('inf')
        for j, t in enumerate(remaining):
            diff = abs(t - expected)
            if diff < best_diff:
                best_diff, best_idx = diff, j

        if best_idx is not None and best_diff <= reliable_max_shift_sec:
            matched_t = remaining.pop(best_idx)
            remaining = [t for t in remaining if t > matched_t]  # keep monotonic
            anchors.append((i, expected, matched_t))
            s['is_reliable_anchor'] = True

    print(f'\n  Found {len(anchors)} reliable anchor(s) '
          f'(within {reliable_max_shift_sec:.0f}s of schedule estimate) '
          f'out of {len(detected_timestamps_sec)} detected stop(s).')

    for i, s in enumerate(stations):
        expected = s.get('expected_video_offset_sec')
        if expected is None:
            s['calibrated_offset_sec'] = None
            continue

        if s['is_reliable_anchor']:
            # Find this station's own anchor entry for its exact detected time.
            s['calibrated_offset_sec'] = next(
                det for idx, _, det in anchors if idx == i
            )
            continue

        anchor_before = max((a for a in anchors if a[0] < i), key=lambda a: a[0], default=None)
        anchor_after = min((a for a in anchors if a[0] > i), key=lambda a: a[0], default=None)

        if anchor_before and anchor_after:
            _, exp_b, det_b = anchor_before
            _, exp_a, det_a = anchor_after
            if exp_a > exp_b:  # avoid div by zero on degenerate schedules
                frac = (expected - exp_b) / (exp_a - exp_b)
                s['calibrated_offset_sec'] = det_b + frac * (det_a - det_b)
            else:
                s['calibrated_offset_sec'] = expected
        elif anchor_before:
            _, exp_b, det_b = anchor_before
            s['calibrated_offset_sec'] = expected + (det_b - exp_b)
        elif anchor_after:
            _, exp_a, det_a = anchor_after
            s['calibrated_offset_sec'] = expected + (det_a - exp_a)
        else:
            s['calibrated_offset_sec'] = expected  # no evidence anywhere — schedule-only

    return stations


def print_calibrated_timeline(stations: list[dict]) -> None:
    """Human-readable printout of calibrate_timeline_with_anchors results."""
    print('\n  Calibrated video timeline:')
    for s in stations:
        cal = s.get('calibrated_offset_sec')
        if cal is None:
            print(f"    {s['name']}: no schedule data")
            continue
        m, sec = divmod(max(0, int(round(cal))), 60)
        tag = '  <- reliable anchor' if s.get('is_reliable_anchor') else ''
        print(f"    {s['name']}: ~{m:02d}:{sec:02d}{tag}")


def _chain_legs_by_duration(
    stop_ids: list[str],
    stop_names: list[str],
    video_duration_sec: float,
    time_iso: Optional[str],
    continuous_video: bool = True,
) -> Optional[list[dict]]:
    """
    For more than MAX_VIA_PER_QUERY waypoints: query each consecutive pair
    (origin -> wp1, wp1 -> wp2, ..., wpN -> destination) independently,
    collect a handful of itinerary candidates per leg, then choose the
    per-leg combination whose SUMMED duration best matches the video —
    mirroring route_stations._select_best_multileg_path's approach, but
    matching real timetabled itineraries instead of physical-path distances.

    When continuous_video is True, matches against summed RAW duration
    instead of summed effective (dwell-subtracted) duration — see
    _rank_itineraries_by_duration_match for why this matters.
    """
    import itertools

    per_leg_options: list[list[tuple[dict, float, float]]] = []  # (itin, raw_dur, eff_dur)
    for i in range(len(stop_ids) - 1):
        print(f'    Querying leg {i+1}: {stop_names[i]} -> {stop_names[i+1]} …')
        itins = _query_plan(stop_ids[i], stop_ids[i + 1], time_iso=time_iso)
        options = []
        for itin in itins:
            raw_dur = _itinerary_duration_sec(itin)
            eff_dur = _effective_duration_sec(itin)
            if raw_dur is not None and eff_dur is not None:
                options.append((itin, raw_dur, eff_dur))
        if not options:
            print(f'    No itineraries found for leg {i+1} — aborting chain.')
            return None
        # Cap per-leg options to keep the combination search small — rank by
        # whichever duration measure will actually be used for matching.
        sort_key = (lambda x: x[1]) if continuous_video else (lambda x: x[2])
        options.sort(key=sort_key)
        per_leg_options.append(options[:4])

    best_combo, best_diff = None, float('inf')
    for combo in itertools.product(*per_leg_options):
        total = (sum(raw for _, raw, _ in combo) if continuous_video
                else sum(eff for _, _, eff in combo))
        diff = abs(total - video_duration_sec)
        if diff < best_diff:
            best_diff, best_combo = diff, combo

    if best_combo is None:
        return None, None

    total_raw = sum(raw for _, raw, _ in best_combo)
    total_eff = sum(eff for _, _, eff in best_combo)
    print(f'    Best leg combination total: '
          f'~{total_raw/60:.0f} min scheduled '
          f'(~{total_eff/60:.0f} min excluding station dwell) vs '
          f'video {video_duration_sec/60:.0f} min (diff {best_diff/60:.0f} min, '
          f'matched via {"raw" if continuous_video else "effective"} duration)')

    full_stations: list[dict] = []
    for itin, _, _ in best_combo:
        leg_stations = resolve_full_calling_pattern(itin)
        for s in leg_stations:
            if not full_stations or full_stations[-1]['name'] != s['name']:
                full_stations.append(s)
    return full_stations, total_raw


# ── Main entry point ──────────────────────────────────────────────────────────

def find_stations_via_transit_api(
    origin: str,
    destination: str,
    video_duration_sec: float,
    waypoints: Optional[list[str]] = None,
    country_code: Optional[str] = None,
    departure_time_iso: Optional[str] = None,
    interactive: bool = True,
    max_candidates: int = 15,
    continuous_video: bool = True,
    route_reliability_max_ratio: float = ROUTE_RELIABILITY_MAX_RATIO,
) -> list[dict]:
    """
    Find the ordered station list for a route using real timetable data from
    the Transitous (MOTIS) public transport journey planner, instead of
    inferring it from OSM route relations or physical track topology.

    Parameters
    ----------
    origin, destination:
        Station names (free-text; resolved via MOTIS's own geocoder).
    video_duration_sec:
        Duration of the source video in seconds. Used to rank, among the
        several real services MOTIS returns for the query, which ones have
        an actual timetabled travel time close to the video.
    waypoints:
        Optional ordered list of intermediate station names known to be on
        the route. Up to 2 can be passed directly via the API's native `via`
        parameter (single query, most accurate — MOTIS finds real itineraries
        passing through them within the same trip). More than 2 falls back
        to chaining pairwise queries leg by leg.
    country_code:
        Currently used only as a best-effort geocoding hint.
    departure_time_iso:
        Optional ISO datetime to query around. Defaults to next Tuesday
        09:00 — a representative weekday daytime slot. The exact date rarely
        matters since stopping patterns are stable across a timetable period,
        but pick a specific date if the route has known seasonal/weekday-only
        services.
    interactive:
        When True (default), if more than one candidate itinerary is
        reasonably close to the video length, prints them ranked and prompts
        for a manual pick — duration alone can't always distinguish e.g. an
        express train from a slower one with more visible stops. When False,
        automatically takes the closest-ranked candidate (still printing the
        alternatives for visibility) — use this for non-interactive/pipeline
        runs.
    max_candidates:
        Maximum number of ranked itinerary options to show/consider.
    continuous_video:
        Default True: assumes the video is continuous footage that includes
        the time spent stopped at stations (i.e. not edited to cut dwell
        time) — the common case for raw cab ride recordings. Duration
        matching compares against RAW scheduled duration only, and expected
        station timestamps (expected_video_offset_sec) don't subtract dwell.
        Set to False if the video is known to have cut station dwell time
        (or it's unknown), which instead checks both raw and
        dwell-subtracted duration and takes whichever fits best.

    Returns
    -------
    list[dict]
        Ordered station dicts (name/lat/lon). Empty list if geocoding or
        journey search fails entirely.
    """
    try:
        print(f'\n  Transit-API route lookup: {origin}'
              + ''.join(f' → {w}' for w in (waypoints or []))
              + f' → {destination}')
        print(f'  Video duration: {video_duration_sec/60:.1f} min')

        names = [origin, *(waypoints or []), destination]
        print('  Resolving stop IDs …')
        resolved = [resolve_stop_id(n, country_code, interactive=interactive) for n in names]
        if any(r is None for r in resolved):
            missing = [n for n, r in zip(names, resolved) if r is None]
            print(f'  Could not resolve: {", ".join(missing)} — aborting.')
            return []
        stop_ids = [r['id'] for r in resolved]

        time_iso = departure_time_iso or _default_departure_time()
        time_iso = _ensure_timezone(time_iso)
        print(f'  Querying around: {time_iso}')

        n_waypoints = len(waypoints or [])

        if n_waypoints <= MAX_VIA_PER_QUERY:
            via_ids = stop_ids[1:-1] if n_waypoints else None
            itineraries = _query_plan(
                stop_ids[0], stop_ids[-1], via_ids=via_ids, time_iso=time_iso
            )
            if not itineraries:
                print('  No itineraries found — aborting.')
                return []
            result = select_itinerary(
                itineraries, video_duration_sec,
                max_candidates=max_candidates, interactive=interactive,
                continuous_video=continuous_video,
            )
            if result is None:
                print('  Could not parse duration for any itinerary — aborting.')
                return []
            best_itin, best_dur, best_stations = result
            best_eff = _effective_duration_sec(best_itin)
            eff_str = f' (~{best_eff/60:.0f} min excluding station dwell)' if best_eff is not None else ''
            print(f'  Selected itinerary: ~{best_dur/60:.0f} min scheduled{eff_str} '
                  f'vs video {video_duration_sec/60:.0f} min')
            if best_dur is not None and best_dur > video_duration_sec * route_reliability_max_ratio:
                ratio = best_dur / video_duration_sec
                print(f'  Route duration ({best_dur/60:.0f} min) is {ratio:.1f}x the video '
                      f'({video_duration_sec/60:.0f} min) — exceeds reliability threshold '
                      f'({route_reliability_max_ratio}x). Station positioning unreliable; '
                      f'skipping station data.')
                return []
            # Detect dwell cuts: if the video is shorter than the route by
            # more than DWELL_CUT_DETECTION_RATIO, at least one station dwell
            # was likely cut from the video.  A single cut causes a step-shift
            # in the video timeline: all stations AFTER the cut appear earlier
            # than their raw timetable offsets suggest.
            #
            # We do NOT subtract dwell from the expected offsets here — doing
            # so uniformly (continuous_video=False) would only be correct if
            # every station's dwell was cut, which is not the case.  Instead
            # we keep raw timetable offsets as the reference and store the
            # inferred cut time so calibrate_timeline_with_anchors can widen
            # its anchor-match tolerance to bridge the post-cut drift.
            inferred_cut_sec = 0.0
            if best_dur is not None and video_duration_sec < best_dur * DWELL_CUT_DETECTION_RATIO:
                inferred_cut_sec = best_dur - video_duration_sec
                print(f'  Video ({video_duration_sec/60:.0f} min) is shorter than route '
                      f'({best_dur/60:.0f} min) by {inferred_cut_sec/60:.0f} min '
                      f'(>{(1-DWELL_CUT_DETECTION_RATIO)*100:.0f}% gap) — '
                      f'dwell cut assumed at one or more stations. '
                      f'Raw timetable offsets kept; calibration tolerance widened.')
            stations = dedup_nearby_stations(best_stations)
            stations = _fix_endpoint_labels(stations, resolved[0], resolved[-1])
            compute_expected_video_offsets(stations, continuous_video=True)
            if inferred_cut_sec > 0:
                for s in stations:
                    s['inferred_cut_sec'] = inferred_cut_sec
            stations = filter_real_stops_only(stations)
            print_station_list(stations, header='Final route (stops only):')
            return stations

        else:
            print(f'  {n_waypoints} waypoints exceeds the API\'s via limit '
                  f'({MAX_VIA_PER_QUERY}) — chaining legs instead.')
            stations, chain_dur = _chain_legs_by_duration(
                stop_ids, names, video_duration_sec, time_iso,
                continuous_video=continuous_video,
            )
            if stations is None:
                print('  Could not resolve a full chain of itineraries — aborting.')
                return []
            if chain_dur is not None and chain_dur > video_duration_sec * route_reliability_max_ratio:
                ratio = chain_dur / video_duration_sec
                print(f'  Route duration ({chain_dur/60:.0f} min) is {ratio:.1f}x the video '
                      f'({video_duration_sec/60:.0f} min) — exceeds reliability threshold '
                      f'({route_reliability_max_ratio}x). Station positioning unreliable; '
                      f'skipping station data.')
                return []
            inferred_cut_sec = 0.0
            if chain_dur is not None and video_duration_sec < chain_dur * DWELL_CUT_DETECTION_RATIO:
                inferred_cut_sec = chain_dur - video_duration_sec
                print(f'  Video ({video_duration_sec/60:.0f} min) is shorter than route '
                      f'({chain_dur/60:.0f} min) by {inferred_cut_sec/60:.0f} min — '
                      f'dwell cut assumed; calibration tolerance widened.')
            stations = dedup_nearby_stations(stations)
            stations = _fix_endpoint_labels(stations, resolved[0], resolved[-1])
            compute_expected_video_offsets(stations, continuous_video=True)
            if inferred_cut_sec > 0:
                for s in stations:
                    s['inferred_cut_sec'] = inferred_cut_sec
            stations = filter_real_stops_only(stations)
            print_station_list(stations, header='Final route (stops only):')
            return stations

    except Exception as e:
        print(f'\n  Transit-API route lookup failed entirely ({e}). '
              f'Continuing without station data.')
        return []


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Find station list for a route using the Transitous '
                     '(MOTIS) real-timetable journey planner.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--origin', '-o', required=True, metavar='STATION')
    parser.add_argument('--destination', '-d', required=True, metavar='STATION')
    parser.add_argument('--video', '-v', metavar='FILE',
                        help='Video file path — duration used to pick the '
                             'best-matching real itinerary')
    parser.add_argument('--duration', metavar='SECONDS', type=float,
                        help='Video duration in seconds (alternative to --video)')
    parser.add_argument('--waypoint', '-w', metavar='STATION', action='append',
                        help='Intermediate station, repeatable and in order')
    parser.add_argument('--country', metavar='CC',
                        help='ISO country code (best-effort geocoding hint)')
    parser.add_argument('--time', metavar='ISO_DATETIME',
                        help='Departure time to query around, e.g. '
                             '2026-07-07T09:00:00 (default: next Tuesday 09:00)')
    parser.add_argument('--output', '-O', metavar='FILE',
                        help='Save result as JSON to this path')
    parser.add_argument('--auto', action='store_true',
                        help='Skip the interactive candidate-selection prompt '
                             'and automatically use the closest-ranked '
                             'itinerary (default: prompt when multiple '
                             'candidates are close to the video length)')
    parser.add_argument('--max-candidates', metavar='N', type=int, default=5,
                        help='Max number of ranked itinerary options to show '
                             '(default: 5)')
    parser.add_argument('--max-route-ratio', metavar='RATIO', type=float,
                        default=ROUTE_RELIABILITY_MAX_RATIO,
                        help='If the best itinerary duration divided by the '
                             'video duration exceeds this, station positioning '
                             f'is considered unreliable and is skipped '
                             f'(default: {ROUTE_RELIABILITY_MAX_RATIO})')
    parser.add_argument('--edited', action='store_false', dest='continuous',
                        default=True,
                        help='The video has been edited to cut the time spent '
                             'stopped at stations (not continuous raw footage). '
                             'Changes duration matching to check both raw '
                             'scheduled and dwell-subtracted duration, and '
                             'subtracts dwell time from expected station '
                             'timestamps. Default: assume the video is '
                             'continuous (includes station dwell time).')
    args = parser.parse_args()

    video_duration_sec: Optional[float] = args.duration
    if video_duration_sec is None and args.video:
        try:
            import subprocess
            result = subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=noprint_wrappers=1:nokey=1', args.video],
                capture_output=True, text=True, timeout=15,
            )
            video_duration_sec = float(result.stdout.strip())
        except Exception:
            pass

    if video_duration_sec is None:
        raise SystemExit('--video or --duration is required '
                          '(duration is used to pick the best-matching itinerary).')

    stations = find_stations_via_transit_api(
        args.origin, args.destination,
        video_duration_sec=video_duration_sec,
        waypoints=args.waypoint,
        country_code=args.country,
        departure_time_iso=args.time,
        interactive=not args.auto,
        max_candidates=args.max_candidates,
        continuous_video=args.continuous,
        route_reliability_max_ratio=args.max_route_ratio,
    )

    if not stations:
        print('\n  No stations found.')
        return

    print(f'\n{"─" * 60}')
    print(f'  Stations found: {len(stations)}')
    print(f'{"─" * 60}')
    for i, s in enumerate(stations):
        coord = f'  ({s["lat"]:.4f}, {s["lon"]:.4f})' if s.get('lat') else ''
        print(f'  {i+1:3d}.  {s["name"]}{coord}')

    if args.output:
        Path(args.output).write_text(
            json.dumps({'origin': args.origin, 'destination': args.destination,
                        'stations': stations}, indent=2, ensure_ascii=False),
            encoding='utf-8',
        )
        print(f'\n  Saved to: {args.output}')


if __name__ == '__main__':
    main()