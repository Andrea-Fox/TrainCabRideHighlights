#!/usr/bin/env python3
"""
route_map_intro.py — Generate an animated map intro for a train route.

Animation: wide view (~1000 km radius) → smooth zoom onto the route bbox →
route drawn progressively with station dots + labels appearing as reached.

Rendering is deterministic: a headless Chromium (Playwright) page running
MapLibre GL is stepped frame-by-frame, each frame screenshotted, then
assembled with ffmpeg.

Input: the stations JSON produced by `route_transit.py --output` (a list of
station dicts with name + lat/lon, or a dict containing a "stations" list).
Optionally a route geometry file (GeoJSON LineString or [[lon,lat],...]);
otherwise straight segments between stations are used.

Usage:
    python route_map_intro.py --stations stations.json --output intro.mp4
    python route_map_intro.py --stations stations.json --html-only debug.html

Requirements:
    pip install playwright
    playwright install chromium
    ffmpeg on PATH
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

# ── Config defaults ───────────────────────────────────────────────────────────

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_FPS = 30

# Phase durations (seconds)
DUR_HOLD_WIDE = 1.0     # hold the wide view
DUR_ZOOM = 4.0          # zoom-in animation
DUR_PAUSE = 0.5         # settle before drawing
DUR_DRAW = 5.0          # progressive route draw
DUR_HOLD_END = 1.5      # hold final frame

WIDE_RADIUS_KM = 1000.0  # half-width of the initial wide view
END_PADDING_PX = 10 #130     # padding around route bbox in the final view
END_ZOOM_BACKOFF = 0.4   # zoom out a bit further so labels fit comfortably

MAP_STYLE_URL = 'https://tiles.openfreemap.org/styles/liberty'
MAPLIBRE_JS = 'https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js'
MAPLIBRE_CSS = 'https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css'

ROUTE_COLOR = '#d7263d'
ROUTE_CASING = '#ffffff'
DOT_COLOR = '#d7263d'
DOT_STROKE = '#ffffff'


# ── Input parsing ─────────────────────────────────────────────────────────────

def _to_latin(name: str) -> str:
    """
    Transliterate non-Latin scripts (Cyrillic, Greek, etc.) to Latin so
    labels stay readable and render in the map font. No-op for names already
    in Latin script. Falls back to the original name if no transliterator
    is available.
    """
    if not name:
        return name
    # Already mostly Latin? leave it alone (keeps accents like é, č intact).
    if all(ord(c) < 0x250 or not c.isalpha() for c in name):
        return name
    try:
        from unidecode import unidecode
        out = unidecode(name).strip()
        return out or name
    except Exception:
        return name


def _fix_case(name: str) -> str:
    """'VENEZIA MESTRE' → 'Venezia Mestre' (only if fully upper-case).
    Non-Latin names are transliterated to Latin first."""
    name = _to_latin(name)
    if not name.isupper():
        return name
    def cap(w):  # capitalize after hyphens too: 'S.TA-LUCIA' → 'S.ta-Lucia'
        return '-'.join(p[:1].upper() + p[1:].lower() for p in w.split('-'))
    return ' '.join(cap(w) for w in name.split(' '))


def _get_coord(d: dict) -> Optional[Tuple[float, float]]:
    """Return (lon, lat) from a station dict with flexible key names."""
    lat = d.get('lat', d.get('latitude'))
    lon = d.get('lon', d.get('lng', d.get('longitude')))
    if lat is None or lon is None:
        return None
    return float(lon), float(lat)


def load_stations(path: Path) -> Tuple[List[dict], object]:
    raw = json.loads(path.read_text(encoding='utf-8'))
    data = raw
    if isinstance(data, dict):
        data = data.get('stations',
                        data.get('stops',
                                 data.get('timeline', [])))
    if not isinstance(data, list):
        raise SystemExit(f'Unrecognised stations file structure: {path}')
    stations = []
    for s in data:
        coord = _get_coord(s)
        if coord is None:
            continue
        stations.append({
            'name': _fix_case(s.get('name', s.get('station', '?'))),
            'lon': coord[0],
            'lat': coord[1],
        })
    if len(stations) < 2:
        raise SystemExit('Need at least 2 stations with coordinates.')
    return stations, raw


def decode_polyline(encoded: str, precision: int = 7) -> List[Tuple[float, float]]:
    """Decode a Google-style encoded polyline into [(lon, lat), ...].

    MOTIS/Transitous legGeometry uses precision 7 (see the `precision`
    field in the leg object).
    """
    factor = 10.0 ** -precision
    coords, idx, lat, lon = [], 0, 0, 0
    while idx < len(encoded):
        for is_lon in (False, True):
            shift, result = 0, 0
            while True:
                b = ord(encoded[idx]) - 63
                idx += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if is_lon:
                lon += delta
            else:
                lat += delta
        coords.append((lon * factor, lat * factor))
    return coords


def extract_motis_geometry(data) -> Optional[List[Tuple[float, float]]]:
    """Concatenate decoded legGeometry polylines from a MOTIS itinerary,
    a raw /plan response, or a list of legs. Returns None if not found."""
    if isinstance(data, dict):
        if 'legs' in data:                        # itinerary object
            legs = data['legs']
        elif 'itineraries' in data and data['itineraries']:
            legs = data['itineraries'][0]['legs']  # raw plan response
        else:
            return None
    elif isinstance(data, list) and data and isinstance(data[0], dict) \
            and 'legGeometry' in data[0]:
        legs = data
    else:
        return None
    coords: List[Tuple[float, float]] = []
    for leg in legs:
        geom = leg.get('legGeometry')
        if not geom or not geom.get('points'):
            continue
        pts = decode_polyline(geom['points'], int(geom.get('precision', 7)))
        # avoid duplicated joint point between consecutive legs
        if coords and pts and coords[-1] == pts[0]:
            pts = pts[1:]
        coords.extend(pts)
    return coords if len(coords) >= 2 else None


# ── OSM rail-network routing (Overpass) ──────────────────────────────────────
#
# Downloads railway ways in a corridor around the station chain, builds a
# graph, and runs shortest-path between consecutive stations. Result: the
# route hugs the actual tracks. One Overpass request per route, cached on
# disk next to the stations file.

OVERPASS_URL = 'https://overpass-api.de/api/interpreter'
OSM_BUFFER_KM = 10.0          # corridor half-width around station chain
RAIL_REGEX = '^(rail|light_rail|narrow_gauge)$'
THIN_ABOVE = 15000            # thin geometry if more points than this
THIN_SPACING_M = 25.0


def _haversine_m(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    R = 6371000.0
    la1, la2 = math.radians(a[1]), math.radians(b[1])
    dla = la2 - la1
    dlo = math.radians(b[0] - a[0])
    h = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def _overpass_fetch(stations: List[dict], buffer_km: float,
                    cache_path: Path) -> dict:
    coords = ','.join(f'{s["lat"]:.5f},{s["lon"]:.5f}' for s in stations)
    query = (f'[out:json][timeout:180];'
             f'way["railway"~"{RAIL_REGEX}"]'
             f'(around:{int(buffer_km * 1000)},{coords});'
             f'out geom;')
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding='utf-8'))
        if cached.get('query') == query:
            print(f'Using cached OSM rail data ({cache_path.name}).')
            return cached['response']
    print(f'Fetching rail network from Overpass '
          f'(corridor ±{buffer_km:g} km, may take a minute)...')
    import urllib.parse
    import urllib.request
    req = urllib.request.Request(
        OVERPASS_URL,
        data=urllib.parse.urlencode({'data': query}).encode(),
        headers={'User-Agent': 'route_map_intro/1.0'},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        response = json.loads(resp.read().decode('utf-8'))
    cache_path.write_text(json.dumps({'query': query, 'response': response}),
                          encoding='utf-8')
    print(f'  {len(response.get("elements", []))} ways fetched '
          f'(cached → {cache_path.name}).')
    return response


def _build_rail_graph(overpass: dict):
    """nodes: id → (lon, lat); adj: id → [(neighbour_id, dist_m), ...]"""
    nodes: dict = {}
    adj: dict = {}
    for el in overpass.get('elements', []):
        if el.get('type') != 'way':
            continue
        ids = el.get('nodes') or []
        geom = el.get('geometry') or []
        if len(ids) != len(geom) or len(ids) < 2:
            continue
        for nid, g in zip(ids, geom):
            nodes[nid] = (g['lon'], g['lat'])
        for a, b in zip(ids, ids[1:]):
            d = _haversine_m(nodes[a], nodes[b])
            adj.setdefault(a, []).append((b, d))
            adj.setdefault(b, []).append((a, d))
    return nodes, adj


def _nearest_node(nodes: dict, pt: Tuple[float, float]):
    best, best_d = None, float('inf')
    for nid, c in nodes.items():
        # cheap pre-filter before exact haversine
        if abs(c[1] - pt[1]) > 0.05 or abs(c[0] - pt[0]) > 0.1:
            continue
        d = _haversine_m(c, pt)
        if d < best_d:
            best, best_d = nid, d
    if best is None:                      # nothing within pre-filter box
        for nid, c in nodes.items():
            d = _haversine_m(c, pt)
            if d < best_d:
                best, best_d = nid, d
    return best, best_d


def _dijkstra(nodes: dict, adj: dict, src, dst) -> Optional[list]:
    import heapq
    dist = {src: 0.0}
    prev: dict = {}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            break
        if d > dist.get(u, float('inf')):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, float('inf')):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if dst not in dist:
        return None
    path, u = [dst], dst
    while u != src:
        u = prev[u]
        path.append(u)
    path.reverse()
    return [nodes[n] for n in path]


def _thin(coords: List[Tuple[float, float]],
          min_spacing_m: float) -> List[Tuple[float, float]]:
    if len(coords) <= THIN_ABOVE:
        return coords
    out = [coords[0]]
    for c in coords[1:-1]:
        if _haversine_m(out[-1], c) >= min_spacing_m:
            out.append(c)
    out.append(coords[-1])
    return out


def osm_rail_geometry(stations: List[dict], buffer_km: float,
                      cache_path: Path) -> Optional[List[Tuple[float, float]]]:
    """Route along actual OSM railway tracks between consecutive stations.
    Returns None if the network could not be fetched at all."""
    try:
        overpass = _overpass_fetch(stations, buffer_km, cache_path)
    except Exception as e:
        print(f'  Overpass fetch failed ({e}) — cannot snap to railways.')
        return None
    nodes, adj = _build_rail_graph(overpass)
    if not nodes:
        print('  No railway ways found in corridor.')
        return None
    print(f'  Rail graph: {len(nodes)} nodes.')

    snapped = []
    for s in stations:
        nid, d = _nearest_node(nodes, (s['lon'], s['lat']))
        if d > 3000:
            print(f'  Warning: "{s["name"]}" snapped {d/1000:.1f} km away '
                  f'from nearest track.')
        snapped.append(nid)

    route: List[Tuple[float, float]] = []
    for i in range(len(stations) - 1):
        leg = _dijkstra(nodes, adj, snapped[i], snapped[i + 1])
        if leg is None:
            print(f'  No rail path {stations[i]["name"]} → '
                  f'{stations[i+1]["name"]} — using straight segment '
                  f'(try a larger --osm-buffer-km).')
            leg = [(stations[i]['lon'], stations[i]['lat']),
                   (stations[i+1]['lon'], stations[i+1]['lat'])]
        if route and leg and route[-1] == leg[0]:
            leg = leg[1:]
        route.extend(leg)
    route = _thin(route, THIN_SPACING_M)
    print(f'  Rail-following route: {len(route)} points.')
    return route if len(route) >= 2 else None


def load_geometry(path: Optional[Path],
                  stations: List[dict],
                  stations_raw=None,
                  use_osm: bool = True,
                  osm_buffer_km: float = OSM_BUFFER_KM,
                  cache_path: Optional[Path] = None) -> List[Tuple[float, float]]:
    """Return route as [(lon, lat), ...].

    Priority: --geometry file > `route_geometry` embedded in the stations
    JSON > OSM rail-network routing > straight segments between stations.
    """
    if path is None:
        if isinstance(stations_raw, dict):
            embedded = stations_raw.get('route_geometry')
            if embedded:
                if isinstance(embedded, str):          # encoded polyline
                    return decode_polyline(embedded)
                return [tuple(c[:2]) for c in embedded]  # [[lon,lat],...]
        if use_osm:
            osm = osm_rail_geometry(
                stations, osm_buffer_km,
                cache_path or Path('osm_rail_cache.json'))
            if osm:
                return osm
        print('No route geometry — falling back to straight segments '
              'between stations.')
        return [(s['lon'], s['lat']) for s in stations]
    data = json.loads(path.read_text(encoding='utf-8'))
    motis = extract_motis_geometry(data)
    if motis:
        return motis
    # GeoJSON Feature / FeatureCollection / bare geometry
    if isinstance(data, dict):
        if data.get('type') == 'FeatureCollection':
            data = data['features'][0]
        if data.get('type') == 'Feature':
            data = data['geometry']
        if data.get('type') == 'LineString':
            return [tuple(c[:2]) for c in data['coordinates']]
        if data.get('type') == 'MultiLineString':
            return [tuple(c[:2]) for line in data['coordinates'] for c in line]
        raise SystemExit(f'Unsupported GeoJSON geometry in {path}')
    if isinstance(data, list):  # [[lon,lat],...]
        return [tuple(c[:2]) for c in data]
    raise SystemExit(f'Unrecognised geometry file: {path}')


# ── Geo helpers ───────────────────────────────────────────────────────────────

def bbox_of(coords: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return min(lons), min(lats), max(lons), max(lats)


def expand_bbox_km(bbox, radius_km: float):
    """Square bbox of ~radius_km half-width around the bbox centre."""
    w, s, e, n = bbox
    clat = (s + n) / 2.0
    clon = (w + e) / 2.0
    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * max(0.2, math.cos(math.radians(clat))))
    return clon - dlon, max(-85, clat - dlat), clon + dlon, min(85, clat + dlat)


# ── HTML generation ───────────────────────────────────────────────────────────

def build_html(stations: List[dict], route: List[Tuple[float, float]],
               width: int, height: int, fps: int) -> str:
    n_hold_wide = round(DUR_HOLD_WIDE * fps)
    n_zoom = round(DUR_ZOOM * fps)
    n_pause = round(DUR_PAUSE * fps)
    n_draw = round(DUR_DRAW * fps)
    n_hold_end = round(DUR_HOLD_END * fps)

    route_bbox = bbox_of(route)
    wide_bbox = expand_bbox_km(route_bbox, WIDE_RADIUS_KM)

    config = {
        'stations': stations,
        'route': [list(c) for c in route],
        'routeBbox': route_bbox,
        'wideBbox': wide_bbox,
        'endPadding': END_PADDING_PX,
        'zoomBackoff': END_ZOOM_BACKOFF,
        'frames': {
            'holdWide': n_hold_wide,
            'zoom': n_zoom,
            'pause': n_pause,
            'draw': n_draw,
            'holdEnd': n_hold_end,
        },
        'colors': {
            'route': ROUTE_COLOR,
            'casing': ROUTE_CASING,
            'dot': DOT_COLOR,
            'dotStroke': DOT_STROKE,
        },
    }

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="{MAPLIBRE_JS}"></script>
<link href="{MAPLIBRE_CSS}" rel="stylesheet">
<style>
  html, body {{ margin:0; padding:0; }}
  #map {{ width:{width}px; height:{height}px; }}
  .maplibregl-ctrl {{ display:none !important; }}
</style>
</head>
<body>
<div id="map"></div>
<script>
const CFG = {json.dumps(config)};
const F = CFG.frames;
const TOTAL_FRAMES = F.holdWide + F.zoom + F.pause + F.draw + F.holdEnd;

// ── helpers ──────────────────────────────────────────────────────────────────
const easeInOutCubic = t => t < 0.5 ? 4*t*t*t : 1 - Math.pow(-2*t + 2, 3)/2;

function haversineKm(a, b) {{
  const R = 6371, toR = Math.PI/180;
  const dLat = (b[1]-a[1])*toR, dLon = (b[0]-a[0])*toR;
  const h = Math.sin(dLat/2)**2 +
            Math.cos(a[1]*toR)*Math.cos(b[1]*toR)*Math.sin(dLon/2)**2;
  return 2*R*Math.asin(Math.sqrt(h));
}}

// cumulative distances along route
const cum = [0];
for (let i = 1; i < CFG.route.length; i++)
  cum.push(cum[i-1] + haversineKm(CFG.route[i-1], CFG.route[i]));
const totalKm = cum[cum.length-1] || 1;

// fraction along route at which each station is "reached"
// (nearest route vertex — good enough for reveal timing)
const stationFrac = CFG.stations.map(s => {{
  let best = 0, bestD = Infinity;
  for (let i = 0; i < CFG.route.length; i++) {{
    const d = haversineKm([s.lon, s.lat], CFG.route[i]);
    if (d < bestD) {{ bestD = d; best = i; }}
  }}
  return cum[best] / totalKm;
}});

function partialRoute(p) {{
  // coordinates of the route up to fraction p of total length
  const target = p * totalKm;
  const out = [CFG.route[0]];
  for (let i = 1; i < CFG.route.length; i++) {{
    if (cum[i] <= target) {{ out.push(CFG.route[i]); continue; }}
    const seg = cum[i] - cum[i-1];
    const f = seg > 0 ? (target - cum[i-1]) / seg : 0;
    if (f > 0) {{
      const a = CFG.route[i-1], b = CFG.route[i];
      out.push([a[0] + (b[0]-a[0])*f, a[1] + (b[1]-a[1])*f]);
    }}
    break;
  }}
  return out.length > 1 ? out : [out[0], out[0]];
}}

// ── map setup ────────────────────────────────────────────────────────────────
const map = new maplibregl.Map({{
  container: 'map',
  style: '{MAP_STYLE_URL}',
  interactive: false,
  attributionControl: false,
  fadeDuration: 0,          // no tile cross-fade → clean frame captures
}});

let camStart = null, camEnd = null;
window._ready = false;

map.on('load', () => {{
  const [w0,s0,e0,n0] = CFG.wideBbox;
  const [w1,s1,e1,n1] = CFG.routeBbox;
  camStart = map.cameraForBounds([[w0,s0],[e0,n0]], {{padding: 0}});
  camEnd   = map.cameraForBounds([[w1,s1],[e1,n1]], {{padding: CFG.endPadding}});
  camEnd.zoom -= CFG.zoomBackoff;

  map.addSource('route', {{type:'geojson',
    data: {{type:'Feature', geometry:{{type:'LineString', coordinates: []}}}}}});
  map.addSource('stationsVisible', {{type:'geojson',
    data: {{type:'FeatureCollection', features: []}}}});

  map.addLayer({{id:'route-casing', type:'line', source:'route',
    paint: {{'line-color': CFG.colors.casing, 'line-width': 9,
             'line-opacity': 0.9}},
    layout: {{'line-cap':'round','line-join':'round'}}}});
  map.addLayer({{id:'route-line', type:'line', source:'route',
    paint: {{'line-color': CFG.colors.route, 'line-width': 5}},
    layout: {{'line-cap':'round','line-join':'round'}}}});
  map.addLayer({{id:'station-dots', type:'circle', source:'stationsVisible',
    paint: {{'circle-radius': ['case', ['get','endpoint'], 8, 5.5],
             'circle-color': CFG.colors.dot,
             'circle-stroke-color': CFG.colors.dotStroke,
             'circle-stroke-width': 2.5}}}});
  map.addLayer({{id:'station-labels', type:'symbol', source:'stationsVisible',
    layout: {{'text-field': ['get','name'],
              'text-size': ['case', ['get','endpoint'], 20, 15],
              'text-offset': [0, 1.1],
              'text-anchor': 'top',
              'text-font': ['Noto Sans Bold'],
              'text-allow-overlap': true,
              'text-ignore-placement': true}},
    paint: {{'text-color': '#1a1a1a',
             'text-halo-color': '#ffffff', 'text-halo-width': 2}}}});

  map.jumpTo(camStart);
  map.once('idle', () => {{ window._ready = true; }});
}});

function waitTiles() {{
  return new Promise(res => {{
    if (map.loaded() && map.areTilesLoaded()) return res();
    const t = setTimeout(res, 4000);          // hard cap per frame
    map.once('idle', () => {{ clearTimeout(t); res(); }});
  }});
}}

function setStations(p) {{
  const eps = 1e-6;
  const feats = CFG.stations
    .filter((s, i) => stationFrac[i] <= p + eps)
    .map((s, _, arr) => ({{
      type:'Feature',
      geometry: {{type:'Point', coordinates:[s.lon, s.lat]}},
      properties: {{name: s.name,
                    endpoint: s === CFG.stations[0] ||
                              s === CFG.stations[CFG.stations.length-1]}}
    }}));
  map.getSource('stationsVisible').setData(
    {{type:'FeatureCollection', features: feats}});
}}

// ── deterministic frame stepping ─────────────────────────────────────────────
window.renderFrame = async function(i) {{
  let f = i;
  if (f < F.holdWide) {{
    map.jumpTo(camStart);
  }} else if ((f -= F.holdWide) < F.zoom) {{
    const t = easeInOutCubic(F.zoom > 1 ? f / (F.zoom - 1) : 1);
    // interpolate in mercator space + zoom for a natural fly feel
    const a = maplibregl.MercatorCoordinate.fromLngLat(camStart.center);
    const b = maplibregl.MercatorCoordinate.fromLngLat(camEnd.center);
    const m = new maplibregl.MercatorCoordinate(
      a.x + (b.x - a.x)*t, a.y + (b.y - a.y)*t, 0);
    map.jumpTo({{center: m.toLngLat(),
                 zoom: camStart.zoom + (camEnd.zoom - camStart.zoom)*t}});
  }} else if ((f -= F.zoom) < F.pause) {{
    map.jumpTo(camEnd);
  }} else if ((f -= F.pause) < F.draw) {{
    map.jumpTo(camEnd);
    const t = easeInOutCubic(F.draw > 1 ? f / (F.draw - 1) : 1);
    map.getSource('route').setData({{type:'Feature',
      geometry:{{type:'LineString', coordinates: partialRoute(t)}}}});
    setStations(t);
  }} else {{
    map.jumpTo(camEnd);
    map.getSource('route').setData({{type:'Feature',
      geometry:{{type:'LineString', coordinates: CFG.route}}}});
    setStations(1);
  }}
  map.triggerRepaint();
  await waitTiles();
  return true;
}};

window.totalFrames = () => TOTAL_FRAMES;
</script>
</body>
</html>
"""


# ── Rendering ────────────────────────────────────────────────────────────────

def _fps_to_float(fps: "int | str") -> float:
    """Parse '30000/1001', '30', or 30 → float."""
    s = str(fps)
    if '/' in s:
        num, den = s.split('/', 1)
        return int(num) / int(den)
    return float(s)


def render(html: str, out_path: Path, width: int, height: int,
           fps: "int | str" = DEFAULT_FPS) -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise SystemExit('playwright not installed:\n'
                         '  pip install playwright && playwright install chromium')

    if shutil.which('ffmpeg') is None:
        raise SystemExit('ffmpeg not found on PATH.')

    with tempfile.TemporaryDirectory(prefix='route_map_') as tmp:
        tmp = Path(tmp)
        html_file = tmp / 'map.html'
        html_file.write_text(html, encoding='utf-8')
        frames_dir = tmp / 'frames'
        frames_dir.mkdir()

        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=['--force-color-profile=srgb'])
            page = browser.new_page(viewport={'width': width, 'height': height},
                                    device_scale_factor=1)
            page.goto(html_file.as_uri())
            page.wait_for_function('window._ready === true', timeout=60_000)

            _fps_num = _fps_to_float(fps)
            total = page.evaluate('totalFrames()')
            print(f'Rendering {total} frames at {fps} fps '
                  f'({total / _fps_num:.1f} s of video)...')
            for i in range(total):
                page.evaluate(f'renderFrame({i})')
                page.screenshot(path=str(frames_dir / f'{i:05d}.png'))
                if (i + 1) % int(round(_fps_num)) == 0 or i == total - 1:
                    print(f'  frame {i + 1}/{total}')
            browser.close()

        print('Encoding with ffmpeg...')
        subprocess.run(
            ['ffmpeg', '-y', '-loglevel', 'error',
             '-framerate', str(fps),
             '-i', str(frames_dir / '%05d.png'),
             '-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=44100',
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
             '-r', str(fps),
             '-c:a', 'aac', '-shortest',
             str(out_path)],
            check=True,
        )
    print(f'Done → {out_path}')


# ── CLI ──────────────────────────────────────────────────────────────────────

def generate_route_map_intro_clip(
    timeline_path: Path,
    output_path: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: "int | str" = DEFAULT_FPS,
    use_osm: bool = True,
    osm_buffer_km: float = OSM_BUFFER_KM,
) -> Path:
    """
    Generate an animated route map intro clip from a station_timeline.json file.

    Stations are read from the ``timeline`` list in the JSON (each entry must
    have ``station``, ``lat``, and ``lon`` keys — as produced by
    station_detector.save_timeline).  Route geometry is derived from OSM rail
    routing (or straight segments as a fallback); an OSM query cache is stored
    next to the timeline file as ``osm_rail_cache.json``.

    Returns ``output_path`` on success.
    """
    print(f'Generating route map intro from {timeline_path.name}...')
    stations, raw = load_stations(timeline_path)
    cache = timeline_path.parent / 'osm_rail_cache.json'
    route = load_geometry(
        None, stations,
        stations_raw=raw,
        use_osm=use_osm,
        osm_buffer_km=osm_buffer_km,
        cache_path=cache,
    )
    print(f'  {len(stations)} stations, {len(route)} route points.')
    # fps may be an exact fraction string like '30000/1001' or a plain int.
    # build_html needs an integer frame count, render() needs the raw string
    # so ffmpeg encodes with the identical timebase as the source video.
    fps_float  = _fps_to_float(fps)
    fps_int    = int(round(fps_float))
    html = build_html(stations, route, width, height, fps_int)
    render(html, output_path, width, height, fps)
    return output_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument('--stations', '-s', required=True, type=Path,
                   help='Stations JSON (route_transit.py --output format)')
    p.add_argument('--geometry', '-g', type=Path,
                   help='Optional route geometry: raw MOTIS itinerary/plan '
                        'JSON (legGeometry decoded automatically), GeoJSON '
                        'LineString, or [[lon,lat],...]. If omitted, a '
                        '`route_geometry` key embedded in the stations JSON '
                        'is used; otherwise straight segments.')
    p.add_argument('--output', '-o', type=Path, default=Path('route_intro.mp4'))
    p.add_argument('--html-only', type=Path, metavar='FILE',
                   help='Only write the animation HTML (open in a browser and '
                        'call renderFrame(i) in the console to debug)')
    p.add_argument('--no-osm', action='store_true',
                   help='Disable OSM rail-network routing fallback')
    p.add_argument('--osm-buffer-km', type=float, default=OSM_BUFFER_KM,
                   help='Corridor half-width for the Overpass rail query '
                        f'(default {OSM_BUFFER_KM:g} km)')
    p.add_argument('--width', type=int, default=DEFAULT_WIDTH)
    p.add_argument('--height', type=int, default=DEFAULT_HEIGHT)
    p.add_argument('--fps', type=int, default=DEFAULT_FPS)
    args = p.parse_args()

    stations, raw = load_stations(args.stations)
    cache = args.stations.with_suffix('.rail_cache.json')
    route = load_geometry(args.geometry, stations, stations_raw=raw,
                          use_osm=not args.no_osm,
                          osm_buffer_km=args.osm_buffer_km,
                          cache_path=cache)
    print(f'{len(stations)} stations, route with {len(route)} points.')

    html = build_html(stations, route, args.width, args.height, args.fps)

    if args.html_only:
        args.html_only.write_text(html, encoding='utf-8')
        print(f'HTML written → {args.html_only}')
        return

    render(html, args.output, args.width, args.height, args.fps)


if __name__ == '__main__':
    main()