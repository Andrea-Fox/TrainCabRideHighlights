#!/usr/bin/env python3
"""
station_detector.py — map each route station to a timestamp in the video

Strategy
--------
1. Detect stops from the speed dip curve computed in speed_estimator.py
   (optical-flow-based relative speed, dips classified as real stations via
   a Places365 platform check) — this is the primary and most reliable stop
   source; stationary-frame clustering and pre-computed timestamps are only
   used as fallbacks if it's unavailable.
2. Compute each station's EXPECTED time in the video. Preference order:
     a. expected_video_offset_sec, if present on the station dict — this is
        real schedule-derived timing from route_transit.py's matched trip
        (actual per-station arrival/departure times from a real train,
        already adjusted for dwell time per the continuous_video setting).
        This is by far the most accurate source when available.
     b. scheduled_min — a coarser fraction-of-journey figure (either from
        older route_stations.py output, or a uniform-spacing fallback).
     c. Haversine distance fractions, as a last resort.
3. Align detected stops to stations with a dynamic-programming sequence
   alignment (see _dp_align_stops_to_stations) rather than a greedy
   nearest-with-cutoff search: every stop can MATCH the next station (cost =
   |detected − expected|), or either side can be SKIPPED (a stop skip costs
   less for a low-confidence detection — see _stop_confidence — a station
   skip means the train passed through or drifted too far to place
   confidently). Considering all stops/stations jointly like this lets a
   whole run of stops match even when every individual diff is a few
   minutes off (e.g. after a schedule/dwell-cut drift), as long as it's
   cheaper than the skip alternative — a single fixed absolute-time cutoff
   would otherwise reject every one of them.
4. Every DP match becomes a timeline anchor directly (using the stop's own
   detected time) — interpolate timestamps for all unmatched stations
   between the nearest anchors on each side.
5. Report any mismatch so the user can tune thresholds.

Usage
-----
    python station_detector.py --project ~/train_highlights_data/MY_VIDEO
"""

import argparse
import cv2
import glob
import json
import math
import numpy as np
from pathlib import Path
from typing import Optional

try:
    from speed_estimator import PLATFORM_SCORE_THRESH
except Exception:
    PLATFORM_SCORE_THRESH = 0.40   # keep in sync with speed_estimator.py's default


# ── Tuneable parameters ───────────────────────────────────────────────────────

OPTICAL_FLOW_THRESH = 0.5   # absolute fallback if percentile mode disabled
STATIONARY_PERCENTILE = 15  # frames in the bottom N% of smoothed flow = candidate stationary
FLOW_SMOOTH_WINDOW  = 5     # rolling-median window (frames) to suppress jitter
MIN_STOP_FRAMES     = 5     # min consecutive stationary frames = a real stop (~15 s at 3 s/frame)
MERGE_GAP_SEC       = 60    # merge two stop-clusters if gap < this
IGNORE_START_SEC    = 0     # ignore stops near video start (intro)
IGNORE_END_SEC      = 0     # ignore stops near video end (outro)

# Floor for the DP alignment's skip cost (see _match_stops_to_stations /
# SKIP_COST_GAP_FRACTION): a stop-to-station match cheaper than this is
# always preferred over leaving either side unmatched, regardless of how
# small the route's own average inter-station gap is.
RELIABLE_MATCH_TOLERANCE_SEC = 60


# ── Haversine distance ────────────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi  = math.radians(lat2 - lat1)
    dlam  = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))


def _cumulative_distances(station_dicts: list[dict]) -> list[float]:
    """
    Return cumulative distance in km from the origin for each station.
    Stations without coordinates are spaced uniformly between neighbours.
    """
    n    = len(station_dicts)
    dists = [0.0] * n

    # First pass: compute distances where coords are available
    raw = [None] * n          # distance from previous to this station, or None
    raw[0] = 0.0
    for i in range(1, n):
        a = station_dicts[i-1]
        b = station_dicts[i]
        if (a.get('lat') and a.get('lon') and b.get('lat') and b.get('lon')):
            raw[i] = _haversine_km(a['lat'], a['lon'], b['lat'], b['lon'])

    # Second pass: fill None gaps by uniform interpolation
    # Find runs of None and fill them
    i = 1
    while i < n:
        if raw[i] is None:
            # Find end of the None run
            j = i
            while j < n and raw[j] is None:
                j += 1
            # We need total distance from i-1 to j (if j < n, use known)
            # If j == n, we can't know — use average of known gaps
            known = [r for r in raw if r is not None]
            avg   = sum(known) / len(known) if known else 10.0
            span  = j - i + 1
            for k in range(i, j):
                raw[k] = avg
            if j < n and raw[j] is None:
                raw[j] = avg
            i = j
        else:
            i += 1

    # Accumulate
    for i in range(1, n):
        dists[i] = dists[i-1] + (raw[i] or 0.0)

    return dists


def _distance_fractions(station_dicts: list[dict]) -> list[float]:
    """
    Return the fractional position (0.0–1.0) of each station along the route
    based on cumulative Haversine distances.
    """
    dists = _cumulative_distances(station_dicts)
    total = dists[-1]
    if total == 0:
        n = len(dists)
        return [i / (n-1) for i in range(n)] if n > 1 else [0.0]
    return [d / total for d in dists]


# ── Optical flow / stationary detection ──────────────────────────────────────

def _compute_flow(frames: list[dict], thresh: float = OPTICAL_FLOW_THRESH) -> list[dict]:
    """
    Compute per-frame optical-flow magnitude.
    Sets 'flow' on every frame but does NOT set 'is_stationary' yet
    (that is done by _apply_adaptive_threshold after smoothing).
    """
    print('  Computing optical flow ...')
    prev_gray = None
    for rec in frames:
        img = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (320, 180))
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, img, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
            magnitude = float(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2).mean())
        else:
            magnitude = 0.0
        rec['flow'] = magnitude
        prev_gray = img
    return frames


def _apply_adaptive_threshold(
    frames: list[dict],
    stationary_percentile: float = STATIONARY_PERCENTILE,
    smooth_window: int           = FLOW_SMOOTH_WINDOW,
) -> list[dict]:
    """
    Mark frames as stationary using an adaptive, video-relative threshold.

    Steps:
    1. Smooth the raw flow signal with a rolling median (kills single-frame jitter
       from camera vibration while stopped, and from sudden bright reflections).
    2. Compute the Nth percentile of the *smoothed* signal across the whole video.
       Frames at or below that value are marked stationary.

    This is far more robust than a hard threshold: a shaky handheld camera at a
    station will have higher absolute flow than a tripod, but the station frames
    will still be in the bottom N% of *that video's* distribution.
    """
    flows  = np.array([r['flow'] for r in frames], dtype=float)

    # Rolling median — pad edges with edge values
    half = smooth_window // 2
    padded  = np.pad(flows, half, mode='edge')
    smoothed = np.array([
        float(np.median(padded[i : i + smooth_window]))
        for i in range(len(flows))
    ])

    threshold = float(np.percentile(smoothed, stationary_percentile))
    print(f'  Flow adaptive threshold: {threshold:.3f}  '
          f'(bottom {stationary_percentile}th percentile of smoothed flow)')

    for rec, sm in zip(frames, smoothed):
        rec['flow_smooth']   = float(sm)
        rec['is_stationary'] = sm <= threshold

    n = sum(r['is_stationary'] for r in frames)
    print(f'  Stationary frames: {n}/{len(frames)}')
    return frames


# ── Stop event clustering ─────────────────────────────────────────────────────

def _find_stop_events(
    frames: list[dict],
    min_stop_frames: int,
    merge_gap_sec: float,
    ignore_start_sec: float,
    ignore_end_sec: float,
) -> list[dict]:
    """Cluster consecutive stationary frames into stop events."""
    video_end = frames[-1]['timestamp'] if frames else 0
    interval  = frames[1]['timestamp'] - frames[0]['timestamp'] if len(frames) > 1 else 3

    # Raw runs
    runs: list[dict] = []
    run_start = None
    for rec in frames:
        if rec['is_stationary']:
            if run_start is None:
                run_start = rec['timestamp']
            run_end = rec['timestamp']
        else:
            if run_start is not None:
                runs.append({'start_sec': run_start, 'end_sec': run_end})
                run_start = None
    if run_start is not None:
        runs.append({'start_sec': run_start, 'end_sec': frames[-1]['timestamp']})

    # Merge nearby runs
    merged: list[dict] = []
    for run in runs:
        if merged and (run['start_sec'] - merged[-1]['end_sec']) <= merge_gap_sec:
            merged[-1]['end_sec'] = run['end_sec']
        else:
            merged.append(dict(run))

    # Filter
    min_dur = min_stop_frames * interval
    stops: list[dict] = []
    for ev in merged:
        dur = ev['end_sec'] - ev['start_sec']
        if dur < min_dur:
            continue
        if ev['start_sec'] < ignore_start_sec:
            continue
        if ev['end_sec'] > video_end - ignore_end_sec:
            continue
        ev['mid_sec']  = (ev['start_sec'] + ev['end_sec']) / 2
        ev['n_frames'] = int(dur / interval) + 1
        stops.append(ev)

    return stops


# ── Expected-time helper ──────────────────────────────────────────────────────

def _expected_offsets_sec(
    station_dicts: list[dict], video_duration_sec: float
) -> tuple[list[float], str]:
    """
    Return the expected time (in seconds into the video) of each station,
    plus a label describing which data source was used — in preference order:

      1. 'expected_video_offset_sec' — real schedule-derived timing from
         route_transit.py's matched real trip (actual arrival/departure
         times of a specific real train whose duration matched the video,
         already adjusted for dwell time if applicable). By far the most
         accurate source: it reflects genuine variation in travel speed
         between stations, not a naive linear assumption.
      2. 'scheduled_min' — a coarser fraction-of-journey figure (from older
         route_stations.py output, or a uniform-spacing fallback if no real
         data was available at all).
      3. Haversine distance fractions, as a last resort when neither of the
         above is present.

    Returns (offsets_in_seconds, source_label).
    """
    if all(isinstance(s, dict) and s.get('expected_video_offset_sec') is not None
           for s in station_dicts):
        offsets = [float(s['expected_video_offset_sec']) for s in station_dicts]
        print('  Using real schedule-derived timing (expected_video_offset_sec) '
              'from route_transit.py — most accurate source available.')
        return offsets, 'schedule'

    if all(isinstance(s, dict) and s.get('scheduled_min') is not None for s in station_dicts):
        times = [s['scheduled_min'] for s in station_dicts]
        total = times[-1] - times[0]
        if total > 0:
            fracs = [(t - times[0]) / total for t in times]
            print('  expected_video_offset_sec not found on all stations — '
                  'falling back to scheduled_min fractions.')
            return [f * video_duration_sec for f in fracs], 'scheduled_min'

    print('  No schedule data found — falling back to distance fractions.')
    fracs = _distance_fractions(station_dicts)
    return [f * video_duration_sec for f in fracs], 'distance'


# ── Stop → station matching (DP-based sequence alignment) ────────────────────

SKIP_COST_GAP_FRACTION = 0.6
# Skip cost (paid for either an unmatched stop or an unmatched station) is
# max(match_tolerance_sec, average inter-station gap * this fraction) — see
# _match_stops_to_stations. Scaling with the route's own average gap keeps
# the alignment meaningful across routes of very different lengths/stop
# densities, while match_tolerance_sec acts as a floor for short/dense routes.

CONF_MIN = 0.5
CONF_MAX = 2.0


def _stop_confidence(stop: dict) -> float:
    """
    How much to trust that a detected stop is a real station, from the
    speed-dip depth and Places365 platform score computed in
    speed_estimator.py. Scales that stop's skip cost in the DP alignment: a
    deep dip with a strong platform match is expensive to leave unmatched
    (almost certainly a real station the timetable estimate missed or
    drifted on), while a stop that barely cleared the station-classification
    threshold is cheap to drop as a false positive if no station lines up.
    Missing/unavailable fields (e.g. stops came from a fallback detector)
    default to neutral confidence (1.0).
    """
    factors = []
    plat = stop.get('platform_score')
    if plat is not None and PLATFORM_SCORE_THRESH:
        factors.append(plat / PLATFORM_SCORE_THRESH)
    depth = stop.get('min_speed')
    if depth is not None:
        factors.append(1.0 - depth)  # deeper dip (lower min_speed) -> higher confidence
    if not factors:
        return 1.0
    return min(CONF_MAX, max(CONF_MIN, sum(factors) / len(factors)))


def _dp_align_stops_to_stations(
    stop_times: list[float],
    expected: list[Optional[float]],
    matchable: list[bool],
    stop_skip_costs: list[float],
    station_skip_cost: float,
) -> dict[int, int]:
    """
    Order-preserving (monotonic) alignment between detected stops and
    stations, minimizing total cost via dynamic programming — a sequence
    alignment (a la Needleman-Wunsch), not a greedy nearest-with-cutoff
    search. At each step, the next stop can either:
      - MATCH the next station (cost = |detected time - expected time|), or
      - be SKIPPED (a false positive / signal hold - cost = its own entry in
        stop_skip_costs), or
      - the next STATION can be left with no stop (train passed through, or
        no nearby detection - cost = station_skip_cost).

    Returns {stop_index: station_index}.
    """
    n_stops, n_stations = len(stop_times), len(expected)
    dp   = [[0.0] * (n_stations + 1) for _ in range(n_stops + 1)]
    move = [[''] * (n_stations + 1) for _ in range(n_stops + 1)]

    for i in range(1, n_stops + 1):
        dp[i][0] = dp[i - 1][0] + stop_skip_costs[i - 1]
        move[i][0] = 'stop'
    for j in range(1, n_stations + 1):
        dp[0][j] = dp[0][j - 1] + station_skip_cost
        move[0][j] = 'station'

    for i in range(1, n_stops + 1):
        for j in range(1, n_stations + 1):
            best, best_move = dp[i - 1][j] + stop_skip_costs[i - 1], 'stop'
            cand = dp[i][j - 1] + station_skip_cost
            if cand < best:
                best, best_move = cand, 'station'
            if matchable[j - 1] and expected[j - 1] is not None:
                cand = dp[i - 1][j - 1] + abs(stop_times[i - 1] - expected[j - 1])
                if cand < best:
                    best, best_move = cand, 'match'
            dp[i][j], move[i][j] = best, best_move

    assignments: dict[int, int] = {}
    i, j = n_stops, n_stations
    while i > 0 or j > 0:
        m = move[i][j]
        if m == 'match':
            assignments[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif m == 'stop':
            i -= 1
        else:
            j -= 1
    return assignments


def _reanchor_expected(
    expected: list[Optional[float]],
    assignments: dict[int, int],
    stop_times: list[float],
) -> list[Optional[float]]:
    """
    Correct 'expected' offsets using a first-pass alignment's own matches as
    ground truth: at each matched station the residual (detected time -
    expected time) is exact; residuals for stations between two matches are
    linearly interpolated, and stations outside the outermost matches reuse
    the nearest one's residual. Re-running the DP against these corrected
    offsets (see use_gap_matching in _match_stops_to_stations) is what makes
    matching robust to a systematic drift - e.g. a dwell cut shifting every
    later station's absolute expected time by roughly the same amount - the
    piecewise correction absorbs that drift so the second pass compares
    against realistic times instead of the raw schedule estimate.
    """
    anchors = sorted(
        (
            (stn_i, stop_times[stop_i] - expected[stn_i])
            for stop_i, stn_i in assignments.items() if expected[stn_i] is not None
        ),
        key=lambda a: a[0],
    )
    if not anchors:
        return expected

    corrected = list(expected)
    for j, e in enumerate(expected):
        if e is None:
            continue
        prev = max((a for a in anchors if a[0] <= j), key=lambda a: a[0], default=None)
        nxt  = min((a for a in anchors if a[0] >= j), key=lambda a: a[0], default=None)
        if prev and nxt and prev[0] != nxt[0]:
            frac = (j - prev[0]) / (nxt[0] - prev[0])
            residual = prev[1] + frac * (nxt[1] - prev[1])
        elif prev:
            residual = prev[1]
        elif nxt:
            residual = nxt[1]
        else:
            residual = 0.0
        corrected[j] = e + residual
    return corrected


def _match_stops_to_stations(
    stops: list[dict],
    station_dicts: list[dict],
    video_duration_sec: float,
    match_tolerance_sec: float,
    use_gap_matching: bool = False,
) -> tuple[dict[int, int], list[float], str]:
    """
    Match detected stops to stations via DP sequence alignment (see
    _dp_align_stops_to_stations), using each station's expected time (see
    _expected_offsets_sec - prefers real schedule-derived timing when
    available) and each stop's own detection confidence (see
    _stop_confidence - speed-dip depth + platform score from
    speed_estimator).

    Pass-through stations (stops_here=False on the station dict) are never
    matchable - a station the train doesn't stop at has no dwell for a
    speed dip to correspond to.

    use_gap_matching (optional, default False):
        Runs the DP alignment twice: once to get an initial match, then
        again after re-anchoring the expected offsets to that first match's
        own residuals (see _reanchor_expected). Robust to dwell cuts, where
        a systematic drift would otherwise push every later match's cost up
        uniformly. Disabled by default to preserve existing behaviour.

    Returns (assignments, expected_offsets_sec, source_label).
    """
    expected, source = _expected_offsets_sec(station_dicts, video_duration_sec)
    n_stations = len(station_dicts)
    stop_times = [s['mid_sec'] for s in stops]
    matchable = [
        not isinstance(stn, dict) or stn.get('stops_here', True)
        for stn in station_dicts
    ]

    valid_expected = [e for e in expected if e is not None]
    if len(valid_expected) >= 2:
        avg_gap = (valid_expected[-1] - valid_expected[0]) / max(1, len(valid_expected) - 1)
    else:
        avg_gap = video_duration_sec / max(1, n_stations - 1)
    station_skip_cost = max(match_tolerance_sec, avg_gap * SKIP_COST_GAP_FRACTION)
    stop_skip_costs = [station_skip_cost * _stop_confidence(s) for s in stops]

    assignments = _dp_align_stops_to_stations(
        stop_times, expected, matchable, stop_skip_costs, station_skip_cost)

    if use_gap_matching and assignments:
        corrected = _reanchor_expected(expected, assignments, stop_times)
        assignments = _dp_align_stops_to_stations(
            stop_times, corrected, matchable, stop_skip_costs, station_skip_cost)

    return assignments, expected, source


# ── Full timeline assembly ────────────────────────────────────────────────────

def _build_timeline(
    stops: list[dict],
    assignments: dict[int, int],
    station_dicts: list[dict],
    video_duration_sec: float,
    expected_offsets_sec: list[float],
) -> list[dict]:
    """
    Build the full per-station timeline.

    RELIABLE matched stations (within tolerance — see _match_stops_to_stations)
    get their detected stop's mid timestamp and are used as anchors. Origin
    and destination are always pinned (to 0 and video_duration, or to a
    reliable match if one landed exactly on them). All other stations are
    linearly interpolated between the nearest reliable anchors — their own
    expected_offsets_sec value is NOT used directly, since a station without
    a reliable detected match is exactly the case where the raw schedule
    estimate might be off (extra unscheduled stop, timetable drift, etc.)
    and interpolation between real evidence is more trustworthy.
    """
    n = len(station_dicts)

    # Anchor points: station_index -> timestamp
    anchors: dict[int, tuple[float, str]] = {
        0:     (0.0,                'anchor'),
        n - 1: (video_duration_sec, 'anchor'),
    }
    for stop_i, stn_i in assignments.items():
        if stn_i not in (0, n-1):   # don't override endpoints
            anchors[stn_i] = (stops[stop_i]['mid_sec'], 'detected')

    anchor_list = sorted(anchors.items())   # [(stn_idx, (ts, source)), ...]

    timeline: list[dict] = []
    for stn_i, stn in enumerate(station_dicts):
        name = stn['name'] if isinstance(stn, dict) else stn

        if stn_i in anchors:
            ts, source = anchors[stn_i]
        else:
            # Interpolate between surrounding RELIABLE anchors
            prev = max((idx for idx, _ in anchor_list if idx < stn_i), default=None)
            nxt  = min((idx for idx, _ in anchor_list if idx > stn_i), default=None)
            if prev is not None and nxt is not None:
                t0, _ = anchors[prev]
                t1, _ = anchors[nxt]
                frac   = (stn_i - prev) / (nxt - prev)
                ts     = t0 + frac * (t1 - t0)
            elif prev is not None:
                ts = anchors[prev][0]
            elif nxt is not None:
                ts = anchors[nxt][0]
            else:
                ts = expected_offsets_sec[stn_i]  # no anchors at all — fall back to raw estimate
            source = 'interpolated'

        timeline.append({
            'route_index'    : stn_i,
            'station'        : name,
            'timestamp_sec'  : round(ts, 1),
            'expected_sec'   : round(expected_offsets_sec[stn_i], 1),
            'source'         : source,
            'lat'            : stn.get('lat') if isinstance(stn, dict) else None,
            'lon'            : stn.get('lon') if isinstance(stn, dict) else None,
        })

    return timeline


# ── Mismatch report ───────────────────────────────────────────────────────────

def _report(
    stops: list[dict],
    assignments: dict[int, int],
    station_dicts: list[dict],
    expected_source: str,
) -> None:
    n_intermediate = len(station_dicts) - 2
    n_matched      = len(assignments)
    n_unmatched    = len(stops) - n_matched
    n_interpolated = n_intermediate - n_matched

    print(f'  Expected-time source     : {expected_source}')
    print(f'  Stops detected           : {len(stops)}')
    print(f'  Intermediate stations    : {n_intermediate}')
    print(f'  Reliable matches (anchors): {n_matched}')
    if n_unmatched:
        print(f'  Unmatched stops          : {n_unmatched}  (likely signal holds / level crossings, '
              f'or too far from any expected time to trust)')
    if n_interpolated > 0:
        print(f'  Interpolated stations    : {n_interpolated}  (train passed without stopping, '
              f'or no reliable detected match)')
    elif n_interpolated < 0:
        print(f'  WARNING: more matched stops than intermediate stations — check route.json')


# ── Speed-based stop detection (cached) ───────────────────────────────────────

STOP_CACHE_FILE = 'speed_stops.json'


def _speed_based_station_stops(
    frames: list[dict], project_dir: Optional[Path] = None,
) -> Optional[list[dict]]:
    """
    Run (or recycle) the speed-based station-stop detector and return the
    station-classified stops in detect_stations' internal format
    (start_sec/end_sec/mid_sec/n_frames/min_speed/platform_score), or None if
    the detector is unavailable (e.g. speed_estimator import fails).

    This is the expensive detector — an optical-flow pass over every frame
    plus a Places365 platform classification per stop. When project_dir is
    given, the FULL dip list (every detected dip, with its platform score and
    is_station flag) is cached to project_dir/STOP_CACHE_FILE the first time
    and simply reloaded on later runs. The full list — not just the stations
    — is cached so that re-tuning the platform threshold, or wanting the
    signal/other stops too, never forces the optical-flow pass to run again.
    """
    import json as _json
    cache = (Path(project_dir) / STOP_CACHE_FILE) if project_dir else None

    speed_stops: Optional[list[dict]] = None
    if cache and cache.exists():
        try:
            speed_stops = _json.loads(cache.read_text())['stops']
            print(f'  Reusing cached speed-based stops from {cache.name} '
                  f'({len(speed_stops)} dip(s)).')
        except Exception as e:
            print(f'  Could not read stop cache {cache.name} ({e}) — recomputing.')
            speed_stops = None

    if speed_stops is None:
        try:
            from speed_estimator import (_raw_flow_speed, _clean_and_normalise,
                                         _detect_stops,
                                         _classify_stops_with_platform)
        except Exception as e:
            print(f'  Speed-based detection unavailable ({e}).')
            return None
        sframes = [{'t': r['timestamp'], 'path': r['path'], 'idx': i}
                   for i, r in enumerate(frames)]
        _raw_flow_speed(sframes)
        _clean_and_normalise(sframes)
        speed_stops = _detect_stops(sframes)
        _classify_stops_with_platform(sframes, speed_stops)
        if cache:
            try:
                cache.write_text(_json.dumps({'stops': speed_stops}, indent=1))
                print(f'  Cached speed-based detector output to {cache.name}.')
            except Exception as e:
                print(f'  Could not write stop cache {cache.name} ({e}).')

    # Pass ALL detected speed dips to the timetable matcher, NOT only those the
    # Places365 platform check flagged as stations. On cab / driver's-view
    # footage the platform sits off to the side and below the forward view, so
    # 'train_station/platform' rarely scores above threshold even at a genuine
    # station stop (empirically ~0 of a route's real stops get classified). The
    # reliable signals are the speed dip itself (min_speed ≈ 0 = train stopped)
    # and its alignment to the timetable's expected station times; the platform
    # score is kept only as a soft confidence weight (see _stop_confidence).
    # Dips that don't align to any station — signal holds on open track — are
    # dropped by the DP alignment, not by a hard platform gate.
    stops = [
        {'start_sec': s['start_sec'], 'end_sec': s['end_sec'],
         'mid_sec': s['center_sec'], 'n_frames': 1,
         'min_speed': s.get('min_speed'), 'platform_score': s.get('platform_score')}
        for s in speed_stops
    ]
    n_platform = sum(1 for s in speed_stops if s.get('is_station'))
    print(f'  Speed-based detection: {len(stops)} dip(s) '
          f'({n_platform} platform-confirmed) — all passed to timetable alignment.')
    return stops


# ── Public API ────────────────────────────────────────────────────────────────

def detect_stations(
    frames: list[dict],
    station_dicts: list[dict],
    video_duration_sec: float,
    stationary_percentile: float = STATIONARY_PERCENTILE,
    smooth_window: int           = FLOW_SMOOTH_WINDOW,
    min_stop_frames: int         = MIN_STOP_FRAMES,
    merge_gap_sec: float         = MERGE_GAP_SEC,
    ignore_start_sec: float      = IGNORE_START_SEC,
    ignore_end_sec: float        = IGNORE_END_SEC,
    match_tolerance_sec: float   = RELIABLE_MATCH_TOLERANCE_SEC,
    precomputed_stop_timestamps: Optional[list[float]] = None,
    use_gap_matching: bool = False,
    project_dir: Optional[Path] = None,
) -> tuple[list[dict], list[dict]]:
    """
    Detect station timestamps.

    Parameters
    ----------
    frames               : list of frame dicts (need 'path', 'timestamp';
                           optionally pre-computed 'flow'/'is_stationary').
    station_dicts        : ordered list of station dicts (name, lat, lon, and
                           ideally expected_video_offset_sec from
                           route_transit.py for the most accurate matching).
    video_duration_sec   : total video duration in seconds.
    stationary_percentile: frames in the bottom N% of smoothed flow are
                           considered stationary (default 15).
    match_tolerance_sec  : floor for the DP alignment's skip cost — a match
                           cheaper than this many seconds is always
                           preferred over leaving either side unmatched
                           (default 60s; see _match_stops_to_stations).
    precomputed_stop_timestamps : if provided (list of seconds), use these
                           directly as the detected stops instead of running
                           the internal optical-flow pipeline.  Pass the
                           output of detector.detect_station_stops() here
                           so both systems use the same detections.
    use_gap_matching       : when True, match stops to stations using relative
                           travel-time gaps (arrival_sec/departure_sec from
                           timetable) rather than absolute expected offsets.
                           Robust to dwell cuts but disabled by default.
    project_dir            : when given, the (expensive) speed-based stop
                           detection is cached to project_dir/STOP_CACHE_FILE
                           on first run and recycled on every subsequent call,
                           so re-running with a changed route / matching
                           parameters never re-does the optical-flow +
                           Places365 pass. See _speed_based_station_stops.

    Returns
    -------
    timeline : one dict per station with timestamp_sec and source.
    stops    : raw stop events (for diagnostics).
    """
    # Widen tolerance if route lookup inferred dwell cuts were made
    inferred_cut = max(
        (s.get('inferred_cut_sec') or 0.0 for s in station_dicts), default=0.0
    )
    if inferred_cut > 0:
        match_tolerance_sec = match_tolerance_sec + min(inferred_cut, 600.0)
        print(f'  Inferred cut time: {inferred_cut/60:.0f} min '
              f'\u2014 widening match tolerance to {match_tolerance_sec:.0f}s.')

    # ── Stop source ─────────────────────────────────────────────────────
    # PRIMARY: speed-based dip detection + platform check (speed_estimator),
    # cached to disk (see _speed_based_station_stops) so it runs once per
    # project and is recycled thereafter. More robust than stationary-frame
    # clustering, especially when station dwell is cut from the video.
    # precomputed_stop_timestamps and the legacy clustering are fallbacks only.
    stops = _speed_based_station_stops(frames, project_dir)

    if stops is None and precomputed_stop_timestamps is not None:
        stops = [
            {'start_sec': t, 'end_sec': t, 'mid_sec': t, 'n_frames': 1}
            for t in sorted(precomputed_stop_timestamps)
        ]
        print(f'  Falling back to {len(stops)} pre-computed stop(s).')

    if stops is None:
        if frames and 'flow' not in frames[0]:
            frames = _compute_flow(frames)
        if frames and 'is_stationary' not in frames[0]:
            frames = _apply_adaptive_threshold(frames, stationary_percentile, smooth_window)
        stops = _find_stop_events(
            frames, min_stop_frames, merge_gap_sec, ignore_start_sec, ignore_end_sec
        )
        print(f'  Falling back to stationary-frame clustering: {len(stops)} stop(s).')

    print(f'\n  Route: {len(station_dicts)} stations  |  '
          f'video: {video_duration_sec/60:.1f} min')

    assignments, expected, source = _match_stops_to_stations(
        stops, station_dicts, video_duration_sec, match_tolerance_sec,
        use_gap_matching=use_gap_matching,
    )

    _report(stops, assignments, station_dicts, source)

    timeline = _build_timeline(stops, assignments, station_dicts, video_duration_sec, expected)
    return timeline, stops


# ── Save / load ───────────────────────────────────────────────────────────────

def save_timeline(
    timeline: list[dict],
    stops: list[dict],
    origin: str,
    destination: str,
    project_dir: Path,
) -> Path:
    n_detected     = sum(1 for t in timeline if t['source'] == 'detected')
    n_interpolated = sum(1 for t in timeline if t['source'] == 'interpolated')

    payload = {
        'origin'          : origin,
        'destination'     : destination,
        'total_stations'  : len(timeline),
        'detected_stops'  : len(stops),
        'matched_stations': n_detected,
        'interpolated'    : n_interpolated,
        'timeline'        : timeline,
        'raw_stops'       : stops,
    }

    out = project_dir / 'station_timeline.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f'\n  Timeline saved to: {out}')
    print(f'  Matched: {n_detected}  |  Interpolated: {n_interpolated}  |  Anchors: 2')
    return out


def load_timeline(project_dir: Path) -> dict:
    with open(project_dir / 'station_timeline.json', encoding='utf-8') as f:
        return json.load(f)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Detect station timestamps in a train cab video via stop detection.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--project',              '-p', required=True, metavar='DIR')
    parser.add_argument('--stationary-percentile', type=float, default=STATIONARY_PERCENTILE,
                        metavar='N',
                        help=f'Bottom N%% of smoothed flow = stationary (default {STATIONARY_PERCENTILE}). '
                             f'Raise if stops are missed; lower if too many false stops.')
    parser.add_argument('--smooth-window',          type=int,   default=FLOW_SMOOTH_WINDOW,
                        metavar='N',
                        help=f'Rolling-median window in frames (default {FLOW_SMOOTH_WINDOW})')
    parser.add_argument('--min-stop-frames',        type=int,   default=MIN_STOP_FRAMES,
                        metavar='N',
                        help=f'Min consecutive stationary frames = a stop (default {MIN_STOP_FRAMES})')
    parser.add_argument('--merge-gap',              type=float, default=MERGE_GAP_SEC,
                        metavar='SEC',
                        help=f'Merge stops closer than N sec (default {MERGE_GAP_SEC})')
    parser.add_argument('--match-tolerance',        type=float, default=RELIABLE_MATCH_TOLERANCE_SEC,
                        metavar='SEC',
                        help=f'Floor for the DP alignment skip cost — matches within this '
                             f'many seconds are always preferred over a skip '
                             f'(default {RELIABLE_MATCH_TOLERANCE_SEC})')
    parser.add_argument('--ignore-start',           type=float, default=IGNORE_START_SEC,
                        metavar='SEC')
    parser.add_argument('--ignore-end',             type=float, default=IGNORE_END_SEC,
                        metavar='SEC')
    args = parser.parse_args()

    project_dir = Path(args.project).expanduser()

    # ── Load route ────────────────────────────────────────────────────────
    route_path = project_dir / 'route.json'
    if not route_path.exists():
        print(f'  Error: route.json not found in {project_dir}')
        print('  Run route_stations.py or route_transit.py first.')
        return

    with open(route_path, encoding='utf-8') as f:
        route = json.load(f)

    # Support both old format (stations: list[str]) and new (stations: list[dict])
    raw_stations = route['stations']
    station_dicts = [
        s if isinstance(s, dict) else {'name': s, 'lat': None, 'lon': None}
        for s in raw_stations
    ]
    origin      = route['origin']
    destination = route['destination']

    n_with_real_sched = sum(1 for s in station_dicts if s.get('expected_video_offset_sec') is not None)
    n_with_sched  = sum(1 for s in station_dicts if s.get('scheduled_min') is not None)
    n_with_coords = sum(1 for s in station_dicts if s.get('lat') is not None)
    print(f'  Route: {origin} -> {destination}  ({len(station_dicts)} stations)')
    print(f'  Real schedule timing (expected_video_offset_sec): '
          f'{n_with_real_sched}/{len(station_dicts)}')
    print(f'  scheduled_min: {n_with_sched}/{len(station_dicts)}  |  '
          f'Coordinates: {n_with_coords}/{len(station_dicts)}')
    if n_with_real_sched < len(station_dicts) and n_with_sched < 2:
        print('  WARNING: No real or scheduled timing in route.json — '
              're-run route_transit.py for much better matching.')

    # ── Load frames ───────────────────────────────────────────────────────
    frames_dir = project_dir / 'frames'
    if not frames_dir.exists():
        print(f'  Error: frames/ not found in {project_dir}')
        return

    frame_files = sorted(glob.glob(str(frames_dir / 'frame_*.jpg')))
    if not frame_files:
        print(f'  Error: no frame_*.jpg files in {frames_dir}')
        return

    config_path = Path(__file__).parent / 'config.yaml'
    interval_sec = 3
    if config_path.exists():
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        interval_sec = cfg.get('frames', {}).get('interval_sec', 3)

    frames = [
        {'frame_idx': i, 'timestamp': i * interval_sec, 'path': path}
        for i, path in enumerate(frame_files)
    ]
    video_duration_sec = frames[-1]['timestamp']
    print(f'  {len(frames)} frames  |  duration ~{video_duration_sec/60:.1f} min  |  {interval_sec}s interval')

    # ── Run detection ─────────────────────────────────────────────────────
    timeline, stops = detect_stations(
        frames,
        station_dicts,
        video_duration_sec,
        stationary_percentile=args.stationary_percentile,
        smooth_window=args.smooth_window,
        min_stop_frames=args.min_stop_frames,
        merge_gap_sec=args.merge_gap,
        ignore_start_sec=args.ignore_start,
        ignore_end_sec=args.ignore_end,
        match_tolerance_sec=args.match_tolerance,
        project_dir=project_dir,
    )

    # ── Print timeline ────────────────────────────────────────────────────
    print(f'\n  {"#":>3}  {"Station":<38}  {"Time":>8}  {"Expected":>8}  Source')
    print(f'  {"---":>3}  {"-"*38}  {"---":>8}  {"---":>8}  {"-"*12}')
    for t in timeline:
        ts     = t['timestamp_sec']
        m, s   = divmod(int(ts), 60)
        h, m   = divmod(m, 60)
        ts_str = f'{h:02d}:{m:02d}:{s:02d}' if h else f'   {m:02d}:{s:02d}'

        exp    = t.get('expected_sec', ts)
        em, es = divmod(int(exp), 60)
        eh, em = divmod(em, 60)
        exp_str = f'{eh:02d}:{em:02d}:{es:02d}' if eh else f'   {em:02d}:{es:02d}'

        print(f'  {t["route_index"]+1:>3}.  {t["station"]:<38}  {ts_str}  {exp_str}  {t["source"]}')

    # ── Save ──────────────────────────────────────────────────────────────
    save_timeline(timeline, stops, origin, destination, project_dir)


if __name__ == '__main__':
    main()