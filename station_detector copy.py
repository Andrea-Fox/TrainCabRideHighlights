#!/usr/bin/env python3
"""
station_detector.py — map each route station to a timestamp in the video

Strategy
--------
1. Detect stop events using optical flow (train is stationary).
2. Compute each station's EXPECTED time in the video. Preference order:
     a. expected_video_offset_sec, if present on the station dict — this is
        real schedule-derived timing from route_transit.py's matched trip
        (actual per-station arrival/departure times from a real train,
        already adjusted for dwell time per the continuous_video setting).
        This is by far the most accurate source when available.
     b. scheduled_min — a coarser fraction-of-journey figure (either from
        older route_stations.py output, or a uniform-spacing fallback).
     c. Haversine distance fractions, as a last resort.
3. Match each detected stop to the station whose expected time is closest,
   in route order (a stop can't match an earlier station than the previous
   stop matched) — this handles routes where many small stations are passed
   through without stopping.
4. Only accept a match as a RELIABLE anchor if it's within
   RELIABLE_MATCH_TOLERANCE_SEC (default 60s) of the expected time. Anything
   looser is discarded rather than trusted — better to interpolate a station
   than to pin it to a shaky match.
5. Interpolate timestamps for all unmatched/unreliable stations between the
   confirmed reliable anchors.
6. Report any mismatch so the user can tune thresholds.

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


# ── Tuneable parameters ───────────────────────────────────────────────────────

OPTICAL_FLOW_THRESH = 0.5   # absolute fallback if percentile mode disabled
STATIONARY_PERCENTILE = 15  # frames in the bottom N% of smoothed flow = candidate stationary
FLOW_SMOOTH_WINDOW  = 5     # rolling-median window (frames) to suppress jitter
MIN_STOP_FRAMES     = 5     # min consecutive stationary frames = a real stop (~15 s at 3 s/frame)
MERGE_GAP_SEC       = 60    # merge two stop-clusters if gap < this
IGNORE_START_SEC    = 0     # ignore stops near video start (intro)
IGNORE_END_SEC      = 0     # ignore stops near video end (outro)

# A stop only counts as a RELIABLE anchor — trustworthy enough to pin the
# timeline on and interpolate everything else from — if it's within this
# many seconds of the station's expected time. Tightened from the old
# generous 300s default now that expected times can come from a real
# matched timetable (route_transit.py) rather than a coarse linear
# fraction-of-duration estimate, so a close match actually means something.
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


# ── Stop → station matching ───────────────────────────────────────────────────

def _timetable_travel_gaps(station_dicts: list[dict]) -> list[Optional[float]]:
    """
    Return a list of length len(station_dicts) where entry i is the scheduled
    travel time (seconds) from station i-1 to station i, computed as:

        arrival_sec[i] - departure_sec[i-1]

    using the per-station timestamps stored by route_transit._leg_stops (via
    the /trip full calling-pattern lookup).  Entry 0 is always None (no
    previous station).  Any station pair where either timestamp is missing
    gets None — the gap-matching code falls back to the expected-offset
    difference for those pairs.
    """
    gaps: list[Optional[float]] = [None]
    for i in range(1, len(station_dicts)):
        prev_dep = station_dicts[i - 1].get('departure_sec')
        curr_arr = station_dicts[i].get('arrival_sec')
        if prev_dep is not None and curr_arr is not None:
            gaps.append(max(0.0, curr_arr - prev_dep))
        else:
            gaps.append(None)
    return gaps


def _match_stops_to_stations(
    stops: list[dict],
    station_dicts: list[dict],
    video_duration_sec: float,
    match_tolerance_sec: float,
    use_gap_matching: bool = False,
) -> tuple[dict[int, int], list[float], str]:
    """
    Match each stop to a station using each station's expected time (see
    _expected_offsets_sec — prefers real schedule-derived timing when
    available, over cruder fraction-based estimates).

    Greedy matching in route order: each stop is assigned to the unassigned
    station whose expected time is closest to the stop's actual time, but
    ONLY accepted as a match if within match_tolerance_sec.

    use_gap_matching (optional, default False):
        When True, matching after the first anchor uses the RELATIVE travel
        time from the previous confirmed stop rather than the absolute
        expected offset.  Specifically, for each candidate station j, the
        score is:

            |( stop_time − prev_stop_time ) − timetable_gap(prev_stn → j)|

        where timetable_gap comes from arrival_sec/departure_sec when
        available, falling back to the expected-offset difference otherwise.

        This is robust to dwell cuts: a cut at station k shifts all later
        absolute offsets but leaves the TRAVEL TIMES between stops unchanged,
        so the gap-based score stays near zero even after a cut.

        Disabled by default to preserve existing behaviour.

    Returns (assignments, expected_offsets_sec, source_label).
    """
    expected, source = _expected_offsets_sec(station_dicts, video_duration_sec)
    n_stations = len(station_dicts)
    timetable_gaps = _timetable_travel_gaps(station_dicts) if use_gap_matching else None

    assignments: dict[int, int] = {}   # stop_idx -> station_idx
    last_assigned_station = -1
    last_stop_time: Optional[float] = None

    for si, stop in enumerate(stops):
        stop_time = stop['mid_sec']

        best_stn = None
        best_diff = float('inf')

        for stn_i in range(last_assigned_station + 1, n_stations):
            if use_gap_matching and last_stop_time is not None and last_assigned_station >= 0:
                # Gap-based score: compare detected travel time to scheduled
                # travel time from the last confirmed stop to this candidate.
                detected_gap = stop_time - last_stop_time
                # Sum timetable gaps from last_assigned_station+1 … stn_i
                # (covers skipped intermediate stations that have no detected stop)
                sched_gap: Optional[float] = 0.0
                for k in range(last_assigned_station + 1, stn_i + 1):
                    g = timetable_gaps[k] if timetable_gaps[k] is not None \
                        else (expected[k] - expected[k - 1] if expected[k] is not None
                              and expected[k - 1] is not None else None)
                    if g is None:
                        sched_gap = None
                        break
                    sched_gap += g
                if sched_gap is not None:
                    diff = abs(detected_gap - sched_gap)
                else:
                    # Fall back to absolute matching when gap data is missing
                    diff = abs(stop_time - expected[stn_i]) if expected[stn_i] is not None \
                           else float('inf')
            else:
                # Absolute matching: used for the first stop, or when
                # gap_matching is disabled, or before the first anchor.
                diff = abs(stop_time - expected[stn_i]) if expected[stn_i] is not None \
                       else float('inf')

            if diff < best_diff:
                best_diff = diff
                best_stn  = stn_i

        if best_stn is not None and best_diff <= match_tolerance_sec:
            assignments[si] = best_stn
            last_assigned_station = best_stn
            last_stop_time = stop_time
        else:
            # Stop doesn't reliably match — likely a signal hold or an
            # estimate too far off; skip rather than pin on a shaky match.
            pass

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
    match_tolerance_sec  : max seconds between a detected stop and a
                           station's expected time for the match to be
                           trusted as a reliable anchor (default 60s).
    precomputed_stop_timestamps : if provided (list of seconds), use these
                           directly as the detected stops instead of running
                           the internal optical-flow pipeline.  Pass the
                           output of detector.detect_station_stops() here
                           so both systems use the same detections.
    use_gap_matching       : when True, match stops to stations using relative
                           travel-time gaps (arrival_sec/departure_sec from
                           timetable) rather than absolute expected offsets.
                           Robust to dwell cuts but disabled by default.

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

    if precomputed_stop_timestamps is not None:
        # Build minimal stop dicts from pre-computed midpoint timestamps
        stops = [
            {'start_sec': t, 'end_sec': t, 'mid_sec': t, 'n_frames': 1}
            for t in sorted(precomputed_stop_timestamps)
        ]
        print(f'  Using {len(stops)} pre-computed stop(s) '
              f'(skipping internal optical-flow detection).')
    else:
        if frames and 'flow' not in frames[0]:
            frames = _compute_flow(frames)
        if frames and 'is_stationary' not in frames[0]:
            frames = _apply_adaptive_threshold(frames, stationary_percentile, smooth_window)

        stops = _find_stop_events(
            frames, min_stop_frames, merge_gap_sec, ignore_start_sec, ignore_end_sec
        )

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
                        help=f'Max time error for a match to count as a reliable anchor '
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