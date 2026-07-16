#!/usr/bin/env python3
"""
speed_estimator.py — estimate relative train speed per frame from optical flow.

Speed proxy: mean optical-flow magnitude in the bottom third of the frame
(nearby ground/track moves fastest and scales ~linearly with speed).
Dark frames (tunnels) get no reliable estimate — they are interpolated
between neighbours.

Output:
  <project>/speed_estimate.json   (per-frame time + relative speed 0..1)
  <project>/speed_estimate.png    (plot)

NOTE: this is RELATIVE speed. Absolute km/h would require calibration
(known distance between two points, or GPS), which we don't have.

Usage:
    python speed_estimator.py --project ~/train_highlights_data/MY_VIDEO
"""

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


FRAME_INTERVAL_SEC = 3
DARK_THRESH        = 45    # below = tunnel/dark, flow unreliable
SMOOTH_WIN         = 2     # rolling-median window (frames)


def _load_frames(project_dir: Path, skip_sec: float = 0.0) -> list[dict]:
    """Frame i corresponds to skip_sec + i*FRAME_INTERVAL_SEC in the source
    video (frames are extracted AFTER skipping the first skip_sec seconds)."""
    files = sorted(glob.glob(str(project_dir / 'frames' / 'frame_*.jpg')))
    if not files:
        raise SystemExit(f'No frames in {project_dir / "frames"}')
    return [{'idx': i, 't': skip_sec + i * FRAME_INTERVAL_SEC, 'path': p}
            for i, p in enumerate(files)]


def _raw_flow_speed(frames: list[dict]) -> None:
    """Bottom-crop optical-flow magnitude per frame + brightness."""
    print(f'  Computing flow for {len(frames)} frames...')
    prev = None
    for rec in frames:
        img = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(img, (320, 180))
        rec['brightness'] = float(small.mean())
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            rec['raw_speed'] = float(mag[120:, :].mean())  # bottom third
        else:
            rec['raw_speed'] = 0.0
        prev = small


def _clean_and_normalise(frames: list[dict]) -> None:
    """Invalidate dark frames, interpolate over them, smooth, normalise 0..1."""
    raw = np.array([r['raw_speed'] for r in frames], dtype=float)
    dark = np.array([r['brightness'] < DARK_THRESH for r in frames])

    # Interpolate speed across dark stretches (flow there is meaningless)
    valid_idx = np.where(~dark)[0]
    if len(valid_idx) >= 2:
        raw = np.interp(np.arange(len(raw)), valid_idx, raw[valid_idx])

    # Rolling median smoothing
    half = SMOOTH_WIN // 2
    padded = np.pad(raw, half, mode='edge')
    sm = np.array([np.median(padded[i:i + SMOOTH_WIN]) for i in range(len(raw))])

    # Normalise to 0..1 using a robust max (99th percentile) so a single
    # noisy spike doesn't compress the whole scale.
    robust_max = np.percentile(sm, 99) or 1.0
    speed = np.clip(sm / robust_max, 0, 1)

    for rec, s, d in zip(frames, speed, dark):
        rec['speed_rel'] = float(s)
        rec['was_dark']  = bool(d)


DIP_PROMINENCE     = 0.50  # min depth of a speed dip (relative units) to count as a stop
DIP_MAX_SPEED      = 0.35  # dip minimum must still be below this (a dip 0.9->0.6 isn't a stop)
STOP_MIN_GAP_SEC   = 90    # merge stop events closer than this


def _detect_stops(frames: list[dict]) -> list[dict]:
    """
    Detect stops as LARGE DIPS in the speed curve rather than an absolute
    near-zero threshold. With frames sampled every 3 s, a cut-dwell stop can
    show as a V-shape whose minimum never quite reaches 0 — prominence-based
    local-minima detection (scipy find_peaks on the inverted curve) catches
    these: what matters is how deep the dip is relative to its surroundings
    (DIP_PROMINENCE), with a sanity cap that the minimum is at least below
    DIP_MAX_SPEED. Nearby dips are merged.
    """
    from scipy.signal import find_peaks
    v = np.array([r['speed_rel'] for r in frames])
    t = np.array([r['t'] for r in frames], dtype=float)

    idx, props = find_peaks(-v, prominence=DIP_PROMINENCE)
    idx = [i for i in idx if v[i] < DIP_MAX_SPEED]

    # Merge dips closer than STOP_MIN_GAP_SEC (keep the deeper one as centre)
    merged: list[list[int]] = []
    for i in idx:
        if merged and t[i] - t[merged[-1][-1]] < STOP_MIN_GAP_SEC:
            merged[-1].append(i)
        else:
            merged.append([i])

    stops = []
    for group in merged:
        deepest = min(group, key=lambda i: v[i])
        # Walk outward to the dip's shoulders (where speed recovers halfway)
        half = v[deepest] + DIP_PROMINENCE / 2
        a = deepest
        while a > 0 and v[a - 1] < half:
            a -= 1
        b = deepest
        while b + 1 < len(v) and v[b + 1] < half:
            b += 1
        stops.append({
            'start_sec' : float(t[a]),
            'end_sec'   : float(t[b]),
            'center_sec': float(t[deepest]),
            'min_speed' : float(v[deepest]),
        })
    return stops


PLATFORM_SCENES       = {'train_station/platform'}
PLATFORM_SCORE_THRESH = 0.40
PLATFORM_WINDOW_SEC   = 30   # check frames within this window around a stop
DARK_FRAME_SKIP       = 45   # skip frames darker than this in the platform check


def _classify_stops_with_platform(frames: list[dict], stops: list[dict]) -> None:
    """
    For each detected stop, run Places365 on the (non-dark) frames within
    PLATFORM_WINDOW_SEC of the stop and mark it as a station if any frame's
    platform score exceeds the threshold. Distinguishes station stops from
    signal/red-light stops on open track.
    Adds 'is_station' and 'platform_score' to each stop dict.
    """
    if not stops:
        return
    import torch
    from torchvision import transforms as T
    from torchvision.models import resnet18
    from PIL import Image
    import urllib.request

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cache = Path.home() / '.cache' / 'places365'
    cache.mkdir(parents=True, exist_ok=True)
    weights = cache / 'resnet18_places365.pth.tar'
    labels_f = cache / 'categories_places365.txt'
    if not weights.exists():
        print('  Downloading Places365 weights (~45 MB)...')
        urllib.request.urlretrieve(
            'http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar',
            weights)
    if not labels_f.exists():
        urllib.request.urlretrieve(
            'https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt',
            labels_f)

    classes = [ln.strip().split(' ')[0][3:] for ln in labels_f.read_text().splitlines()]
    plat_idx = [i for i, c in enumerate(classes) if c in PLATFORM_SCENES]

    model = resnet18(num_classes=365)
    ckpt = torch.load(weights, map_location='cpu')
    model.load_state_dict({k.replace('module.', ''): v
                           for k, v in ckpt['state_dict'].items()})
    model.eval().to(device)
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    print(f'  Checking {len(stops)} stop(s) for platforms...')
    for s in stops:
        window = [r for r in frames
                  if abs(r['t'] - s['center_sec']) <= PLATFORM_WINDOW_SEC
                  and r.get('brightness', 255) >= DARK_FRAME_SKIP]
        best = 0.0
        for rec in window:
            img = tf(Image.open(rec['path']).convert('RGB')).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = model(img).softmax(dim=-1).squeeze(0).cpu().numpy()
            best = max(best, float(probs[plat_idx].sum()))
        s['platform_score'] = best
        s['is_station'] = best >= PLATFORM_SCORE_THRESH


def _save(frames: list[dict], stops: list[dict], project_dir: Path) -> None:
    out_json = project_dir / 'speed_estimate.json'
    payload = {
        'frames': [{'t_sec': r['t'], 'speed_rel': r['speed_rel'],
                    'interpolated_dark': r['was_dark']} for r in frames],
        'stops': stops,
    }
    out_json.write_text(json.dumps(payload, indent=1))
    print(f'  Saved: {out_json}')
    print(f'  Detected {len(stops)} stop(s):')
    for i, s in enumerate(stops, 1):
        m, sec = divmod(int(s['center_sec']), 60)
        kind = 'STATION' if s.get('is_station') else 'signal/other'
        print(f'    {i}. ~{m:02d}:{sec:02d}  (min speed {s["min_speed"]:.2f}, '
              f'platform {s.get("platform_score", 0):.2f} -> {kind})')

    t = np.array([r['t'] / 60 for r in frames])
    v = np.array([r['speed_rel'] for r in frames])
    dark = np.array([r['was_dark'] for r in frames])

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, v, lw=0.9, color='steelblue', label='Relative speed')
    ax.fill_between(t, 0, 1, where=dark, color='gray', alpha=0.25,
                    label='Dark (interpolated)')
    seen_labels = set()
    for i, s in enumerate(stops, 1):
        is_stn = s.get('is_station', False)
        color = 'green' if is_stn else 'red'
        lbl = 'Station stop' if is_stn else 'Other stop'
        ax.axvspan(s['start_sec'] / 60, s['end_sec'] / 60, color=color,
                   alpha=0.20, label=None if lbl in seen_labels else lbl)
        seen_labels.add(lbl)
        ax.text(s['center_sec'] / 60, 1.0, f'{i}', ha='center', va='bottom',
                fontsize=8, color=color)
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Speed (relative, 0–1)')
    ax.set_ylim(0, 1.02)
    ax.set_title('Estimated train speed')
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    out_png = project_dir / 'speed_estimate.png'
    fig.savefig(out_png, dpi=130)
    print(f'  Saved: {out_png}')


def detect_station_stop_timestamps(project_dir: Path,
                                   require_platform: bool = True,
                                   skip_sec: float = 0.0) -> list[float]:
    """
    Public API: run the full speed-based stop detection on a project and
    return the center timestamps (seconds) of detected stops, for feeding
    into station_detector.detect_stations(precomputed_stop_timestamps=...).

    require_platform=True keeps only stops classified as stations by the
    Places365 platform check (drops signal/red-light stops on open track).
    """
    frames = _load_frames(project_dir, skip_sec=skip_sec)
    _raw_flow_speed(frames)
    _clean_and_normalise(frames)
    stops = _detect_stops(frames)
    _classify_stops_with_platform(frames, stops)
    if require_platform:
        stops = [s for s in stops if s.get('is_station')]
    return [s['center_sec'] for s in stops]


def main() -> None:
    ap = argparse.ArgumentParser(description='Estimate relative train speed from frames.')
    ap.add_argument('--project', '-p', required=True)
    ap.add_argument('--skip', type=float, default=0.0,
                    help='Seconds skipped at the start of the video during '
                         'frame extraction (same value as main.py --skip); '
                         'offsets all timestamps so they match the source video.')
    args = ap.parse_args()

    project_dir = Path(args.project).expanduser().resolve()
    frames = _load_frames(project_dir, skip_sec=args.skip)
    _raw_flow_speed(frames)
    _clean_and_normalise(frames)
    stops = _detect_stops(frames)
    _classify_stops_with_platform(frames, stops)
    _save(frames, stops, project_dir)


if __name__ == '__main__':
    main()