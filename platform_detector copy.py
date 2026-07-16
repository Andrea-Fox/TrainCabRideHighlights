#!/usr/bin/env python3
"""
platform_detector.py — diagnose station frames in a project.

Pipeline:
  1. Optical-flow stationary score per frame.
  2. Drop dark frames (tunnels) from consideration.
  3. Run YOLO on the remaining candidate stationary frames and flag those
     that look like a platform (people / benches beside a stopped train —
     COCO has no "platform" class, so we use those as proxies).
  4. Plot stationary probability over time, highlighting platform frames.
     Saved to <project>/platform_detection.png.

Usage:
    python platform_detector.py --project ~/train_highlights_data/MY_VIDEO
"""

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ── Tuneables ─────────────────────────────────────────────────────────────
FRAME_INTERVAL_SEC = 3      # seconds between sampled frames
DARK_THRESH        = 45     # mean brightness below this = tunnel/dark, dropped
FLOW_SMOOTH_WIN    = 5      # rolling-median window for flow
STATIONARY_PCTL    = 20     # bottom N% of smoothed flow = candidate stationary


def _load_frames(project_dir: Path) -> list[dict]:
    files = sorted(glob.glob(str(project_dir / 'frames' / 'frame_*.jpg')))
    if not files:
        raise SystemExit(f'No frames in {project_dir / "frames"}')
    return [{'idx': i, 't': i * FRAME_INTERVAL_SEC, 'path': p}
            for i, p in enumerate(files)]


def _flow_and_brightness(frames: list[dict]) -> None:
    print(f'  Computing optical flow + brightness for {len(frames)} frames...')
    prev = None
    for rec in frames:
        img = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(img, (320, 180))
        rec['brightness'] = float(small.mean())
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            rec['flow'] = float(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).mean())
        else:
            rec['flow'] = 0.0
        prev = small


def _stationary_prob(frames: list[dict]) -> np.ndarray:
    """Map smoothed flow to a 0..1 'stationary probability' (1 = still)."""
    flows = np.array([r['flow'] for r in frames])
    half = FLOW_SMOOTH_WIN // 2
    padded = np.pad(flows, half, mode='edge')
    sm = np.array([np.median(padded[i:i + FLOW_SMOOTH_WIN]) for i in range(len(flows))])
    # invert + normalise: low flow -> high prob
    lo, hi = sm.min(), sm.max()
    prob = 1.0 - (sm - lo) / (hi - lo + 1e-8)
    for r, p, s in zip(frames, prob, sm):
        r['flow_smooth'] = float(s)
        r['stationary_prob'] = float(p)
    return prob


PLATFORM_SCENES = {
    'train_station/platform' #,
    # 'railroad_track',
    # 'train_railway',
}
PLATFORM_SCORE_THRESH = 0.1   # summed prob of platform scenes above this = platform


def _run_places365(candidates: list[dict]) -> None:
    print(f'  Running Places365 on {len(candidates)} candidate frame(s)...')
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
    sd = {k.replace('module.', ''): v for k, v in ckpt['state_dict'].items()}
    model.load_state_dict(sd)
    model.eval().to(device)

    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    for rec in candidates:
        img = tf(Image.open(rec['path']).convert('RGB')).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = model(img).softmax(dim=-1).squeeze(0).cpu().numpy()
        rec['platform_score'] = float(probs[plat_idx].sum())
        rec['is_platform'] = rec['platform_score'] >= PLATFORM_SCORE_THRESH


def _plot(frames: list[dict], stations: list[dict], out_png: Path) -> None:
    t = np.array([r['t'] / 60 for r in frames])        # minutes
    prob = np.array([r['stationary_prob'] for r in frames])
    dark = np.array([r['brightness'] < DARK_THRESH for r in frames])
    plat = np.array([r.get('is_platform', False) for r in frames])
    pscore = np.array([r.get('platform_score', 0.0) for r in frames])

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, prob, lw=0.8, color='steelblue', label='Stationary prob.')
    ax.plot(t, pscore, lw=0.9, color='green', alpha=0.7, label='Platform score (max of 3 prompts)')
    ax.fill_between(t, 0, 1, where=dark, color='gray', alpha=0.25,
                    label='Dark (tunnel, dropped)')
    if plat.any():
        ax.scatter(t[plat], prob[plat], color='red', s=40, zorder=5,
                   label='Platform detected')
    for i, s in enumerate(stations, 1):
        ax.axvspan(s['start_sec'] / 60, s['end_sec'] / 60,
                   color='orange', alpha=0.20,
                   label='Station cluster' if i == 1 else None)
        ax.text(s['center_sec'] / 60, 1.0, f'S{i}', ha='center',
                va='bottom', fontsize=8, color='darkorange')
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('P(stationary)')
    ax.set_ylim(0, 1.02)
    ax.set_title('Station-frame detection')
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f'  Saved plot: {out_png}')


def _cluster_stations(frames: list[dict], gap_sec: float = 60.0,
                      min_frames: int = 3) -> list[dict]:
    """Group platform frames into station clusters (split when the time gap
    between consecutive platform frames exceeds gap_sec). A cluster must have
    at least min_frames platform frames to count as a station."""
    plat = [r for r in frames if r.get('is_platform')]
    plat.sort(key=lambda r: r['t'])
    clusters, cur = [], []
    for r in plat:
        if cur and r['t'] - cur[-1]['t'] > gap_sec:
            clusters.append(cur); cur = []
        cur.append(r)
    if cur:
        clusters.append(cur)
    out = []
    for c in clusters:
        if len(c) < min_frames:
            continue
        ts = [r['t'] for r in c]
        out.append({'start_sec': min(ts), 'end_sec': max(ts),
                    'center_sec': sum(ts) / len(ts), 'n_frames': len(c)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Detect station/platform frames.')
    ap.add_argument('--project', '-p', required=True)
    ap.add_argument('--all-frames', action='store_true',
                    help='Run YOLO on every frame, not just candidate '
                         'stationary non-dark frames (slower).')
    args = ap.parse_args()

    project_dir = Path(args.project).expanduser().resolve()
    frames = _load_frames(project_dir)

    _flow_and_brightness(frames)
    _stationary_prob(frames)

    thr = np.percentile([r['stationary_prob'] for r in frames], 100 - STATIONARY_PCTL)
    candidates = [r for r in frames
                  if r['stationary_prob'] >= thr and r['brightness'] >= DARK_THRESH]
    print(f'  {len(candidates)} candidate stationary (non-dark) frames.')

    _run_places365(frames if args.all_frames else candidates)

    n_plat = sum(1 for r in frames if r.get('is_platform'))
    print(f'  Platform frames: {n_plat}')

    stations = _cluster_stations(frames)
    print(f'  Detected {len(stations)} station cluster(s):')
    for i, s in enumerate(stations, 1):
        m, sec = divmod(int(s['center_sec']), 60)
        print(f'    {i}. ~{m:02d}:{sec:02d}  ({s["n_frames"]} frame(s))')

    _plot(frames, stations, project_dir / 'platform_detection.png')


if __name__ == '__main__':
    main()