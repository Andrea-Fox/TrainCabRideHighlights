#!/usr/bin/env python3
"""
inspect_platform_scores.py — print per-frame platform detection scores for a
project directory, to help tune the platform_score_threshold in config.yaml.

Usage:
    python inspect_platform_scores.py <project_dir> [--config config.yaml]
                                      [--stationary-only] [--csv out.csv]

Output columns:
    frame  timestamp  is_stationary  platform_score  [STOP?]

STOP? is flagged for frames that would be selected as station-stop candidates
(is_stationary=True AND score >= threshold).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml


def _load_frames(project_dir: Path) -> list[dict]:
    meta_path = project_dir / 'frames' / 'frames_meta.json'
    if not meta_path.exists():
        sys.exit(f'frames_meta.json not found in {project_dir / "frames"}')
    meta = json.loads(meta_path.read_text())

    import glob
    paths = sorted(glob.glob(str(project_dir / 'frames' / 'frame_*.jpg')))
    if not paths:
        sys.exit(f'No frame_*.jpg found in {project_dir / "frames"}')

    interval_sec = meta.get('interval_sec', 3)
    frames = [
        {'frame_idx': i, 'timestamp': i * interval_sec, 'path': p}
        for i, p in enumerate(paths)
    ]
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('project_dir', help='Path to the project directory '
                        '(must contain a frames/ subfolder)')
    parser.add_argument('--config', default='config.yaml',
                        help='Path to config.yaml (default: config.yaml)')
    parser.add_argument('--stationary-only', action='store_true',
                        help='Only print frames where is_stationary=True')
    parser.add_argument('--csv', metavar='FILE',
                        help='Also save results to a CSV file')
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    if not project_dir.is_dir():
        sys.exit(f'Not a directory: {project_dir}')

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # ── Load CLIP ─────────────────────────────────────────────────────────
    import clip
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_name = cfg.get('embeddings', {}).get('model', 'ViT-B/32')
    print(f'Loading CLIP {model_name} on {device}…')
    clip_model, clip_preprocess = clip.load(model_name, device=device)

    # ── Load frames ───────────────────────────────────────────────────────
    frames = _load_frames(project_dir)
    print(f'Loaded {len(frames)} frames from {project_dir / "frames"}')

    # ── Run stationary + platform detection ───────────────────────────────
    from detector import _detect_stationary, _detect_platforms
    print('Running stationary detection…')
    frames = _detect_stationary(frames, cfg)
    print('Running platform detection…')
    frames = _detect_platforms(frames, cfg, clip_model, clip_preprocess, device)

    threshold = cfg['detection'].get('platform_score_threshold', -0.02)
    rows = frames if not args.stationary_only else [r for r in frames if r['is_stationary']]

    # ── Print table ───────────────────────────────────────────────────────
    scores = [r['platform_score'] for r in frames]
    stat_scores = [r['platform_score'] for r in frames if r['is_stationary']]

    print(f'\n{"─"*70}')
    print(f'  All frames  : min={min(scores):.4f}  max={max(scores):.4f}  '
          f'mean={sum(scores)/len(scores):.4f}')
    if stat_scores:
        print(f'  Stationary  : min={min(stat_scores):.4f}  max={max(stat_scores):.4f}  '
              f'mean={sum(stat_scores)/len(stat_scores):.4f}')
    print(f'  Threshold   : {threshold:.4f}')
    print(f'{"─"*70}')

    header = f'{"frame":>6}  {"time(s)":>8}  {"stationary":>10}  {"platform_score":>14}  {"STOP?":>5}'
    print(header)
    print('─' * len(header))

    csv_rows = []
    for r in rows:
        is_stop = r['is_stationary'] and r['platform_score'] >= threshold
        flag = '<-- STOP' if is_stop else ''
        print(f'{r["frame_idx"]:6d}  {r["timestamp"]:8.1f}  '
              f'{"yes" if r["is_stationary"] else "no":>10}  '
              f'{r["platform_score"]:14.4f}  {flag}')
        csv_rows.append({
            'frame_idx': r['frame_idx'],
            'timestamp': r['timestamp'],
            'is_stationary': r['is_stationary'],
            'platform_score': round(r['platform_score'], 6),
            'is_stop_candidate': is_stop,
        })

    n_stop = sum(1 for r in csv_rows if r['is_stop_candidate'])
    print(f'\n  Stop candidates at threshold {threshold:.4f}: {n_stop}')

    # ── Optional CSV export ───────────────────────────────────────────────
    if args.csv:
        out = Path(args.csv)
        with open(out, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f'  CSV saved to: {out}')


if __name__ == '__main__':
    main()
