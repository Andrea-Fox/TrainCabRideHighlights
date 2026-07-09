#!/usr/bin/env python3
"""
plot_platform_scores.py - scatter plot of per-frame platform detection scores.

If <project_dir>/platform_scores.json already exists (written by the main
pipeline or a previous run of this script), it is loaded directly -- no CLIP
model reload needed.  Delete the file to force a fresh detection run.

Usage:
    python plot_platform_scores.py <project_dir> [--config config.yaml]
                                   [--output scores_plot.png]
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import yaml
import matplotlib.pyplot as plt
import numpy as np


def _load_frames(project_dir):
    meta_path = project_dir / "frames" / "frames_meta.json"
    if not meta_path.exists():
        sys.exit(f"frames_meta.json not found in {project_dir / 'frames'}")
    meta = json.loads(meta_path.read_text())
    paths = sorted(glob.glob(str(project_dir / "frames" / "frame_*.jpg")))
    if not paths:
        sys.exit(f"No frame_*.jpg found in {project_dir / 'frames'}")
    interval_sec = meta.get("interval_sec", 3)
    return [
        {"frame_idx": i, "timestamp": i * interval_sec, "path": p}
        for i, p in enumerate(paths)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project_dir")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="scores_plot.png")
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    if not project_dir.is_dir():
        sys.exit(f"Not a directory: {project_dir}")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    threshold = cfg["detection"].get("platform_score_threshold", -0.02)
    scores_cache = project_dir / "platform_scores.json"

    if scores_cache.exists():
        print(f"Loading cached scores from {scores_cache}...")
        rows = json.loads(scores_cache.read_text())
    else:
        print("No platform_scores.json found -- running CLIP detection...")
        import clip, torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = cfg.get("embeddings", {}).get("model", "ViT-B/32")
        print(f"  Loading CLIP {model_name} on {device}...")
        clip_model, clip_preprocess = clip.load(model_name, device=device)

        frames = _load_frames(project_dir)
        print(f"  Loaded {len(frames)} frames")

        from detector import _detect_stationary, _detect_platforms, save_platform_scores
        frames = _detect_stationary(frames, cfg)
        frames = _detect_platforms(frames, cfg, clip_model, clip_preprocess, device)
        save_platform_scores(frames, project_dir)

        rows = [
            {
                "frame_idx":      r["frame_idx"],
                "timestamp":      r["timestamp"],
                "is_stationary":  r["is_stationary"],
                "platform_score": r["platform_score"],
            }
            for r in frames
        ]

    minutes    = np.array([r["timestamp"] / 60.0  for r in rows])
    scores     = np.array([r["platform_score"]    for r in rows])
    stationary = np.array([r["is_stationary"]     for r in rows], dtype=bool)
    is_stop    = stationary & (scores >= threshold)
    neither    = ~stationary & ~is_stop
    stat_only  = stationary  & ~is_stop

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.scatter(minutes[neither],   scores[neither],
               c="#aaaaaa", s=8,  alpha=0.5, zorder=1, label="moving")
    ax.scatter(minutes[stat_only], scores[stat_only],
               c="#f5a623", s=18, alpha=0.8, zorder=2, label="stationary (no platform)")
    ax.scatter(minutes[is_stop],   scores[is_stop],
               c="#d0021b", s=40,            zorder=3, label="station stop")
    ax.axhline(threshold, color="#d0021b", linewidth=1.2, linestyle="--",
               label=f"threshold ({threshold:.3f})")

    ax.set_xlabel("Time in video (minutes)")
    ax.set_ylabel("Platform score  (positive = platform-like)")
    ax.set_title(f"Platform detection scores -- {project_dir.name}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    n_stop = int(is_stop.sum())
    print(f"\nStop candidates at threshold {threshold:.4f}: {n_stop}")
    print(f"Scores -- min={scores.min():.4f}  max={scores.max():.4f}  mean={scores.mean():.4f}")

    plt.tight_layout()
    out = Path(args.output)
    fig.savefig(out, dpi=150)
    print(f"Plot saved to: {out}")
    plt.show()


if __name__ == "__main__":
    main()
