# preview_intro.py
"""
Standalone script to preview which frames would be selected for the intro reel.
Useful for checking the selection before running the full pipeline.

Usage:
    python preview_intro.py --project ~/train_highlights_data/MY_VIDEO
"""

import argparse
import numpy as np
import glob
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt


BASE_DIR = Path.home() / 'train_highlights_data'


def main():
    parser = argparse.ArgumentParser(
        description='Preview intro frames for a processed project'
    )
    parser.add_argument('--project',  required=True,
                        help='Path to project folder')
    parser.add_argument('--n',        default=3, type=int,
                        help='Number of preview frames (default: 3)')
    args = parser.parse_args()

    project_dir = Path(args.project)

    # ── Load frames ───────────────────────────────────────────────────────
    frame_files = sorted(glob.glob(str(project_dir / 'frames' / 'frame_*.jpg')))
    if not frame_files:
        raise RuntimeError(f'No frames found — run full pipeline first.')

    frames = [
        {'frame_idx': i, 'timestamp': i * 3, 'path': path}
        for i, path in enumerate(frame_files)
    ]

    # ── Load embeddings ───────────────────────────────────────────────────
    emb_path = project_dir / 'embeddings' / 'embeddings.npy'
    if not emb_path.exists():
        raise RuntimeError(f'No embeddings found — run full pipeline first.')

    embedding_matrix = np.load(str(emb_path))
    for i, rec in enumerate(frames):
        rec['embedding'] = embedding_matrix[i]
        rec['cluster']   = None  # will be set below

    # ── Cluster ───────────────────────────────────────────────────────────
    from sklearn.cluster import KMeans
    from sklearn.metrics.pairwise import cosine_distances

    n_clusters = 10
    kmeans     = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(embedding_matrix)

    for i, rec in enumerate(frames):
        rec['cluster']       = int(kmeans.labels_[i])
        rec['global_score']  = 0.0
        rec['combined_score'] = 0.0

    # Global scores
    mean_emb  = embedding_matrix.mean(axis=0, keepdims=True)
    distances = cosine_distances(embedding_matrix, mean_emb).flatten()
    for i, rec in enumerate(frames):
        rec['global_score']   = float(distances[i])
        rec['combined_score'] = float(distances[i])

    # ── Select best frame per cluster ─────────────────────────────────────
    cluster_best = {}
    for rec in frames:
        c         = rec['cluster']
        rec_score = rec.get('combined_score', rec.get('global_score', 0.0))
        best_score = cluster_best[c].get('combined_score', 0.0) if c in cluster_best else -1
        if rec_score > best_score:
            cluster_best[c] = rec

    top_frames = sorted(
        cluster_best.values(),
        key=lambda r: r.get('combined_score', r.get('global_score', 0.0)),
        reverse=True
    )[:args.n]

    top_frames.sort(key=lambda r: r['timestamp'])

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, len(top_frames), figsize=(7 * len(top_frames), 5))
    if len(top_frames) == 1:
        axes = [axes]

    for ax, rec in zip(axes, top_frames):
        img = Image.open(rec['path'])
        ax.imshow(img)
        ax.set_title(
            f't={rec["timestamp"]:.0f}s\n'
            f'cluster={rec["cluster"]}\n'
            f'score={rec["combined_score"]:.3f}'
        )
        ax.axis('off')

    plt.suptitle(f'Preview intro frames ({len(top_frames)} selected)', fontsize=14)
    plt.tight_layout()
    plt.savefig(str(project_dir / 'preview_intro_check.png'), dpi=150)
    plt.show()
    print(f'\nSaved preview to: {project_dir / "preview_intro_check.png"}')


if __name__ == '__main__':
    main()