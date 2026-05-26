# scorer.py
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_distances


def compute_scores(frames_to_process: list, embedding_matrix: np.ndarray,
                   video_duration: float, cfg: dict) -> tuple:
    """
    Compute global score, local segment score, and cluster assignments.
    Returns (frames_to_process, embedding_matrix_journey).
    """
    # Get indices of frames to process in the full frames list
    process_indices = [i for i, r in enumerate(frames_to_process)]
    embedding_matrix_journey = embedding_matrix

    # ── Global score ──────────────────────────────────────────────────────
    mean_embedding   = embedding_matrix_journey.mean(axis=0, keepdims=True)
    global_distances = cosine_distances(
        embedding_matrix_journey, mean_embedding
    ).flatten()

    for i, rec in enumerate(frames_to_process):
        rec['global_score'] = float(global_distances[i])

    print('  Global scores computed.')

    # ── Local segment score ───────────────────────────────────────────────
    seg_dur  = cfg['scoring']['segment_duration_sec']
    seg_over = cfg['scoring']['segment_overlap_sec']
    seg_step = seg_dur - seg_over

    for rec in frames_to_process:
        rec['local_score']       = 0.0
        rec['local_rank_count']  = 0

    timestamps  = np.array([r['timestamp'] for r in frames_to_process])
    start       = timestamps[0]
    n_segments  = 0

    while start < timestamps[-1]:
        end     = start + seg_dur
        mask    = (timestamps >= start) & (timestamps < end)
        indices = np.where(mask)[0]

        if len(indices) > 1:
            seg_emb   = embedding_matrix_journey[indices]
            seg_mean  = seg_emb.mean(axis=0, keepdims=True)
            seg_dists = cosine_distances(seg_emb, seg_mean).flatten()
            ranked    = np.argsort(-seg_dists)

            for rank, local_i in enumerate(ranked):
                global_i = indices[local_i]
                frames_to_process[global_i]['local_score']      += 1.0 / (rank + 1)
                frames_to_process[global_i]['local_rank_count'] += 1

            n_segments += 1

        start += seg_step

    for rec in frames_to_process:
        if rec['local_rank_count'] > 0:
            rec['local_score'] /= rec['local_rank_count']

    print(f'  Local scores computed over {n_segments} segments.')

    # ── Clustering ────────────────────────────────────────────────────────
    n_clusters = cfg['scoring']['n_clusters']
    kmeans     = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(embedding_matrix_journey)

    for i, rec in enumerate(frames_to_process):
        rec['cluster'] = int(kmeans.labels_[i])

    # For each cluster find representative and highlight
    for c in range(n_clusters):
        cluster_indices = [
            i for i, r in enumerate(frames_to_process) if r['cluster'] == c
        ]
        cluster_embs = embedding_matrix_journey[cluster_indices]
        centroid     = kmeans.cluster_centers_[c:c+1]
        dists        = cosine_distances(cluster_embs, centroid).flatten()

        rep_idx  = cluster_indices[np.argmin(dists)]
        high_idx = cluster_indices[np.argmax(dists)]

        frames_to_process[rep_idx]['is_cluster_rep']       = True
        frames_to_process[high_idx]['is_cluster_highlight'] = True

    # Ensure all frames have these flags
    for rec in frames_to_process:
        rec.setdefault('is_cluster_rep',       False)
        rec.setdefault('is_cluster_highlight', False)

    print(f'  Clustering done ({n_clusters} clusters).')
    return frames_to_process, embedding_matrix_journey