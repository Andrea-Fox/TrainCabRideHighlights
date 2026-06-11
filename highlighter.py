# highlighter.py
import numpy as np
from sklearn.metrics.pairwise import cosine_distances

def trim_tunnel_content(highlights: list, boundaries: list,
                        frames: list, cfg: dict) -> tuple:
    """
    Ensure no clip contains more than max_tunnel_sec of consecutive
    tunnel content. Trims the clip boundary if needed.
    """
    max_tunnel_sec = cfg['highlights'].get('max_tunnel_sec', 10)
    trimmed_boundaries = []

    for h, (start, end) in zip(highlights, boundaries):
        # Get all frames within this clip window
        clip_frames = [
            r for r in frames
            if r['timestamp'] >= start and r['timestamp'] <= end
        ]

        # Find runs of tunnel frames
        tunnel_run_start = None
        new_end = end

        for rec in clip_frames:
            if rec.get('brightness', 255) < cfg['detection']['tunnel_brightness']:
                if tunnel_run_start is None:
                    tunnel_run_start = rec['timestamp']
                elif rec['timestamp'] - tunnel_run_start > max_tunnel_sec:
                    # Trim clip to just before tunnel run started
                    new_end = min(new_end, tunnel_run_start + max_tunnel_sec)
                    break
            else:
                tunnel_run_start = None

        trimmed_boundaries.append((start, new_end))

    return trimmed_boundaries


def _trim_stationary_start(boundaries: list, frames: list) -> list:
    """
    If a clip opens on a stationary section, advance the start time to the
    last stationary frame of that initial run — i.e. the moment just before
    the train starts moving, so the clip begins with motion.
    """
    sorted_frames = sorted(frames, key=lambda r: r['timestamp'])
    trimmed       = []

    for (start, end) in boundaries:
        # Frames that fall within this clip, in time order
        clip_frames = [r for r in sorted_frames if start <= r['timestamp'] <= end]

        last_stationary_t = None
        for rec in clip_frames:
            if rec.get('is_stationary', False):
                last_stationary_t = rec['timestamp']
            else:
                break   # first moving frame — stop scanning

        if last_stationary_t is not None and last_stationary_t < end:
            start = last_stationary_t   # start at the last stopped frame

        trimmed.append((start, end))

    n_trimmed = sum(
        1 for (orig_s, _), (new_s, _) in zip(boundaries, trimmed)
        if new_s != orig_s
    )
    if n_trimmed:
        print(f'  Trimmed stationary opening from {n_trimmed} clip(s).')

    return trimmed


MAX_CLIPS = 30

def select_highlights(frames_to_process: list, frames: list,
                      embedding_matrix: np.ndarray,
                      cfg: dict,
                      journey_start: float = 0) -> tuple:
    highlights = _select_candidates(frames_to_process, cfg)

    # Cap to MAX_CLIPS by keeping highest-scored candidates
    if len(highlights) > MAX_CLIPS:
        highlights = sorted(highlights, key=lambda r: -r['combined_score'])[:MAX_CLIPS]
        highlights.sort(key=lambda r: r['timestamp'])
        print(f'  Capped to {MAX_CLIPS} clips.')

    durations  = _compute_durations(highlights, frames_to_process, cfg)
    highlights, durations = _merge_nearby(highlights, durations, cfg)
    boundaries = _compute_boundaries(highlights, durations, cfg, journey_start)
    boundaries = _trim_stationary_start(boundaries, frames)

    print(f'  {len(highlights)} highlights selected.')
    return highlights, durations, boundaries



# ── Candidate selection ───────────────────────────────────────────────────

def _select_candidates(frames: list, cfg: dict) -> list:
    """
    Merge candidates from all sources and deduplicate by time.
    """
    top_n_global = cfg['scoring']['top_n_global']
    top_n_local  = cfg['scoring']['top_n_local']
    dedup_gap    = cfg['highlights']['dedup_min_gap_sec']

    eligible_frames = [
        r for r in frames
        if not r.get('is_tunnel_interior', False)
        and not r.get('is_graphic', False)
        and not r.get('is_non_scenic', False)
    ]

    # Hard includes
    hard = [
        r for r in eligible_frames
        if r.get('is_tunnel_entry') or r.get('is_bridge')
        and not r.get('is_graphic', False)
        and not r.get('is_non_scenic', False)
    ]

    # Cluster highlights and representatives
    cluster_highlights = [r for r in eligible_frames if r.get('is_cluster_highlight')]
    cluster_reps       = [r for r in eligible_frames if r.get('is_cluster_rep')]



    # Top global and local
    top_global = sorted(
        [r for r in eligible_frames if not r.get('is_graphic', False)],
        key=lambda r: -r['global_score']
    )[:top_n_global]

    top_local = sorted(
        [r for r in eligible_frames if not r.get('is_graphic', False)],
        key=lambda r: -r['local_score']
    )[:top_n_local]

    # Merge and deduplicate by frame index
    seen = set()
    all_candidates = []

    

    for rec in hard + cluster_highlights + cluster_reps + top_global + top_local:
        if rec['frame_idx'] not in seen and not rec.get('is_graphic', False) \
                and not rec.get('is_non_scenic', False):
            all_candidates.append(rec)
            seen.add(rec['frame_idx'])

    # Compute combined score
    for rec in all_candidates:
        rec['combined_score'] = (
            rec['global_score']    * 0.25 +
            rec['local_score']     * 0.25 +
            rec.get('aesthetic_score', 0.0) * 0.2 +
            float(rec.get('is_tunnel_entry', False) or
                  rec.get('is_bridge', False)) * 0.15 +
            float(rec.get('is_cluster_highlight', False)) * 0.15
        )

    # Sort by score then deduplicate by time
    all_candidates.sort(key=lambda r: -r['combined_score'])
    highlights = _deduplicate_by_time(all_candidates, dedup_gap)
    highlights.sort(key=lambda r: r['timestamp'])

    return highlights


def _deduplicate_by_time(candidates: list, min_gap_sec: float) -> list:
    selected       = []
    selected_times = []
    for rec in candidates:
        t = rec['timestamp']
        if all(abs(t - st) >= min_gap_sec for st in selected_times):
            selected.append(rec)
            selected_times.append(t)
    return selected


# ── Duration computation ──────────────────────────────────────────────────

def _compute_durations(highlights: list, all_frames: list, cfg: dict) -> list:
    """
    Compute variable clip duration for each highlight based on
    its combined score and the scores of neighboring frames.
    """
    min_dur    = cfg['highlights']['min_clip_duration_sec']
    target_dur = cfg['highlights']['target_clip_duration_sec']
    max_dur    = cfg['highlights']['max_clip_duration_sec']

    all_global   = [r['global_score']   for r in all_frames]
    all_combined = [r['combined_score'] for r in highlights]

    min_global = min(all_global);   max_global = max(all_global)
    min_comb   = min(all_combined); max_comb   = max(all_combined)

    durations = []
    for h in highlights:
        neighbors = [
            r for r in all_frames
            if abs(r['timestamp'] - h['timestamp']) <= 15
            and r['frame_idx'] != h['frame_idx']
        ]
        neighbor_score = np.mean(
            [r['global_score'] for r in neighbors]
        ) if neighbors else 0.0

        norm_highlight = (h['combined_score'] - min_comb) / (max_comb - min_comb + 1e-8)
        norm_neighbor  = (neighbor_score - min_global)    / (max_global - min_global + 1e-8)

        combined  = 0.7 * norm_highlight + 0.3 * norm_neighbor
        duration  = min_dur + combined * (max_dur - min_dur)
        duration  = float(np.clip(duration, min_dur, max_dur))
        durations.append(duration)

    return durations


# ── Merge nearby clips ────────────────────────────────────────────────────

def _merge_nearby(highlights: list, durations: list, cfg: dict) -> tuple:
    """
    Merge highlights whose clip windows are closer than merge_gap_sec.
    """
    merge_gap = cfg['highlights']['merge_gap_sec']

    merged_highlights = []
    merged_durations  = []

    i = 0
    while i < len(highlights):
        h = highlights[i]
        d = durations[i]

        while i + 1 < len(highlights):
            next_h       = highlights[i + 1]
            next_d       = durations[i + 1]
            current_end  = h['timestamp'] + d * 0.6
            next_start   = next_h['timestamp'] - next_d * 0.4

            if next_start - current_end <= merge_gap:
                new_start = h['timestamp'] - d * 0.4
                new_end   = next_h['timestamp'] + next_d * 0.6
                d = new_end - new_start
                i += 1
            else:
                break

        merged_highlights.append(h)
        merged_durations.append(d)
        i += 1

    print(f'  After merge: {len(highlights)} → {len(merged_highlights)} clips')
    return merged_highlights, merged_durations


# ── Boundary computation ──────────────────────────────────────────────────

def _compute_boundaries(highlights: list, durations: list,
                        cfg: dict, journey_start: float = 0) -> list:
    """
    Compute non-overlapping clip boundaries.
    Ensures no content is shown twice.
    """
    merge_gap     = cfg['highlights']['merge_gap_sec']
    before_ratio  = cfg['highlights']['clip_before_ratio']
    after_ratio   = cfg['highlights']['clip_after_ratio']

    boundaries = []

    for i, (h, d) in enumerate(zip(highlights, durations)):
        start = h['timestamp'] - d * before_ratio
        end   = h['timestamp'] + d * after_ratio

        start = max(start, journey_start)
        # Cap against previous clip end
        if i > 0:
            start = max(start, boundaries[i-1][1])

        # Cap against next clip natural start
        if i < len(highlights) - 1:
            next_h = highlights[i+1]
            next_d = durations[i+1]
            next_natural_start = next_h['timestamp'] - next_d * before_ratio
            end = min(end, next_natural_start)

        # Ensure valid range
        if start >= end:
            start = h['timestamp'] - 5
            end   = h['timestamp'] + 5

        boundaries.append((start, end))

    # Second pass: merge boundaries still too close
    merged_boundaries   = [boundaries[0]]
    merged_highlights_f = [highlights[0]]
    merged_durations_f  = [durations[0]]

    for i in range(1, len(boundaries)):
        gap = boundaries[i][0] - merged_boundaries[-1][1]
        if gap <= merge_gap:
            merged_boundaries[-1] = (
                merged_boundaries[-1][0], boundaries[i][1]
            )
        else:
            merged_boundaries.append(boundaries[i])
            merged_highlights_f.append(highlights[i])
            merged_durations_f.append(durations[i])

    return merged_boundaries