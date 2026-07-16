# detector.py
import cv2
import clip
import torch
import numpy as np
from PIL import Image
from pathlib import Path


# ── Text prompts ──────────────────────────────────────────────────────────

TUNNEL_BRIGHTNESS_PROMPTS = None  # brightness-based, no CLIP needed

BRIDGE_PROMPTS = [
    'a train crossing a bridge',
    'a railway viaduct',
    'a train on a bridge over a river',
    'railway bridge with open sky on both sides',
]
NOT_BRIDGE_PROMPTS = [
    'train in a tunnel',
    'train at a station',
    'train in countryside',
    'train in a forest',
]

MAP_PROMPTS = [
    'a map showing a train route',
    'a railway route map',
    'a geographic map with a highlighted path',
    'a map with a colored line showing a journey',
]
NOT_MAP_PROMPTS = [
    'a train moving through landscape',
    'view from a train window',
    'train tracks in countryside',
    'a train station',
]

GRAPHIC_PROMPTS = [
    'a graphic overlay on a video',
    'text on screen',
    'a logo or watermark on a video',
    'a title card or channel graphic',
]
NOT_GRAPHIC_PROMPTS = [
    'a train moving through landscape',
    'view from a train window',
    'train tracks in countryside',
]

NON_SCENIC_PROMPTS = [
    'a blank or solid color screen',
    'a white or overexposed screen',
    'camera lens obscured or covered',
    'frozen or glitched video frame',
    'camera pointing at the interior of a vehicle cab',
    'camera pointing at the ceiling or floor',
    'heavy lens flare blocking the view',
]
NOT_NON_SCENIC_PROMPTS = [
    'scenic train journey through landscape',
    'view from a train cab showing the track ahead',
    'train tracks through countryside or mountains',
    'panoramic view from a moving train',
]


def detect_all(frames: list, cfg: dict, clip_model=None, clip_preprocess=None,
               device='cpu') -> tuple:
    """
    Run all detectors on frames.
    Returns (frames, journey_start, map_start, map_end).
    """
    frames = _detect_stationary(frames, cfg)
    frames = _detect_tunnels(frames, cfg)
    frames, map_start, map_end, journey_start = _detect_map(
        frames, cfg, clip_model, clip_preprocess, device
    )
    frames = _detect_bridges(frames, cfg, clip_model, clip_preprocess, device)
    frames = _detect_graphics(frames, cfg, clip_model, clip_preprocess, device)
    frames = _detect_non_scenic(frames, cfg, clip_model, clip_preprocess, device)

    return frames, journey_start, map_start, map_end


# ── Stationary detector ───────────────────────────────────────────────────

def _detect_stationary_old(frames: list, cfg: dict) -> list:
    """
    Flag frames where the train is stationary using optical flow.
    """
    thresh = cfg['detection']['optical_flow_thresh']
    prev_gray = None

    for rec in frames:
        img  = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        img  = cv2.resize(img, (320, 180))

        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, img, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2).mean()
        else:
            magnitude = 0.0

        rec['flow']          = float(magnitude)
        rec['is_stationary'] = magnitude < thresh
        prev_gray = img

    n = sum(r['is_stationary'] for r in frames)
    print(f'  Stationary frames: {n}/{len(frames)}')
    return frames

def _detect_stationary(frames: list, cfg: dict) -> list:
    """
    Estimate speed from optical flow in the lower part of the frame
    (nearby ground moves fastest) and flag low-speed frames as stationary.
    """
    thresh = cfg['detection']['optical_flow_thresh']  # low value now = slow/stopped
    prev_gray = None
    for rec in frames:
        img = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (320, 180))
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, img, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
            speed = mag[120:, :].mean()   # bottom third = ground/track
        else:
            speed = 0.0
        rec['flow'] = rec['speed'] = float(speed)
        rec['is_stationary'] = speed < thresh
        prev_gray = img
    n = sum(r['is_stationary'] for r in frames)
    print(f'  Stationary/slow frames: {n}/{len(frames)}')
    return frames


# ── Tunnel detector ───────────────────────────────────────────────────────

def _detect_tunnels(frames: list, cfg: dict) -> list:
    brightness_thresh = cfg['detection']['tunnel_brightness']
    min_consecutive   = cfg['detection']['tunnel_min_frames']

    for rec in frames:
        img = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        rec['brightness'] = float(img.mean())

    # Flag tunnel entries AND tunnel interior frames
    tunnel_entries  = set()
    tunnel_interior = set()
    dark_run        = 0

    for i, rec in enumerate(frames):
        if rec['brightness'] < brightness_thresh:
            dark_run += 1
            if dark_run == min_consecutive:
                # Flag entry
                entry_idx = i - min_consecutive + 1
                tunnel_entries.add(frames[entry_idx]['frame_idx'])
            if dark_run > min_consecutive:
                # Flag interior
                tunnel_interior.add(rec['frame_idx'])
        else:
            dark_run = 0

    for rec in frames:
        rec['is_tunnel_entry']    = rec['frame_idx'] in tunnel_entries
        rec['is_tunnel_interior'] = rec['frame_idx'] in tunnel_interior

    print(f'  Tunnel entries:  {len(tunnel_entries)}')
    print(f'  Tunnel interior: {len(tunnel_interior)} frames')
    return frames


# ── Map detector ──────────────────────────────────────────────────────────

def _detect_map(frames: list, cfg: dict, clip_model, clip_preprocess,
                device: str) -> tuple:

    if not cfg.get('has_map', False):
        print('  No map intro — processing full video.')
        for rec in frames:
            rec['map_score'] = 0.0
        return frames, 0, 0, 0

    # Run map detection
    print('  Detecting map intro...')
    if not cfg.get('has_map', False):
        print('  No map intro — processing full video.')
        for rec in frames:
            rec['map_score'] = 0.0
        return frames, 0, 0, 0

    # Run map detection
    print('  Detecting map intro...')
    n_check      = cfg['detection']['map_check_frames']
    min_frames   = cfg['detection']['map_min_frames']
    buffer_start = cfg['detection']['map_buffer_start_sec']
    buffer_end   = cfg['detection']['map_buffer_end_sec']
    interval_sec = cfg['frames']['interval_sec']
    threshold    = cfg['detection'].get('map_score_threshold', 0.05)

    all_prompts  = MAP_PROMPTS + NOT_MAP_PROMPTS
    text_tokens  = clip.tokenize(all_prompts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    map_scores = []
    for rec in frames[:min(n_check, len(frames))]:
        img = clip_preprocess(
            Image.open(rec['path']).convert('RGB')
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            img_features = clip_model.encode_image(img)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            sims = (img_features @ text_features.T).squeeze(0).cpu().numpy()

        score = sims[:len(MAP_PROMPTS)].mean() - sims[len(MAP_PROMPTS):].mean()
        rec['map_score'] = float(score)
        map_scores.append(score)

    map_indices = [i for i, s in enumerate(map_scores) if s > threshold]

    if map_indices:
        map_start     = max(0, frames[map_indices[0]]['timestamp']  - buffer_start)
        map_end       = frames[map_indices[-1]]['timestamp'] + buffer_end
        journey_start = map_end + interval_sec
        print(f'  Map detected: {map_start:.0f}s → {map_end:.0f}s')
        print(f'  Journey starts at: {journey_start:.0f}s')
    else:
        print('  No map detected in first frames — using full video.')
        map_start     = 0
        map_end       = 0
        journey_start = 0

    return frames, map_start, map_end, journey_start


# ── Bridge detector ───────────────────────────────────────────────────────

def _detect_bridges(frames: list, cfg: dict, clip_model, clip_preprocess,
                    device: str) -> list:
    """
    Flag bridge frames using CLIP zero-shot classification.
    Requires embeddings to already be stored in frame records.
    """
    top_n       = cfg['detection']['bridge_top_n']
    all_prompts = BRIDGE_PROMPTS + NOT_BRIDGE_PROMPTS
    text_tokens = clip.tokenize(all_prompts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    for rec in frames:
        img = clip_preprocess(
            Image.open(rec['path']).convert('RGB')
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            img_features = clip_model.encode_image(img)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            sims = (img_features @ text_features.T).squeeze(0).cpu().numpy()

        rec['bridge_score'] = float(
            sims[:len(BRIDGE_PROMPTS)].mean() - sims[len(BRIDGE_PROMPTS):].mean()
        )

    threshold = sorted(
        [r['bridge_score'] for r in frames], reverse=True
    )[min(top_n, len(frames)) - 1]

    for rec in frames:
        rec['is_bridge'] = rec['bridge_score'] >= threshold

    print(f'  Bridge candidates: {sum(r["is_bridge"] for r in frames)}')
    return frames


# ── Graphics detector ─────────────────────────────────────────────────────

def _detect_graphics(frames: list, cfg: dict, clip_model, clip_preprocess,
                     device: str) -> list:
    """
    Flag frames that are likely channel graphics or overlays to exclude.
    """
    all_prompts = GRAPHIC_PROMPTS + NOT_GRAPHIC_PROMPTS
    text_tokens = clip.tokenize(all_prompts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    for rec in frames:
        img = clip_preprocess(
            Image.open(rec['path']).convert('RGB')
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            img_features = clip_model.encode_image(img)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            sims = (img_features @ text_features.T).squeeze(0).cpu().numpy()

        rec['graphic_score'] = float(
            sims[:len(GRAPHIC_PROMPTS)].mean() - sims[len(GRAPHIC_PROMPTS):].mean()
        )
        rec['is_graphic'] = rec['graphic_score'] > 0

    n = sum(r['is_graphic'] for r in frames)
    print(f'  Graphic frames flagged: {n}')
    return frames


# ── Non-scenic detector ───────────────────────────────────────────────────

def _detect_non_scenic(frames: list, cfg: dict, clip_model, clip_preprocess,
                       device: str) -> list:
    """
    Flag frames that are not showing actual scenery:
      - Overexposed / near-white frames (camera pointing at bright light)
      - Frozen video feed (near-zero pixel change between consecutive frames)
      - CLIP-based non-scenic content (cab interior, obscured lens, glitches)
    """
    overexposed_thresh = cfg['detection'].get('overexposed_brightness', 220)
    frozen_diff_thresh = cfg['detection'].get('frozen_frame_diff_thresh', 2.0)
    clip_threshold     = cfg['detection'].get('non_scenic_score_threshold', 0.05)

    all_prompts = NON_SCENIC_PROMPTS + NOT_NON_SCENIC_PROMPTS
    text_tokens = clip.tokenize(all_prompts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    prev_gray = None

    for rec in frames:
        img_gray = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        img_gray = cv2.resize(img_gray, (320, 180))

        # Overexposed / blank frame (bright solid color)
        is_overexposed = float(img_gray.mean()) > overexposed_thresh

        # Frozen frame: near-zero mean absolute difference from previous frame
        # (distinguishable from stationary train — the entire pixel grid is static)
        if prev_gray is not None:
            mad = float(np.abs(img_gray.astype(np.float32) - prev_gray.astype(np.float32)).mean())
        else:
            mad = frozen_diff_thresh + 1.0  # first frame: not frozen
        is_frozen = mad < frozen_diff_thresh and not rec.get('is_tunnel_interior', False)
        prev_gray = img_gray

        # CLIP-based non-scenic classification
        img_pil = clip_preprocess(
            Image.open(rec['path']).convert('RGB')
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            img_features = clip_model.encode_image(img_pil)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            sims = (img_features @ text_features.T).squeeze(0).cpu().numpy()

        clip_score = float(
            sims[:len(NON_SCENIC_PROMPTS)].mean() - sims[len(NON_SCENIC_PROMPTS):].mean()
        )

        rec['non_scenic_score'] = clip_score
        rec['is_overexposed']   = is_overexposed
        rec['is_frozen']        = is_frozen
        rec['is_non_scenic']    = is_overexposed or is_frozen or (clip_score > clip_threshold)

    n_total       = sum(r['is_non_scenic']  for r in frames)
    n_overexposed = sum(r['is_overexposed'] for r in frames)
    n_frozen      = sum(r['is_frozen']      for r in frames)
    print(f'  Non-scenic frames flagged: {n_total} '
          f'(overexposed: {n_overexposed}, frozen: {n_frozen})')
    return frames


# ── Platform detector ─────────────────────────────────────────────────────

PLATFORM_PROMPTS = [
    'train stopped at a railway station with platform alongside',
    'railway station canopy or roof seen from a train cab',
    'train cab view at a station stop with structures close by',
    'station building and platform edge seen from inside a train',
]
NOT_PLATFORM_PROMPTS = [
    'open railway tracks through countryside with no station',
    'train moving through fields or forest',
    'rural scenery with tracks stretching ahead and no buildings',
    'empty railway line with no platform or station',
]


def _detect_platforms(frames: list, cfg: dict, clip_model, clip_preprocess,
                      device: str) -> list:
    """
    Flag frames where a station platform is visible, using CLIP zero-shot
    classification. Sets 'has_platform' and 'platform_score' on each frame.
    """
    threshold   = cfg['detection'].get('platform_score_threshold', 0.05)
    all_prompts = PLATFORM_PROMPTS + NOT_PLATFORM_PROMPTS
    text_tokens = clip.tokenize(all_prompts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    for rec in frames:
        img = clip_preprocess(
            Image.open(rec['path']).convert('RGB')
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            img_features = clip_model.encode_image(img)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            sims = (img_features @ text_features.T).squeeze(0).cpu().numpy()

        score = float(
            sims[:len(PLATFORM_PROMPTS)].mean() - sims[len(PLATFORM_PROMPTS):].mean()
        )
        rec['platform_score'] = score
        rec['has_platform']   = score > threshold

    n = sum(r['has_platform'] for r in frames)
    print(f'  Platform frames detected: {n}/{len(frames)}')
    return frames


def detect_station_stops(frames: list, cfg: dict) -> list:
    """
    Detect timestamps (seconds into the video) where the train is stopped at
    a station, using stationary-frame clusters (optical flow) as the sole
    criterion.

    Consecutive stationary frames are grouped into clusters; each cluster is
    treated as one station stop.  Short clusters in the middle of the video
    are discarded as noise (train briefly stopped to let another train pass
    on a single-track line, etc.) using station_stop_min_frames.

    Edge cases — first and last cluster:
      The video may start just as the train departs (only 1-2 stationary
      frames at the very beginning before motion begins) or end before the
      train has fully stopped at the final station.  These edge clusters use
      a lower threshold (station_stop_edge_min_frames, default 1) so they
      are not thrown away along with genuine noise clusters.

    Assumes _detect_stationary() has already been run on `frames`.
    Returns a sorted list of float timestamps (seconds).
    """
    min_gap_sec     = cfg['detection'].get('station_stop_min_gap_sec',    30.0)
    min_frames      = cfg['detection'].get('station_stop_min_frames',       3)
    edge_min_frames = cfg['detection'].get('station_stop_edge_min_frames',  1)

    stationary_frames = [r for r in frames if r.get('is_stationary', False)]

    n_stat = len(stationary_frames)
    print(f'  Stationary frames: {n_stat}/{len(frames)}')

    if not stationary_frames:
        print('  No stationary frames found — no station stops detected.')
        return []

    # Group consecutive stationary frames into clusters
    groups: list[list[dict]] = []
    group = [stationary_frames[0]]
    for frame in stationary_frames[1:]:
        if frame['timestamp'] - group[-1]['timestamp'] <= min_gap_sec:
            group.append(frame)
        else:
            groups.append(group)
            group = [frame]
    groups.append(group)

    # Apply threshold: edges use the lower edge_min_frames
    timestamps = []
    n_discarded = 0
    for i, g in enumerate(groups):
        is_edge = (i == 0 or i == len(groups) - 1)
        required = edge_min_frames if is_edge else min_frames
        if len(g) >= required:
            timestamps.append((g[0]['timestamp'] + g[-1]['timestamp']) / 2.0)
        else:
            n_discarded += 1

    print(f'  Station stops detected: {len(timestamps)} '
          f'({len(groups)} clusters, {n_discarded} discarded as too short)')
    for i, t in enumerate(timestamps, 1):
        m, s = divmod(int(round(t)), 60)
        print(f'    Stop {i}: ~{m:02d}:{s:02d}')
    return timestamps


def save_station_stops(timestamps: list, project_dir) -> None:
    """
    Save the detected station-stop timestamps to
    <project_dir>/station_stops.json.

    The file contains:
      'count'     — number of stops detected
      'stops_sec' — list of floats (seconds into the video)
    """
    import json
    from pathlib import Path

    payload = {
        'count'    : len(timestamps),
        'stops_sec': [round(t, 2) for t in sorted(timestamps)],
    }
    out = Path(project_dir) / 'station_stops.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(f'  Station stops saved to: {out}  ({len(timestamps)} stop(s))')


def save_platform_scores(frames: list, project_dir) -> None:
    """
    Save per-frame platform scores and stationary flags to
    <project_dir>/platform_scores.json so downstream scripts (plotting,
    inspection) can reload them without re-running CLIP.
    """
    import json
    from pathlib import Path

    payload = [
        {
            'frame_idx'     : r['frame_idx'],
            'timestamp'     : round(r['timestamp'], 3),
            'is_stationary' : bool(r.get('is_stationary', False)),
            'platform_score': round(r['platform_score'], 6),
        }
        for r in frames
    ]
    out = Path(project_dir) / 'platform_scores.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(f'  Platform scores saved to: {out}')