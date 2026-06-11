# main.py
from html import parser

import yaml
import argparse
import torch
import numpy as np
from pathlib import Path

from downloader  import download_video
from extractor   import extract_frames
from embedder    import load_clip, compute_embeddings
from detector    import detect_all
from scorer      import compute_scores
from highlighter import select_highlights
from editor      import extract_clips, add_transitions, concatenate
from thumbnail    import (generate_thumbnails, extract_stations, confirm_stations,
                          _get_country_code, _confirm_country)
from aesthetic   import load_aesthetic_predictor, compute_aesthetic_scores


BASE_DIR = Path.home() / 'train_highlights_data'


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_project_dir(title: str) -> Path:
    """
    Create a project folder named after the video title.
    """
    safe_title = ''.join(
        c for c in title if c.isalnum() or c in (' ', '-', '_')
    ).strip().replace(' ', '_')

    project_dir = BASE_DIR / safe_title
    project_dir.mkdir(parents=True, exist_ok=True)
    return project_dir


def _confirm_journey(title: str) -> tuple:
    """
    Extract and confirm stations + country codes before processing starts.
    Returns (origin, destination, origin_cc, dest_cc).
    """
    print('\n' + '─' * 60)
    print('  Journey confirmation')
    print('─' * 60)

    origin, destination = extract_stations(title)
    origin, destination = confirm_stations(origin, destination)

    print('\n  Fetching country codes...')
    origin_cc = _get_country_code(origin)      if origin      else None
    dest_cc   = _get_country_code(destination) if destination else None
    origin_cc = _confirm_country(origin,      origin_cc)
    dest_cc   = _confirm_country(destination, dest_cc)

    print(f'\n  ✓  {origin} ({origin_cc or "?"})  →  {destination} ({dest_cc or "?"})')
    print('─' * 60 + '\n')
    return origin, destination, origin_cc, dest_cc

def load_or_compute_embeddings(frames, cfg, clip_model, clip_preprocess,
                                device, project_dir):
    """
    Load embeddings from cache if available, otherwise compute and save.
    """
    cache_dir  = project_dir / 'embeddings'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / 'embeddings.npy'

    if cache_path.exists():
        print(f'  Loading cached embeddings from {cache_path}...')
        embedding_matrix = np.load(str(cache_path))

        # Restore embeddings into frame records
        for i, rec in enumerate(frames):
            rec['embedding'] = embedding_matrix[i]

        print(f'  Embedding matrix shape: {embedding_matrix.shape}')
        return frames, embedding_matrix

    print('  No cache found — computing embeddings...')
    frames, embedding_matrix = compute_embeddings(
        frames, cfg, clip_model, clip_preprocess, device
    )
    np.save(str(cache_path), embedding_matrix)
    print(f'  Embeddings cached to {cache_path}')
    return frames, embedding_matrix


def main():

    np.random.seed(42)

    parser = argparse.ArgumentParser(
        description='Train cab ride highlight extractor'
    )
    parser.add_argument('--config', default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--url',    default=None,
                        help='YouTube URL (overrides config)')
    parser.add_argument('--input',  default=None,
                        help='Local video path (overrides config)')
    
    parser.add_argument('--skip', default=0, type=int,
                    help='Skip the first N seconds of the video')
    parser.add_argument('--map', default='no', choices=['yes', 'no'],
                    help='Whether the video contains a route map intro (default: no)')
    
    parser.add_argument('--skip-end', default=0, type=int,
                    help='Skip the last N seconds of the video (closing titles)')

    args = parser.parse_args()

    cfg    = load_config(args.config)
    
    cfg['skip_sec'] = args.skip
    cfg['has_map']  = args.map == 'yes'
    cfg['skip_end_sec'] = args.skip_end


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # ── Step 1: Get video ────────────────────────────────────────────────
    if args.url or cfg['video']['url']:
        url = args.url or cfg['video']['url']
        print('\n[1/8] Downloading video...')

        # Download to a temp location first to get the title
        temp_dir = BASE_DIR / 'temp'
        temp_dir.mkdir(parents=True, exist_ok=True)


        import yt_dlp
        with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
            info  = ydl.extract_info(url, download=False)
            title = info.get('title', 'unknown_video')
            # Sanitize title for use as filename
            safe_title = ''.join(
                c for c in title if c.isalnum() or c in (' ', '-', '_')
            ).strip().replace(' ', '_')
            print(f'  Title: {title}')
            channel_name = info.get('uploader', '')
            channel_url  = info.get('uploader_url', '')
            print(f'  Title:   {title}')
            print(f'  Channel: {channel_name} ({channel_url})')

        # ── Confirm journey before downloading ───────────────────────────
        origin, destination, origin_cc, dest_cc = _confirm_journey(title)

        journey_name = f'{origin} - {destination}' if origin and destination else safe_title
        project_dir = get_project_dir(journey_name)
        videos_dir  = project_dir / 'videos'
        videos_dir.mkdir(parents=True, exist_ok=True)

        video_path  = download_video(url, temp_dir, cfg, title=safe_title)

        # Move to project folder named after journey
        project_dir = get_project_dir(journey_name)
        videos_dir  = project_dir / 'videos'
        videos_dir.mkdir(parents=True, exist_ok=True)
        final_path  = videos_dir / video_path.name
        video_path.rename(final_path)
        video_path  = final_path

    elif args.input or cfg['video']['input']:
        video_path  = Path(args.input or cfg['video']['local_path'])
        title       = video_path.stem  # use filename as title
        channel_name = ''
        channel_url  = ''
        project_dir = get_project_dir(title)
        print(f'\n[1/8] Using local video: {video_path}')
        # project_dir = get_project_dir(video_path.stem)
        # the video input is flodrer + video.mp4, so we can use the folder name as project dir
        project_dir = video_path.parent.parent
        print(f'\n[1/8] Using local video: {video_path}')

        # ── Confirm journey before processing ────────────────────────────
        origin, destination, origin_cc, dest_cc = _confirm_journey(title)

    else:
        raise ValueError('Provide either a YouTube URL or a local video path.')

    print(f'  Project folder: {project_dir}')

    # ── Step 2: Extract frames ───────────────────────────────────────────
    print('\n[2/8] Extracting frames...')
    frames_dir = project_dir / 'frames'
    frames, video_duration = extract_frames(video_path, project_dir, cfg, skip_sec=args.skip)

    # ── Step 3: Load CLIP ────────────────────────────────────────────────
    print('\n[3/8] Loading CLIP...')
    clip_model, clip_preprocess = load_clip(cfg, device)

    aesthetic_clip_model = None
    aesthetic_clip_preprocess = None
    aesthetic_mlp = None
    if cfg.get('aesthetic', {}).get('enabled', True):
        print('\n[3b/8] Loading aesthetic predictor...')
        aesthetic_clip_model, aesthetic_clip_preprocess, aesthetic_mlp = \
            load_aesthetic_predictor(device)

    # ── Step 4: Compute or load embeddings ───────────────────────────────
    print('\n[4/8] Computing CLIP embeddings...')
    frames, embedding_matrix = load_or_compute_embeddings(
        frames, cfg, clip_model, clip_preprocess, device, project_dir
    )

    # ── Step 5: Run detectors ────────────────────────────────────────────
    print('\n[5/8] Running detectors...')
    frames, journey_start, map_start, map_end = detect_all(
        frames, cfg, clip_model, clip_preprocess, device
    )

    # ── Step 6: Score and cluster ────────────────────────────────────────
    print('\n[6/8] Scoring and clustering...')
    frames_to_process = [
        r for r in frames if r['timestamp'] >= journey_start
    ]
    process_indices = [
        i for i, r in enumerate(frames) if r['timestamp'] >= journey_start
    ]
    embedding_matrix_journey = embedding_matrix[process_indices]

    frames_to_process, embedding_matrix_journey = compute_scores(
        frames_to_process, embedding_matrix_journey, video_duration, cfg
    )

    # ── Step 6b: Aesthetic scoring ───────────────────────────────────────
    if aesthetic_mlp is not None:
        print('\n[6b/8] Running aesthetic scoring...')
        aesthetic_cache = project_dir / 'embeddings' / 'aesthetic_scores.npy'
        frames_to_process = compute_aesthetic_scores(
            frames_to_process,
            aesthetic_clip_model, aesthetic_clip_preprocess,
            aesthetic_mlp, device,
            batch_size=cfg['embeddings']['batch_size'],
            cache_path=aesthetic_cache,
        )
    else:
        for rec in frames_to_process:
            rec.setdefault('aesthetic_score', 0.0)

    # ── Save frame data cache (used by make_short.py) ────────────────────
    import json as _json

    class _NumpyEncoder(_json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, __import__('numpy').bool_):    return bool(obj)
            if isinstance(obj, __import__('numpy').integer):  return int(obj)
            if isinstance(obj, __import__('numpy').floating): return float(obj)
            return super().default(obj)

    _CACHE_KEYS = [
        'frame_idx', 'timestamp', 'path', 'brightness',
        'global_score', 'local_score', 'aesthetic_score',
        'cluster', 'is_cluster_rep', 'is_cluster_highlight',
        'is_tunnel_interior', 'is_tunnel_entry', 'is_bridge',
        'is_stationary', 'is_graphic', 'is_non_scenic',
    ]
    _frame_cache = {
        'journey_start': journey_start,
        'frames': [{k: rec.get(k) for k in _CACHE_KEYS} for rec in frames_to_process],
    }
    _frame_cache_path = project_dir / 'embeddings' / 'frame_data.json'
    with open(_frame_cache_path, 'w') as _f:
        _json.dump(_frame_cache, _f, cls=_NumpyEncoder)
    print(f'  Frame data cached to {_frame_cache_path}')

    # ── Step 7: Select highlights ────────────────────────────────────────
    print('\n[7/8] Selecting highlights...')
    
    highlights, durations, boundaries = select_highlights(
        frames_to_process, frames,
        embedding_matrix_journey, cfg,
        journey_start=journey_start
    )

    # ── Step 8: Edit and export ──────────────────────────────────────────
    print('\n[8/8] Extracting clips...')
    clip_paths = extract_clips(
        video_path, highlights, boundaries,
        map_start, map_end, journey_start,
        project_dir, cfg,
        frames_to_process=frames_to_process  # needed for preview
    )

    print('\nAdding transitions...')
    clip_paths_faded = add_transitions(clip_paths, project_dir, cfg)

    print('\nConcatenating final reel...')
    reel_path = concatenate(clip_paths_faded, project_dir)

    print(f'\n✓ Done! Highlight reel saved to: {reel_path}')
    print(f'  Original duration : {video_duration/60:.1f} min')
    probe = __import__('ffmpeg').probe(str(reel_path))
    reel_duration = float(probe['format']['duration'])
    print(f'  Reel duration     : {reel_duration/60:.1f} min')
    print(f'  Compression ratio : {video_duration/reel_duration:.1f}x')

    # ── Step 9: Thumbnails ───────────────────────────────────────────────────────────
    print('\nGenerating thumbnails...')    
    *thumbs, origin, destination = generate_thumbnails(
        frames_to_process,
        embedding_matrix_journey,
        title,
        project_dir,
        clip_model=clip_model,
        clip_preprocess=clip_preprocess,
        device=device,
        origin=origin,
        destination=destination,
        origin_cc=origin_cc,
        dest_cc=dest_cc,
    )
    for i, t in enumerate(thumbs):
        label = 'average' if i == 0 else f'top-{i}'
        print(f'  Thumbnail ({label}): {t}')

    # ── Save journey metadata (used by make_short.py) ────────────────────
    import json as _json_j
    (project_dir / 'journey.json').write_text(
        _json_j.dumps({
            'origin'     : origin,
            'destination': destination,
            'origin_cc'  : origin_cc,
            'dest_cc'    : dest_cc,
        }),
        encoding='utf-8',
    )
    print('  Journey metadata saved to journey.json')

    #  Step 10: generate video description
    from description  import generate_video_description
    output_path = generate_video_description( title        = title,
        channel_name = channel_name,
        video_url    = args.url or cfg['video']['url'],
        channel_url  = channel_url,
        project_dir  = project_dir,
        origin       = origin,
        destination  = destination )
    print(f'\nDone! Description saved to: {output_path}')


    from description import generate_video_description, generate_video_title_file

    title_file_path = generate_video_title_file(
        origin       = origin,
        destination  = destination,
        channel_name = channel_name,
        project_dir  = project_dir
    )
    print(f'  Title saved to: {title_file_path}')

if __name__ == '__main__':
    main()