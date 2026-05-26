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
from thumbnail    import generate_thumbnails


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
        

        project_dir = get_project_dir(safe_title)
        videos_dir  = project_dir / 'videos'
        videos_dir.mkdir(parents=True, exist_ok=True)

        video_path  = download_video(url, temp_dir, cfg, title=safe_title)

        # Move to project folder named after video
        project_dir = get_project_dir(safe_title)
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
        # print(f'\n[1/8] Using local video: {video_path}')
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
    thumb_a, thumb_b, origin, destination = generate_thumbnails(
        frames_to_process,
        embedding_matrix_journey,
        title,
        project_dir,
        clip_model=clip_model,
        clip_preprocess=clip_preprocess,
        device=device
    )
    print(f'  Thumbnail A (average): {thumb_a}')
    print(f'  Thumbnail B (diverse): {thumb_b}')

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