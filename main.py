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


def _find_route_stations(origin, destination, video_duration, origin_cc,
                         waypoints, route_id, interactive,
                         route_reliability_max_ratio=1.5):
    """
    Find the ordered station list for the journey, trying the real-timetable
    transit-API lookup (route_transit.find_stations_via_transit_api) first,
    and falling back to the OSM relation-based lookup
    (route_stations.find_stations) if the transit API returns nothing —
    e.g. the API is temporarily unavailable, or this country/region has poor
    GTFS coverage in the Transitous data set.

    The transit-API approach is preferred because it reflects real scheduled
    services (correct calling patterns, duration matching against actual
    timetables) rather than inferring a route from OSM's track/relation data,
    which struggles on busy trunk corridors with many candidate services.
    """
    from route_transit import find_stations_via_transit_api
    from route_stations import find_stations as find_stations_osm

    station_dicts = find_stations_via_transit_api(
        origin, destination,
        video_duration_sec=video_duration,
        waypoints=waypoints,
        country_code=origin_cc,
        interactive=interactive,
        route_reliability_max_ratio=route_reliability_max_ratio,
    )

    if station_dicts:
        return station_dicts

    print('  Transit-API lookup returned no stations — '
          'falling back to OSM-based route lookup...')
    station_dicts = find_stations_osm(
        origin, destination,
        video_duration_sec=video_duration,
        country_code=origin_cc,
        route_id=route_id,
    )

    if not station_dicts:
        print('  Could not determine station list via either method — '
              'proceeding without route/progress-bar station data.')

    return station_dicts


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


def _reel_duration_min(project_dir: Path) -> "int | None":
    """
    Return the highlight reel's duration in minutes (rounded), for the
    thumbnail badge. Prefers the bar-burned reel if present, else the plain
    reel. Returns None if no reel can be found/probed — the thumbnail then
    falls back to deriving a duration from the frames.
    """
    videos_dir = project_dir / 'videos'
    candidates = []
    if videos_dir.exists():
        # Prefer a *_with_bar reel, then any other mp4 that looks like a reel.
        with_bar = sorted(videos_dir.glob('*_with_bar.mp4'))
        reels    = sorted(videos_dir.glob('*reel*.mp4')) + sorted(videos_dir.glob('*highlight*.mp4'))
        candidates = with_bar + reels
    for path in candidates:
        try:
            probe = __import__('ffmpeg').probe(str(path))
            return int(round(float(probe['format']['duration']) / 60))
        except Exception:
            continue
    return None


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
    parser.add_argument('--progress-bar', default='yes', choices=['yes', 'no'],
                    help='Add route progress bar to the highlight reel (default: yes)')
    parser.add_argument('--route-id', default=None, type=int, metavar='OSM_ID',
                    help='Force a specific OSM route relation ID for the OSM-based '
                         'fallback lookup only (the ID is printed in its candidate '
                         'list as "id=XXXXXX"). Has no effect on the primary '
                         'transit-API lookup.')
    parser.add_argument('--waypoint', '-w', action='append', default=None,
                    metavar='STATION',
                    help='Intermediate station the train is known to pass through '
                         '(repeatable, in order, e.g. -w Pardubice -w Brno). '
                         'Passed to the transit-API route lookup to sharply reduce '
                         'ambiguity between candidate real services — highly '
                         'recommended for long/trunk-line journeys.')
    parser.add_argument('--auto-route', action='store_true',
                    help='Skip the interactive route/itinerary candidate-selection '
                         'prompt and automatically pick the closest match by '
                         'duration (default: prompt when multiple real services '
                         'are plausible).')
    parser.add_argument('--gap-matching', action='store_true', default=False,
                    help='Match detected stops to timetable stations using relative '
                         'travel-time gaps (arrival/departure times from the timetable) '
                         'instead of absolute expected offsets. More robust when the '
                         'video cuts station dwell time at one or more stops. '
                         'Default: off (absolute-offset matching).')
    parser.add_argument('--thumbnails-only', action='store_true',
                    help='Only generate thumbnails (and description/title): run '
                         'through frame extraction, embeddings and scoring, then '
                         'skip highlight selection, clip editing and the progress '
                         'bar. The thumbnail badge uses the existing reel duration '
                         'if a reel is already present in videos/.')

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
        print('\n[1/11] Downloading video...')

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
        print(f'\n[1/11] Using local video: {video_path}')
        # project_dir = get_project_dir(video_path.stem)
        # the video input is flodrer + video.mp4, so we can use the folder name as project dir
        project_dir = video_path.parent.parent
        print(f'\n[1/11] Using local video: {video_path}')

        # ── Confirm journey before processing ────────────────────────────
        origin, destination, origin_cc, dest_cc = _confirm_journey(title)

    else:
        raise ValueError('Provide either a YouTube URL or a local video path.')

    print(f'  Project folder: {project_dir}')

    # ── Step 2: Extract frames ───────────────────────────────────────────
    print('\n[2/11] Extracting frames...')
    frames_dir = project_dir / 'frames'
    frames, video_duration = extract_frames(video_path, project_dir, cfg, skip_sec=args.skip)

    # ── Step 2b: Route stations ──────────────────────────────────────────
    if args.progress_bar == 'yes' and not args.thumbnails_only:
        from route_stations import save_route, load_route, get_project_dir as _rs_get_project_dir
        from station_detector import detect_stations, save_timeline, load_timeline

        route_path    = project_dir / 'route.json'
        timeline_path = project_dir / 'station_timeline.json'

        if route_path.exists():
            print('\n[2b/11] Route already computed — loading route.json')
            _route_data   = load_route(str(route_path))
            station_dicts = _route_data['stations']
        else:
            print(f'\n[2b/11] Finding stations: {origin} → {destination}')
            station_dicts = _find_route_stations(
                origin, destination, video_duration, origin_cc,
                waypoints=args.waypoint,
                route_id=args.route_id,
                interactive=not args.auto_route,
                route_reliability_max_ratio=cfg.get('route', {}).get('reliability_max_ratio', 1.5),
            )
            if station_dicts:
                save_route(station_dicts, origin, destination,
                          project_dir=project_dir)

        # Step 2c moved to after step 5b — needs pre-computed stop timestamps

    # ── Step 3: Load CLIP ────────────────────────────────────────────────
    print('\n[3/11] Loading CLIP...')
    clip_model, clip_preprocess = load_clip(cfg, device)

    aesthetic_clip_model = None
    aesthetic_clip_preprocess = None
    aesthetic_mlp = None
    if cfg.get('aesthetic', {}).get('enabled', True):
        print('\n[3b/11] Loading aesthetic predictor...')
        aesthetic_clip_model, aesthetic_clip_preprocess, aesthetic_mlp = \
            load_aesthetic_predictor(device)

    # ── Step 4: Compute or load embeddings ───────────────────────────────
    print('\n[4/11] Computing CLIP embeddings...')
    frames, embedding_matrix = load_or_compute_embeddings(
        frames, cfg, clip_model, clip_preprocess, device, project_dir
    )

    # ── Step 5: Run detectors ────────────────────────────────────────────
    print('\n[5/11] Running detectors...')
    frames, journey_start, map_start, map_end = detect_all(
        frames, cfg, clip_model, clip_preprocess, device
    )
    # ── Step 6: Build station timeline (speed-based stop detection) ────────
    if args.progress_bar == 'yes' and not args.thumbnails_only:
        # The station-stop detector (optical flow + Places365) is run and
        # cached inside detect_stations (project_dir/speed_stops.json), so it
        # executes once per project and is recycled on every later run. The
        # finished timeline itself is the outer cache: if station_timeline.json
        # already exists we skip detection + matching entirely.
        if not station_dicts:
            print('\n[6/11] Skipping station-timeline — no station data available.')
        elif timeline_path.exists():
            print('\n[6/11] Station timeline already exists — reusing station_timeline.json')
        else:
            print('\n[6/11] Building station timeline (speed-based stop detection)...')
            timeline_result, stops = detect_stations(
                frames, station_dicts, video_duration,
                use_gap_matching=args.gap_matching or cfg.get('route', {}).get('use_gap_matching', False),
                project_dir=project_dir,
            )
            save_timeline(timeline_result, stops, origin, destination, project_dir)

        # ── Step 2d: Generate animated route map intro clip ──────────────────
        route_map_intro_clip_path = project_dir / 'videos' / 'route_map_intro.mp4'
        if timeline_path.exists() and not route_map_intro_clip_path.exists():
            print('\n[7/8] Generating animated route map intro...')
            try:
                from route_map_intro import generate_route_map_intro_clip
                import ffmpeg as _ffmpeg
                _probe  = _ffmpeg.probe(str(video_path))
                _vs     = next(s for s in _probe['streams'] if s['codec_type'] == 'video')
                _src_w  = int(_vs['width'])
                _src_h  = int(_vs['height'])
                _src_fps = _vs.get('avg_frame_rate', '30/1')
                (project_dir / 'videos').mkdir(parents=True, exist_ok=True)
                generate_route_map_intro_clip(
                    timeline_path=timeline_path,
                    output_path=route_map_intro_clip_path,
                    width=_src_w,
                    height=_src_h,
                    fps=_src_fps,
                )
            except Exception as _e:
                print(f'  Route map intro generation failed (non-fatal): {_e}')
                route_map_intro_clip_path = None
        elif route_map_intro_clip_path.exists():
            print('\n[7/8] Route map intro already exists — reusing route_map_intro.mp4')
        else:
            route_map_intro_clip_path = None
    else:
        route_map_intro_clip_path = None

    # ── Step 8: Score and cluster ────────────────────────────────────────
    print('\n[8/11] Scoring and clustering...')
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

    # ── Step : Aesthetic scoring ───────────────────────────────────────
    if aesthetic_mlp is not None:
        print('\n[8b/11] Running aesthetic scoring...')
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

    reel_duration_min = None
    boundaries = None
    if args.thumbnails_only:
        print('\n[thumbnails-only] Skipping highlight selection, clip editing '
              'and progress bar.')
        reel_duration_min = _reel_duration_min(project_dir)
        if reel_duration_min is not None:
            print(f'  Using existing reel duration for thumbnail: {reel_duration_min} min')
        else:
            print('  No existing reel found — thumbnail will derive duration from frames.')
    else:
        import json as _reel_json

        # The plain (no-bar) reel and the few in-memory values the progress
        # bar needs (per-clip boundaries, prefix count, arrival start, the
        # faded-clip list) are persisted together to reel_build.json after a
        # full build. On a later run — e.g. one that only wants the progress
        # bar added — we reuse the existing reel and this metadata instead of
        # re-selecting highlights and re-encoding every clip from scratch.
        reel_path       = project_dir / f'{project_dir.name}.mp4'
        reel_build_path = project_dir / 'reel_build.json'

        clip_paths_faded  = None
        boundaries        = None
        n_prefix_clips    = 0
        arrival_src_start = None

        reuse_reel = False
        if reel_path.exists() and reel_build_path.exists():
            try:
                _meta = _reel_json.loads(reel_build_path.read_text())
                clip_paths_faded  = [Path(p) for p in _meta['clip_paths_faded']]
                boundaries        = [tuple(b) for b in _meta['boundaries']]
                n_prefix_clips    = _meta['n_prefix_clips']
                arrival_src_start = _meta['arrival_src_start']
                # Only reuse if every faded clip the bar step needs is present.
                if all(p.exists() for p in clip_paths_faded):
                    reuse_reel = True
                else:
                    print('  reel_build.json present but some faded clips are '
                          'missing — rebuilding the reel from scratch.')
            except Exception as _e:
                print(f'  Could not read reel_build.json ({_e}) — rebuilding reel.')

        if reuse_reel:
            print('\n[9-10/11] Highlight reel already built — reusing '
                  f'{reel_path.name} and its cached clip metadata; skipping '
                  'highlight selection and clip editing.')
            probe = __import__('ffmpeg').probe(str(reel_path))
            reel_duration = float(probe['format']['duration'])
            reel_duration_min = int(round(reel_duration / 60))
            print(f'  Reel duration     : {reel_duration/60:.1f} min')
        else:
            # ── Step 9: Select highlights ────────────────────────────────────
            print('\n[9/11] Selecting highlights...')

            highlights, durations, boundaries = select_highlights(
                frames_to_process, frames,
                embedding_matrix_journey, cfg,
                journey_start=journey_start
            )

            # ── Step 10: Edit and export ──────────────────────────────────────
            print('\n[10/11] Extracting clips...')
            clip_paths, n_prefix_clips, arrival_src_start = extract_clips(
                video_path, highlights, boundaries,
                map_start, map_end, journey_start,
                project_dir, cfg,
                frames_to_process=frames_to_process,  # needed for preview
                route_map_intro_path=route_map_intro_clip_path,
            )

            print('\nAdding transitions...')
            clip_paths_faded = add_transitions(clip_paths, project_dir, cfg)

            print('\nConcatenating final reel...')
            reel_path = concatenate(clip_paths_faded, project_dir)

            print(f'\n✓ Done! Highlight reel saved to: {reel_path}')
            print(f'  Original duration : {video_duration/60:.1f} min')
            probe = __import__('ffmpeg').probe(str(reel_path))
            reel_duration = float(probe['format']['duration'])
            reel_duration_min = int(round(reel_duration / 60))
            print(f'  Reel duration     : {reel_duration/60:.1f} min')
            print(f'  Compression ratio : {video_duration/reel_duration:.1f}x')

            # Persist the metadata the progress-bar step needs so a later run
            # can add the bar without redoing steps 9–10.
            reel_build_path.write_text(_reel_json.dumps({
                'reel_path'         : str(reel_path),
                'boundaries'        : [list(b) for b in boundaries],
                'n_prefix_clips'    : n_prefix_clips,
                'arrival_src_start' : arrival_src_start,
                'clip_paths_faded'  : [str(p.resolve()) for p in clip_paths_faded],
            }, indent=1))
            print(f'  Reel build metadata saved to {reel_build_path}')

        # ── Step 10b: Route progress bar on highlight reel (optional) ─────────
        if args.progress_bar == 'yes':
            timeline_path = project_dir / 'station_timeline.json'
            bar_out       = project_dir / 'videos' / (reel_path.stem + '_with_bar.mp4')
            if bar_out.exists():
                print(f'\n[10b/11] Progress-bar reel already exists — reusing '
                      f'{bar_out.name}.')
            elif timeline_path.exists():
                print('\n[10b/11] Adding route progress bar to highlight reel...')
                try:
                    from station_detector import load_timeline
                    from progress_bar import add_bar_to_reel
                    _tl_data  = load_timeline(project_dir)
                    add_bar_to_reel(
                        reel_path            = reel_path,
                        out_path             = bar_out,
                        timeline             = _tl_data['timeline'],
                        boundaries           = boundaries,
                        clip_paths_faded     = clip_paths_faded,
                        n_prefix_clips       = n_prefix_clips,
                        total_video_duration = video_duration,
                        arrival_src_start    = arrival_src_start,
                        bars_dir             = project_dir / 'progress_bars',
                        crf                  = cfg['transitions']['crf'],
                        preset               = cfg['transitions']['preset'],
                    )
                except Exception as _e:
                    print(f'  Progress bar failed (non-fatal): {_e}')
            else:
                print('\n[10b/11] No station_timeline.json — skipping progress bar.')

    # ── Step 11: Thumbnails ───────────────────────────────────────────────────────────
    print('\n[11/11] Generating thumbnails...')    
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
        duration_min=reel_duration_min,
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