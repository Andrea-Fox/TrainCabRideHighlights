# editor.py
import time
import ffmpeg
import numpy as np
from pathlib import Path

def create_preview_intro_old(video_path: Path, frames_to_process: list,
                         output_dir: Path, cfg: dict) -> Path:
    """
    Create a preview intro with the 2-3 highest scoring frames,
    one per cluster, joined with crossfades.
    """
    import ffmpeg
    from pathlib import Path

    clips_dir    = output_dir / 'clips'
    clips_dir.mkdir(parents=True, exist_ok=True)

    n_preview     = cfg['intro']['n_preview_clips']   # 2 or 3
    clip_duration = cfg['intro']['preview_clip_sec']  # 5
    xfade_dur     = cfg['intro']['xfade_duration']    # 0.5
    video_duration = _get_duration(video_path)

    # ── Select best frame per cluster ────────────────────────────────────
    # For each cluster, find the highest combined_score frame
    cluster_best = {}
    for rec in frames_to_process:
        c = rec.get('cluster')
        if c is None:
            continue
        rec_score = rec.get('combined_score', rec.get('global_score', 0.0))
        best_score = cluster_best[c].get('combined_score', cluster_best[c].get('global_score', 0.0)) if c in cluster_best else -1
        if rec_score > best_score:
            cluster_best[c] = rec

    # Sort clusters by their best frame score and take top n_preview
    top_frames = sorted(
        cluster_best.values(),
        key=lambda r: r.get('combined_score', r.get('global_score', 0.0))
    )[:n_preview]

    # Sort chronologically so the preview flows naturally
    top_frames.sort(key=lambda r: r['timestamp'])

    print(f'  Preview frames selected:')
    for f in top_frames:
        print(f'    t={f["timestamp"]:.0f}s  cluster={f["cluster"]}  '
              f'score={f.get("combined_score", f.get("global_score", 0.0)):.3f}')

    # ── Extract short clips around each frame ────────────────────────────
    preview_clips = []
    before = clip_duration * 0.4
    after  = clip_duration * 0.6

    for i, rec in enumerate(top_frames):
        start    = max(0, rec['timestamp'] - before)
        end      = min(video_duration, rec['timestamp'] + after)
        out_path = clips_dir / f'preview_{i+1:02d}.mp4'

        (
            ffmpeg
            .input(str(video_path), ss=start, t=end - start)
            .output(str(out_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        preview_clips.append(out_path)

    # ── Re-encode clips to h264 for xfade compatibility ──────────────────
    encoded_clips = []
    for i, p in enumerate(preview_clips):
        out_path = clips_dir / f'preview_{i+1:02d}_enc.mp4'
        (
            ffmpeg
            .input(str(p))
            .output(
                str(out_path),
                vcodec='libx264', acodec='aac',
                crf=cfg['transitions']['crf'],
                preset=cfg['transitions']['preset'],
                loglevel='error'
            )
            .overwrite_output()
            .run()
        )
        encoded_clips.append(out_path)

    # ── Apply xfade between clips ─────────────────────────────────────────
    # xfade offset = duration of first clip - xfade_duration
    preview_path = clips_dir / 'preview_intro.mp4'

    if len(encoded_clips) == 1:
        # No crossfade needed
        encoded_clips[0].rename(preview_path)

    elif len(encoded_clips) == 2:
        d0     = _get_duration(encoded_clips[0])
        offset = d0 - xfade_dur
        (
            ffmpeg
            .filter(
                [ffmpeg.input(str(encoded_clips[0])),
                 ffmpeg.input(str(encoded_clips[1]))],
                'xfade',
                transition='fade',
                duration=xfade_dur,
                offset=offset
            )
            .output(str(preview_path), vcodec='libx264', acodec='aac',
                    crf=cfg['transitions']['crf'],
                    preset=cfg['transitions']['preset'],
                    loglevel='error')
            .overwrite_output()
            .run()
        )

    elif len(encoded_clips) == 3:
        # Chain two xfades: first merge clip 0+1, then merge result with clip 2
        temp_path = clips_dir / 'preview_temp.mp4'
        d0        = _get_duration(encoded_clips[0])
        offset0   = d0 - xfade_dur

        (
            ffmpeg
            .filter(
                [ffmpeg.input(str(encoded_clips[0])),
                 ffmpeg.input(str(encoded_clips[1]))],
                'xfade',
                transition='fade',
                duration=xfade_dur,
                offset=offset0
            )
            .output(str(temp_path), vcodec='libx264', acodec='aac',
                    crf=cfg['transitions']['crf'],
                    preset=cfg['transitions']['preset'],
                    loglevel='error')
            .overwrite_output()
            .run()
        )

        d_temp  = _get_duration(temp_path)
        offset1 = d_temp - xfade_dur
        (
            ffmpeg
            .filter(
                [ffmpeg.input(str(temp_path)),
                 ffmpeg.input(str(encoded_clips[2]))],
                'xfade',
                transition='fade',
                duration=xfade_dur,
                offset=offset1
            )
            .output(str(preview_path), vcodec='libx264', acodec='aac',
                    crf=cfg['transitions']['crf'],
                    preset=cfg['transitions']['preset'],
                    loglevel='error')
            .overwrite_output()
            .run()
        )
        temp_path.unlink()

    print(f'  Preview intro saved: {preview_path}')
    return preview_path

def create_preview_intro(video_path: Path, frames_to_process: list,
                         output_dir: Path, cfg: dict) -> Path:
    """
    Create a preview intro with the 2-3 highest scoring frames,
    one per cluster, joined with either xfade or fade to black.
    """
    clips_dir        = output_dir / 'clips'
    clips_dir.mkdir(parents=True, exist_ok=True)

    n_preview        = cfg['intro']['n_preview_clips']
    clip_duration    = cfg['intro']['preview_clip_sec']
    xfade_dur        = cfg['transitions']['fade_duration_sec']
    crf              = cfg['transitions']['crf']
    preset           = cfg['transitions']['preset']
    intro_transition = cfg['transitions'].get('intro_transition', 'xfade')
    video_duration   = _get_duration(video_path)

    # ── Select best frame per cluster ────────────────────────────────────
    cluster_best = {}
    for rec in frames_to_process:
        c = rec.get('cluster')
        if c is None:
            continue
        
        # Exclude map, graphic, tunnel interior and stationary frames
        if rec.get('map_score', 0) > 0:
            continue
        if rec.get('is_graphic', False):
            continue
        if rec.get('is_tunnel_interior', False):
            continue
        if rec.get('is_stationary', False):
            continue

        rec_score  = rec.get('combined_score', rec.get('global_score', 0.0))
        best_score = cluster_best[c].get('combined_score', cluster_best[c].get('global_score', 0.0)) if c in cluster_best else -1
        if rec_score > best_score:
            cluster_best[c] = rec

    top_frames = sorted(
        cluster_best.values(),
        key=lambda r: r.get('combined_score', r.get('global_score', 0.0)),
        reverse=True
    )[:n_preview]

    # Sort chronologically so preview flows naturally
    top_frames.sort(key=lambda r: r['timestamp'])

    print(f'  Preview frames selected:')
    for f in top_frames:
        print(f'    t={f["timestamp"]:.0f}s  cluster={f["cluster"]}  '
              f'score={f.get("combined_score", f.get("global_score", 0.0)):.3f}')

    # ── Extract short clips around each frame ─────────────────────────────
    before = clip_duration * 0.4
    after  = clip_duration * 0.6

    preview_clips = []
    for i, rec in enumerate(top_frames):
        start    = max(0, rec['timestamp'] - before)
        end      = min(video_duration, rec['timestamp'] + after)
        out_path = clips_dir / f'preview_{i+1:02d}.mp4'
        (
            ffmpeg
            .input(str(video_path), ss=start, t=end - start)
            .output(str(out_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        preview_clips.append(out_path)

    # ── Re-encode to h264 for filter compatibility ────────────────────────
    encoded_clips = []
    for i, p in enumerate(preview_clips):
        out_path = clips_dir / f'preview_{i+1:02d}_enc.mp4'
        (
            ffmpeg
            .input(str(p))
            .output(str(out_path), vcodec='libx264', acodec='aac',
                    crf=crf, preset=preset, pix_fmt='yuv420p', loglevel='error')
            .overwrite_output()
            .run()
        )
        encoded_clips.append(out_path)

    preview_path = clips_dir / 'preview_intro.mp4'

    # ── Apply transitions ─────────────────────────────────────────────────
    if intro_transition == 'fade':
        # Fade to black between clips
        faded_clips = []
        for i, p in enumerate(encoded_clips):
            clip_dur    = _get_duration(p)
            fade_out_st = clip_dur - xfade_dur
            out_path    = clips_dir / f'preview_{i+1:02d}_faded.mp4'

            # First clip: fade out only
            # Middle and last clips: fade in and out
            if i == 0:
                vf = f'fade=t=out:st={fade_out_st:.3f}:d={xfade_dur}'
            else:
                vf = (f'fade=t=in:st=0:d={xfade_dur},'
                      f'fade=t=out:st={fade_out_st:.3f}:d={xfade_dur}')

            (
                ffmpeg
                .input(str(p))
                .output(str(out_path), vf=vf, vcodec='libx264', acodec='aac',
                        crf=crf, preset=preset, pix_fmt='yuv420p', loglevel='error')
                .overwrite_output()
                .run()
            )
            faded_clips.append(out_path)

        # Concatenate faded clips
        concat_file = clips_dir / 'preview_concat.txt'
        with open(concat_file, 'w') as f:
            for p in faded_clips:
                f.write(f"file '{Path(p).resolve()}'\n")
        (
            ffmpeg
            .input(str(concat_file), format='concat', safe=0)
            .output(str(preview_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )

    else:
        # xfade: smooth crossfade between clips
        if len(encoded_clips) == 1:
            import shutil
            shutil.copy(str(encoded_clips[0]), str(preview_path))


        elif len(encoded_clips) == 2:
            _xfade_two_clips(
                encoded_clips[0], encoded_clips[1],
                preview_path, xfade_dur, crf, preset
            )

        elif len(encoded_clips) == 3:
            temp_path = clips_dir / 'preview_temp.mp4'
            _xfade_two_clips(
                encoded_clips[0], encoded_clips[1],
                temp_path, xfade_dur, crf, preset
            )
            _xfade_two_clips(
                temp_path, encoded_clips[2],
                preview_path, xfade_dur, crf, preset
            )
            temp_path.unlink()


    # ── Add fade to black at end to transition into map ───────────────────
    preview_duration = _get_duration(preview_path)
    fade_out_start   = preview_duration - xfade_dur
    final_preview    = clips_dir / 'preview_intro_faded.mp4'
    (
        ffmpeg
        .input(str(preview_path))
        .output(
            str(final_preview),
            vf=f'fade=t=out:st={fade_out_start:.3f}:d={xfade_dur}',
            af=f'afade=t=out:st={fade_out_start:.3f}:d={xfade_dur}',  # audio fade too
            vcodec='libx264', acodec='aac',
            crf=crf, preset=preset, pix_fmt='yuv420p', loglevel='error'
        )
        .overwrite_output()
        .run()
    )
    preview_path.unlink()
    print(f'  Preview intro saved: {final_preview}')
    return final_preview


def extract_clips(video_path: Path, highlights: list, boundaries: list,
                  map_start: float, map_end: float, journey_start: float,
                  output_dir: Path, cfg: dict,
                  frames_to_process: list = None,
                  route_map_intro_path: Path = None) -> tuple:
    """
    Extract intro (map), highlight clips, and arrival segment.
    Returns (clip_paths, n_prefix_clips) where n_prefix_clips is the number
    of clips prepended before the highlight clips (preview intro + map intro).
    """
    clips_dir        = output_dir / 'clips'
    clips_dir.mkdir(parents=True, exist_ok=True)
    interval_sec     = cfg['frames']['interval_sec']
    arrival_duration = cfg['arrival']['duration_sec']
    video_duration   = _get_duration(video_path)
    arrival_start    = video_duration - arrival_duration
    clip_paths       = []
    n_prefix_clips   = 0

    # ── Preview intro ─────────────────────────────────────────────────────────
    if frames_to_process is not None:
        preview_path = create_preview_intro(
            video_path, frames_to_process, output_dir, cfg
        )
        clip_paths.append(preview_path)
        n_prefix_clips += 1

    # ── Animated route map intro ──────────────────────────────────────────────
    if route_map_intro_path is not None and route_map_intro_path.exists():
        clip_paths.append(route_map_intro_path)
        n_prefix_clips += 1
        print(f'  Route map intro: {route_map_intro_path}')

    # ── Map intro ──────────────────────────────────────────────────
    intro_path  = clips_dir / 'intro.mp4'
    intro_start = map_start + interval_sec
    intro_dur   = map_end - intro_start

    if intro_dur > 0:
        (
            ffmpeg
            .input(str(video_path), ss=intro_start, t=intro_dur)
            .output(str(intro_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        clip_paths.append(intro_path)
        n_prefix_clips += 1
        print(f'  Intro: {intro_start:.0f}s → {map_end:.0f}s '
              f'({intro_dur:.0f}s)')
        
    print(f'  journey_start: {journey_start:.0f}s')
    print(f'  First highlight: t={highlights[0]["timestamp"]:.0f}s')
    print(f'  First boundary: {boundaries[0][0]:.0f}s → {boundaries[0][1]:.0f}s')

    # ── Highlight clips ───────────────────────────────────────────────────
    for i, (h, (start, end)) in enumerate(zip(highlights, boundaries)):
        start = max(journey_start, start, cfg['skip_sec'])  # ensure we don't start before journey or skip_sec

        # Cap end so it does not overlap with arrival segment
        end = min(end, arrival_start)

        if start >= end:
            print(f'  Clip {i+1:02d}: skipped (overlaps with arrival)')
            continue

        out_path     = clips_dir / f'highlight_{i+1:02d}_{int(h["timestamp"])}s.mp4'
        trimmed_path = clips_dir / f'highlight_{i+1:02d}_{int(h["timestamp"])}s_trimmed.mp4'
        (
            ffmpeg
            .input(str(video_path), ss=start, t=end - start)
            .output(str(out_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        # Trim dark tunnel sections while preserving entry
        final_path = _trim_dark_sections(
            out_path, trimmed_path,
            brightness_thresh   = cfg['detection']['tunnel_brightness'],
            max_dark_sec        = cfg['highlights'].get('max_tunnel_sec', 10),
            entry_grace_sec     = cfg['highlights'].get('tunnel_entry_grace_sec', 3.0)
        )


        # Replace original with trimmed version if trimming occurred
        if final_path != out_path:
            out_path.unlink()
            final_path.rename(out_path)

        clip_paths.append(out_path)
        print(f'  Clip {i+1:02d}: {start:.0f}s → {end:.0f}s ({end-start:.1f}s)')


    # ── Arrival segment ───────────────────────────────────────────────────
    skip_end_sec   = cfg['arrival'].get('skip_end_sec', 0)
    arrival_end    = video_duration - skip_end_sec
    arrival_start  = arrival_end - arrival_duration

    # Ensure arrival doesn't start before journey
    arrival_start  = max(arrival_start, journey_start)

    # Cut arrival clip the moment the train stops (first stationary frame
    # after arrival_start), so we don't linger after the final station stop.
    # Never search past arrival_end so that skip_end_sec is a hard cap.
    if frames_to_process:
        stop_frames = [
            r for r in frames_to_process
            if arrival_start <= r['timestamp'] < arrival_end
            and r.get('is_stationary', False)
        ]
        if stop_frames:
            arrival_end = stop_frames[0]['timestamp']
            print(f'  Train stopped at {arrival_end:.0f}s — trimming arrival end.')

    # Extract arrival clip
    arrival_path = clips_dir / 'arrival.mp4'
    (
        ffmpeg
        .input(str(video_path), ss=arrival_start, t=arrival_end - arrival_start)
        .output(str(arrival_path), c='copy', loglevel='error')
        .overwrite_output()
        .run()
    )
    clip_paths.append(arrival_path)

    print(f'  Arrival: {arrival_start:.0f}s → {arrival_end:.0f}s '
          f'({arrival_end - arrival_start:.1f}s)')

    return clip_paths, n_prefix_clips, arrival_start

def add_transitions(clip_paths: list, output_dir: Path, cfg: dict) -> list:
    """
    Re-encode clips with fade in/out transitions.
    Returns list of faded clip paths.
    """
    fade_dur = cfg['transitions']['fade_duration_sec']
    crf      = cfg['transitions']['crf']
    preset   = cfg['transitions']['preset']

    faded_dir = output_dir / 'clips_faded'
    faded_dir.mkdir(parents=True, exist_ok=True)

    faded_paths = []
    n_total     = len(clip_paths)
    times       = []

    print(f'  Adding transitions to {n_total} clips...')

    for i, p in enumerate(clip_paths):
        t0          = time.time()
        clip_dur    = _get_duration(p)
        fade_out_st = clip_dur - fade_dur
        out_path    = faded_dir / f'faded_{p.name}'

        video_transition = cfg['transitions'].get('video_transition', 'fade')

        if video_transition == 'xfade':
            vf = None
        else:
            vf = (f'fade=t=in:st=0:d={fade_dur},'
                  f'fade=t=out:st={fade_out_st:.3f}:d={fade_dur}')

        (
            ffmpeg
            .input(str(p))
            .output(
                str(out_path),
                vf=vf,
                acodec='aac',
                vcodec='libx264',
                crf=crf,
                preset=preset,
                pix_fmt='yuv420p',
                loglevel='error'
            )
            .overwrite_output()
            .run()
        )

        faded_paths.append(out_path)
        elapsed  = time.time() - t0
        times.append(elapsed)
        avg_time  = np.mean(times)
        remaining = avg_time * (n_total - (i + 1))
        print(f'  [{i+1}/{n_total}] done in {elapsed:.1f}s '
              f'— est. remaining: {remaining:.0f}s '
              f'({remaining/60:.1f} min)')

    return faded_paths


def concatenate(clip_paths: list, output_dir: Path) -> Path:
    """
    Concatenate all clips into a single highlight reel.
    Returns path to final reel.
    """
    concat_file = output_dir / 'concat_list.txt'
    with open(concat_file, 'w') as f:
        for p in clip_paths:
            f.write(f"file '{Path(p).resolve()}'\n")

    reel_path = output_dir / f'{output_dir.name}.mp4'
    (
        ffmpeg
        .input(str(concat_file), format='concat', safe=0)
        .output(str(reel_path), c='copy', loglevel='error')
        .overwrite_output()
        .run()
    )

    probe    = ffmpeg.probe(str(reel_path))
    duration = float(probe['format']['duration'])
    print(f'  Reel saved: {reel_path}')
    print(f'  Duration: {duration:.0f}s ({duration/60:.1f} min)')

    return reel_path


# ── Helper ────────────────────────────────────────────────────────────────

def _get_duration(video_path) -> float:
    probe = ffmpeg.probe(str(video_path))
    return float(probe['format']['duration'])

def _xfade_two_clips(clip1: Path, clip2: Path, output: Path,
                     duration: float, crf: int, preset: str):
    """
    Apply xfade (video) and acrossfade (audio) between two clips.
    """
    import subprocess
    d1     = _get_duration(clip1)
    offset = d1 - duration

    cmd = [
        'ffmpeg', '-y',
        '-i', str(clip1),
        '-i', str(clip2),
        '-filter_complex',
        (
            f'[0:v][1:v]xfade=transition=fade:duration={duration}:offset={offset}[v];'
            f'[0:a][1:a]acrossfade=d={duration}[a]'
        ),
        '-map', '[v]',
        '-map', '[a]',
        '-vcodec', 'libx264',
        '-acodec', 'aac',
        '-crf', str(crf),
        '-preset', preset,
        '-pix_fmt', 'yuv420p',
        '-loglevel', 'error',
        str(output)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError('xfade failed.')
    
def _trim_dark_sections(input_path: Path, output_path: Path,
                         brightness_thresh: int, max_dark_sec: int,
                         entry_grace_sec: float = 3.0) -> Path:
    """
    Trim sustained dark sections from a clip.
    Preserves the first entry_grace_sec so tunnel entries are kept.
    """
    import subprocess

    cmd = [
        'ffmpeg', '-i', str(input_path),
        '-vf', f'blackdetect=d={max_dark_sec}:pix_th={brightness_thresh/255:.3f}',
        '-an', '-f', 'null', '-',
        '-loglevel', 'info'
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Parse blackdetect output
    dark_sections = []
    for line in result.stderr.split('\n'):
        if 'black_start' in line:
            parts = {}
            for token in line.split():
                if ':' in token:
                    k, v = token.split(':', 1)
                    try:
                        parts[k] = float(v)
                    except ValueError:
                        pass
            if 'black_start' in parts and 'black_end' in parts:
                dark_sections.append((parts['black_start'], parts['black_end']))

    if not dark_sections:
        return input_path

    clip_duration = _get_duration(input_path)
    new_end       = clip_duration

    for dark_start, dark_end in dark_sections:
        dark_duration = dark_end - dark_start
        # Skip dark sections at the very start (tunnel entries)
        if dark_start < entry_grace_sec:
            continue
        if dark_duration >= max_dark_sec:
            new_end = min(new_end, dark_start)
            break

    if new_end < clip_duration - 1:
        print(f'    Trimmed tunnel interior: cut at {new_end:.1f}s '
              f'(saved {clip_duration - new_end:.1f}s of darkness)')
        (
            ffmpeg
            .input(str(input_path), t=new_end)
            .output(str(output_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        return output_path

    return input_path