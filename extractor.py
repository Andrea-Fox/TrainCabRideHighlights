# extractor.py
import json
import subprocess
import glob
from pathlib import Path
import ffmpeg

_META_FILE = 'frames_meta.json'


def extract_frames(video_path: Path, output_dir: Path, cfg: dict,
                   skip_sec: int = 0) -> tuple:
    """
    Extract frames starting from skip_sec.
    If the frames folder already contains the expected number of frames for
    this video and interval, extraction is skipped and the cached frames are
    loaded directly.

    video_duration is cached to frames_meta.json so re-runs work even if the
    source video file has been moved or deleted.
    """
    interval_sec = cfg['frames']['interval_sec']

    frames_dir = output_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)

    meta_path = frames_dir / _META_FILE
    existing  = sorted(glob.glob(str(frames_dir / 'frame_*.jpg')))

    # ── Try to restore from cache (no probe needed) ───────────────────────
    if existing and meta_path.exists():
        try:
            meta           = json.loads(meta_path.read_text())
            video_duration = float(meta['video_duration'])
            effective_sec  = video_duration - skip_sec
            expected_count = int(effective_sec / interval_sec)
            if abs(len(existing) - expected_count) <= 2:
                print(f'  Frames already extracted ({len(existing)} frames) — skipping.')
                frames = [
                    {
                        'frame_idx' : i,
                        'timestamp' : skip_sec + i * interval_sec,
                        'path'      : path,
                    }
                    for i, path in enumerate(existing)
                ]
                print(f'  Video duration: {video_duration/60:.1f} minutes')
                return frames, video_duration
        except Exception:
            pass  # fall through to probe + re-extract

    # ── Probe the source video ────────────────────────────────────────────
    try:
        probe          = ffmpeg.probe(str(video_path))
        video_duration = float(probe['format']['duration'])
    except Exception:
        if existing:
            # Source video unavailable but frames are present — estimate duration
            video_duration = skip_sec + len(existing) * interval_sec
            print(f'  Warning: source video unavailable — estimating duration from '
                  f'{len(existing)} cached frames ({video_duration/60:.1f} min).')
            meta_path.write_text(json.dumps({'video_duration': video_duration,
                                             'skip_sec': skip_sec}))
            frames = [
                {
                    'frame_idx' : i,
                    'timestamp' : skip_sec + i * interval_sec,
                    'path'      : path,
                }
                for i, path in enumerate(existing)
            ]
            return frames, video_duration
        raise
    effective_sec  = video_duration - skip_sec
    expected_count = int(effective_sec / interval_sec)

    # Check again with the fresh duration (handles meta-missing but frames-present)
    if existing and abs(len(existing) - expected_count) <= 2:
        meta_path.write_text(json.dumps({'video_duration': video_duration,
                                         'skip_sec': skip_sec}))
        print(f'  Frames already extracted ({len(existing)} frames) — skipping.')
        frames = [
            {
                'frame_idx' : i,
                'timestamp' : skip_sec + i * interval_sec,
                'path'      : path,
            }
            for i, path in enumerate(existing)
        ]
        print(f'  Video duration: {video_duration/60:.1f} minutes')
        return frames, video_duration

    cmd = [
        'ffmpeg', '-y',
        '-i', str(video_path),
        '-ss', str(skip_sec),        # start from skip_sec
        '-vf', f'fps=1/{cfg["frames"]["interval_sec"]}',
        '-q:v', '2',
        str(frames_dir / 'frame_%08d.jpg'),
        '-loglevel', 'error'
    ]
    subprocess.run(cmd, check=True)

    frame_files = sorted(glob.glob(str(frames_dir / 'frame_*.jpg')))

    if not frame_files:
        raise RuntimeError('No frames extracted — check video path and ffmpeg installation.')

    # Cache duration so future runs don't need the source video
    meta_path.write_text(json.dumps({'video_duration': video_duration,
                                     'skip_sec': skip_sec}))
    frames = []


    for i, path in enumerate(frame_files):
        frames.append({
            'frame_idx' : i,
            'timestamp' : skip_sec + i * cfg['frames']['interval_sec'],
            'path'      : path,
        })

    # video_duration already computed above via ffmpeg.probe

    print(f'  {len(frames)} frames extracted ({interval_sec}s interval).')
    print(f'  Video duration: {video_duration/60:.1f} minutes')

    return frames, video_duration