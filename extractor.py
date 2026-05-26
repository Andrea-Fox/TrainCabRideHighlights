# extractor.py
import subprocess
import glob
from pathlib import Path
import ffmpeg


def extract_frames(video_path: Path, output_dir: Path, cfg: dict,
                   skip_sec: int = 0) -> tuple:
    """
    Extract frames starting from skip_sec.
    """
    interval_sec = cfg['frames']['interval_sec']

    frames_dir = output_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)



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


    # Adjust timestamps to account for skip
    frames = []


    for i, path in enumerate(frame_files):
        frames.append({
            'frame_idx' : i,
            'timestamp' : skip_sec + i * cfg['frames']['interval_sec'],
            'path'      : path,
        })

    # Get video duration
    probe        = ffmpeg.probe(str(video_path))
    video_duration = float(probe['format']['duration'])

    print(f'  {len(frames)} frames extracted ({interval_sec}s interval).')
    print(f'  Video duration: {video_duration/60:.1f} minutes')

    return frames, video_duration