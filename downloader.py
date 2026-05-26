# downloader.py
import subprocess
from pathlib import Path
from tqdm import tqdm

    
def download_video(url: str, output_dir: Path, cfg: dict, 
                   title: str = None) -> Path:
    
    """
    Download a YouTube video using yt-dlp with a progress bar.
    Forces h264/aac format so OpenCV can read it directly.
    Returns path to the downloaded video.
    """

    filename   = f'{title}.mp4' if title else 'video.mp4'
    video_path = output_dir / filename

    progress_bar = [None]

    def progress_hook(d):
        if d['status'] == 'downloading':
            total = d.get('total_bytes') or d.get('total_bytes_estimate', 0)
            downloaded = d.get('downloaded_bytes', 0)

            if progress_bar[0] is None and total:
                progress_bar[0] = tqdm(
                    total=total,
                    unit='B',
                    unit_scale=True,
                    unit_divisor=1024,
                    desc='  Downloading',
                    ncols=80
                )

            if progress_bar[0] is not None:
                progress_bar[0].n = downloaded
                progress_bar[0].refresh()

        elif d['status'] == 'finished':
            if progress_bar[0] is not None:
                progress_bar[0].close()
            print(f'  Download complete: {d["filename"]}')

    
    ydl_opts = {
        'format'             : 'bestvideo[height=1080][vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo[vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo+bestaudio/best',
        'merge_output_format': 'mp4',
        'outtmpl'            : str(video_path),
        'noplaylist'         : True,
        'progress_hooks'     : [progress_hook],
        'quiet'              : True,
        'no_warnings'        : True,
        'retries'            : 10,
        'fragment_retries'   : 10,
        'socket_timeout'     : 60,
        'continuedl'         : True,
    }

    video_path = output_dir / 'video.mp4'
    progress_bar = [None]

    
    import yt_dlp
    ydl_opts = {
    'format'             : 'bestvideo[height=1080][vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo[vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo+bestaudio/best',
    'merge_output_format': 'mp4',
    'outtmpl'            : str(video_path),
    'noplaylist'         : True,
    'progress_hooks'     : [progress_hook],
    'quiet'              : True,
    'no_warnings'        : True,
    'retries'            : 10,          # retry up to 10 times
    'fragment_retries'   : 10,
    'socket_timeout'     : 60,          # longer timeout
    'continuedl'         : True,        # resume partial downloads
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Switch from subprocess to yt_dlp Python API — cleaner and supports hooks
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    ret, _ = cap.read()
    cap.release()

    if not ret:
        print('  h264 stream not available — re-encoding to h264...')
        video_path = _reencode(video_path, output_dir)

    print(f'  Video ready: {video_path}')
    return video_path


def _reencode(input_path: Path, output_dir: Path) -> Path:
    """
    Re-encode video to h264/aac as fallback if OpenCV cannot read it.
    """
    import subprocess
    output_path = output_dir / 'video_h264.mp4'

    cmd = [
        'ffmpeg', '-y',
        '-i', str(input_path),
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',
        '-c:a', 'aac',
        str(output_path)
    ]

    print('  Re-encoding (this may take a few minutes)...')
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError('FFmpeg re-encoding failed.')

    input_path.unlink()
    return output_path