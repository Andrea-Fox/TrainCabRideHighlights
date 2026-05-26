import ffmpeg
from pathlib import Path

clips_faded_dir = Path('/home/afox/train_highlights_data/video/clips_faded')

for p in sorted(clips_faded_dir.glob('*.mp4')):
    probe = ffmpeg.probe(str(p))
    streams = probe['streams']
    has_video = any(s['codec_type'] == 'video' for s in streams)
    has_audio = any(s['codec_type'] == 'audio' for s in streams)
    print(f'{p.name}: video={has_video} audio={has_audio}')