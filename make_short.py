#!/usr/bin/env python3
# make_short.py
"""
Create short promotional videos (≤ 60 s) from a cached project folder.

Two shorts are produced per project:

  short_video.mp4      — standard short (≤ 60 s): up to two 30-second clips
                         centred on the highest beauty / combined-score frames.

  fast_short_video.mp4 — fast-paced short (≈ 30 s): ≈5 clips of ≈6 s each,
                         where every clip covers the video segment between
                         three consecutive scored frames (t, t+1, t+2).
                         Triplets are picked by highest average combined score;
                         any two selected clips start at least 30 s apart.

Both clips are cropped to 9:16 vertical format for YouTube Shorts.

Output written to  <project_dir>/short_video/ :
  short_video.mp4      — standard promotional clip  (≤ 60 s)
  fast_short_video.mp4 — fast-paced clip            (≈ 30 s)
  thumbnail.jpg        — existing long-form thumbnail resized to 1280 × 720

Usage:
  python make_short.py --project ~/train_highlights_data/MyVideo
  python make_short.py --project ~/train_highlights_data/MyVideo --skip 30
"""

import argparse
import shutil

import numpy as np
from preview_banner import PAD_BOTTOM
import torch
import ffmpeg
from pathlib import Path

from embedder  import load_clip
from detector  import detect_all
from scorer    import compute_scores
from aesthetic import load_aesthetic_predictor, compute_aesthetic_scores


# ── Frame-data cache helpers ──────────────────────────────────────────────

def _save_frame_cache(project_dir: Path, journey_start: float,
                      frames_to_process: list) -> None:
    """Persist per-frame flags and scores so make_short.py can skip recomputation."""
    import json

    class _NumpyEncoder(json.JSONEncoder):
        """Convert numpy scalars to native Python types for JSON serialisation."""
        def default(self, obj):
            import numpy as _np
            if isinstance(obj, _np.bool_):
                return bool(obj)
            if isinstance(obj, _np.integer):
                return int(obj)
            if isinstance(obj, _np.floating):
                return float(obj)
            return super().default(obj)

    keys = [
        'frame_idx', 'timestamp', 'path', 'brightness',
        'global_score', 'local_score', 'aesthetic_score',
        'cluster', 'is_cluster_rep', 'is_cluster_highlight',
        'is_tunnel_interior', 'is_tunnel_entry', 'is_bridge',
        'is_stationary', 'is_graphic', 'is_non_scenic',
    ]
    cache = {
        'journey_start': journey_start,
        'frames': [{k: rec.get(k) for k in keys} for rec in frames_to_process],
    }
    path = project_dir / 'embeddings' / 'frame_data.json'
    with open(path, 'w') as f:
        json.dump(cache, f, cls=_NumpyEncoder)


def _load_frame_cache(project_dir: Path):
    """Load cached frame data. Returns (journey_start, frames) or None if missing/corrupt."""
    import json
    path = project_dir / 'embeddings' / 'frame_data.json'
    if not path.exists():
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        return data['journey_start'], data['frames']
    except (json.JSONDecodeError, KeyError) as e:
        print(f'  Warning: frame cache is corrupt ({e}) — will recompute.')
        path.unlink()
        return None


def _compute_vertical_aesthetic(frames: list, device: str) -> list:
    """
    Re-score each frame using only the center 9:16 crop that will appear in
    the short video.  Updates rec['aesthetic_score'] in-place and returns
    the list with scores normalised to [0, 1].

    Loads the LAION aesthetic predictor (CLIP ViT-L/14 + MLP).
    """
    import torch
    from PIL import Image
    from aesthetic import load_aesthetic_predictor

    print(f'  Re-scoring {len(frames)} frames on 9:16 center crop...')
    aclip, apre, amlp = load_aesthetic_predictor(device)

    raw_scores = []
    for rec in frames:
        img  = Image.open(rec['path']).convert('RGB')
        w, h = img.size
        nw   = int(h * 9 / 16)
        left = (w - nw) // 2
        crop = img.crop((left, 0, left + nw, h))

        t = apre(crop).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = aclip.encode_image(t)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            score = amlp(emb.float()).item()
        raw_scores.append(score)

    lo, hi = min(raw_scores), max(raw_scores)
    for rec, s in zip(frames, raw_scores):
        rec['aesthetic_score'] = (s - lo) / (hi - lo + 1e-8)

    print(f'  Vertical aesthetic scores: min={lo:.2f}  max={hi:.2f}')
    return frames


# ── Constants ─────────────────────────────────────────────────────────────
MAX_CLIP_SEC  = 30.0   # max seconds per individual clip
MAX_TOTAL_SEC = 60.0   # hard cap on total promo video duration

FAST_SHORT_TOTAL_SEC = 30.0  # target total duration for fast-paced short

# 9:16 center-crop filter: takes the tallest central slice of a 16:9 frame
# crop=ih*9/16:ih:(iw-ih*9/16)/2:0  →  width = H×9/16, height = H, centred
VERTICAL_CROP = 'crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale=1080:1920:flags=lanczos'

# ── Helpers ───────────────────────────────────────────────────────────────

def _load_config(path: str = 'config.yaml') -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _get_duration(path: Path) -> float:
    probe = ffmpeg.probe(str(path))
    return float(probe['format']['duration'])


def _find_video(project_dir: Path) -> Path:
    vids = sorted((project_dir / 'videos').glob('*.mp4'))
    # Exclude the progress-bar version and any generated intro/short files
    vids = [v for v in vids if '_with_bar' not in v.name
            and 'route_map_intro' not in v.name
            and 'short' not in v.name]
    if not vids:
        raise RuntimeError(f'No video found in {project_dir / "videos"}')
    return vids[0]


def _load_frames_and_embeddings(project_dir: Path, cfg: dict,
                                 skip_sec: int = 0):
    """
    Reconstruct frame records from cached frames + embeddings.

    Timestamps use skip_sec as origin so that seeking into the original
    video with `ffmpeg ss=timestamp` gives the correct position.
    """
    frames_dir  = project_dir / 'frames'
    frame_files = sorted(frames_dir.glob('frame_*.jpg'))
    if not frame_files:
        raise RuntimeError(f'No frames found in {frames_dir}. Run main.py first.')

    interval = cfg['frames']['interval_sec']
    frames = [
        {
            'frame_idx': i,
            'timestamp': skip_sec + i * interval,
            'path':      str(p),
        }
        for i, p in enumerate(frame_files)
    ]

    emb_path = project_dir / 'embeddings' / 'embeddings.npy'
    if not emb_path.exists():
        raise RuntimeError(
            f'Embeddings not found at {emb_path}. Run main.py first.'
        )
    embedding_matrix = np.load(str(emb_path))
    for i, rec in enumerate(frames):
        rec['embedding'] = embedding_matrix[i]

    print(f'  Loaded {len(frames)} frames  |  embeddings {embedding_matrix.shape}')
    return frames, embedding_matrix


def _extract_and_encode(video_path: Path, start: float, end: float,
                         out_path: Path, cfg: dict) -> Path:
    """
    Stream-copy a segment then re-encode to h264/aac with a 9:16 center-crop
    so the output is ready for YouTube Shorts / vertical formats.
    """
    raw = out_path.with_suffix('.raw.mp4')
    (
        ffmpeg
        .input(str(video_path), ss=start, t=end - start)
        .output(str(raw), c='copy', loglevel='error')
        .overwrite_output()
        .run()
    )
    (
        ffmpeg
        .input(str(raw))
        .output(
            str(out_path),
            vf=VERTICAL_CROP,
            vcodec='libx264', acodec='aac',
            crf=cfg['transitions']['crf'],
            preset=cfg['transitions']['preset'],
            pix_fmt='yuv420p', loglevel='error',
        )
        .overwrite_output()
        .run()
    )
    raw.unlink()
    return out_path


def _load_journey_metadata(project_dir: Path) -> tuple:
    """
    Return (origin, destination, origin_cc, dest_cc) for the project.

    Sources tried in order:
      1. journey.json  — written by main.py (fast path)
      2. title.txt / folder name + regex/LLM extraction
      3. Interactive prompt

    Country codes are resolved via _get_country_code (same as thumbnail.py)
    whenever they are missing, and saved back to journey.json so future runs
    are instant.
    """
    import json
    from thumbnail import _get_country_code

    json_path = project_dir / 'journey.json'
    origin = dest = origin_cc = dest_cc = None

    # ── 1. journey.json ───────────────────────────────────────────────────
    if json_path.exists():
        try:
            data      = json.loads(json_path.read_text(encoding='utf-8'))
            origin    = data.get('origin')
            dest      = data.get('destination')
            origin_cc = data.get('origin_cc')
            dest_cc   = data.get('dest_cc')
        except Exception:
            pass

    # ── 2. Extract from title.txt / folder name ───────────────────────────
    if not origin and not dest:
        title_path = project_dir / 'title.txt'
        raw_title  = (title_path.read_text(encoding='utf-8').strip()
                      if title_path.exists()
                      else project_dir.name.replace('_', ' '))
        try:
            from thumbnail import extract_stations
            origin, dest = extract_stations(raw_title)
        except Exception:
            pass

    # ── 3. Interactive prompt ─────────────────────────────────────────────
    if not origin and not dest:
        print('\n  journey.json not found and automatic extraction failed.')
        origin = input('  Enter origin station (or leave blank to skip): ').strip() or None
        dest   = input('  Enter destination station (or leave blank to skip): ').strip() or None

    # ── Resolve missing country codes (same as generate_thumbnails) ───────
    if origin and not origin_cc:
        print(f'  Resolving country code for "{origin}"...')
        origin_cc = _get_country_code(origin)
    if dest and not dest_cc:
        print(f'  Resolving country code for "{dest}"...')
        dest_cc = _get_country_code(dest)

    # ── Persist so future runs skip all of the above ──────────────────────
    if origin or dest:
        try:
            json_path.write_text(
                json.dumps({'origin': origin, 'destination': dest,
                            'origin_cc': origin_cc, 'dest_cc': dest_cc}),
                encoding='utf-8',
            )
        except Exception:
            pass

    return origin, dest, origin_cc, dest_cc


def _apply_banner(src: Path, dst: Path,
                  origin: str, destination: str,
                  origin_cc: str, dest_cc: str, cfg: dict) -> Path:
    """
    Burn thumbnail-style banners onto the top of *src* (9:16 vertical format).
    Entire overlay (boxes + text + flags) is rendered in PIL then composited
    via a single ffmpeg overlay pass, giving pixel-perfect alignment.

    Layout:
      [RED]  CAB RIDE HIGHLIGHTS          (centred)
      [BLUE] [flag] ORIGIN                (flag left, text left-aligned)
                    →                     (arrow centred, small row)
                    DESTINATION  [flag]   (text right-aligned, flag right)
    """
    import subprocess
    import tempfile
    from PIL import Image as _Img, ImageDraw as _IDraw, ImageFont as _IFont
    from thumbnail import FONT_PATH, RED_COLOR, BLUE_COLOR, _get_flag_image

    CANVAS_W   = 1080
    CANVAS_H   = 1920
    ALPHA      = 185
    PAD_TOP    = 60
    RED_H      = 155
    GAP        = 20
    LINE_H     = 130
    ARROW_H    = 60
    FONT_TITLE = 90
    FONT_STAT  = 88
    FONT_ARROW = 56
    FLAG_H     = 60     # smaller flags
    FLAG_PAD   = 30     # distance from canvas edge to flag
    TEXT_GAP   = 16     # gap between flag (incl. border) and text
    BORDER     = 3      # white border around flag

    def _load_font(size):
        if FONT_PATH.exists():
            return _IFont.truetype(str(FONT_PATH), size)
        return _IFont.load_default()

    def _rgba(rgb, a):
        return (*rgb, a)

    def _paste_flag_bordered(canvas, flag, x, y):
        bw = flag.width  + BORDER * 2
        bh = flag.height + BORDER * 2
        border_img = _Img.new('RGBA', (bw, bh), (255, 255, 255, 255))
        canvas.paste(border_img, (x - BORDER, y - BORDER), border_img)
        canvas.paste(flag, (x, y), flag)

    overlay    = _Img.new('RGBA', (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    draw       = _IDraw.Draw(overlay)
    font_title = _load_font(FONT_TITLE)
    font_stat  = _load_font(FONT_STAT)
    font_arrow = _load_font(FONT_ARROW)

    # ── Red "CAB RIDE HIGHLIGHTS" box ─────────────────────────────────────
    red_y = PAD_TOP
    draw.rectangle([(0, red_y), (CANVAS_W, red_y + RED_H)],
                   fill=_rgba(RED_COLOR, ALPHA))
    title = 'CAB RIDE HIGHLIGHTS'
    bb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((CANVAS_W - (bb[2] - bb[0])) // 2,
               red_y + (RED_H - (bb[3] - bb[1])) // 2),
              title, font=font_title, fill=(255, 255, 255, 255))

    # ── Blue station block ────────────────────────────────────────────────
    n_lines = 2 if (origin and destination) else (1 if (origin or destination) else 0)
    if n_lines > 0:
        blue_y = red_y + RED_H + GAP
        blue_h = LINE_H * n_lines + (ARROW_H if n_lines == 2 else 0)
        draw.rectangle([(0, blue_y), (CANVAS_W, blue_y + blue_h)],
                       fill=_rgba(BLUE_COLOR, ALPHA))

        origin_flag = (_get_flag_image(origin_cc, height=FLAG_H)
                       if origin_cc and origin else None)
        dest_flag   = (_get_flag_image(dest_cc,   height=FLAG_H)
                       if dest_cc   and destination else None)

        if n_lines == 1:
            # single station centred
            text = origin or destination
            bb   = draw.textbbox((0, 0), text, font=font_stat)
            draw.text(((CANVAS_W - (bb[2] - bb[0])) // 2,
                       blue_y + (LINE_H - (bb[3] - bb[1])) // 2),
                      text, font=font_stat, fill=(255, 255, 255, 255))
        else:
            # ── Origin: flag LEFT, text left-aligned ─────────────────────
            origin_line_y = blue_y
            flag_cy = origin_line_y + LINE_H // 2   # flag visual center
            if origin_flag:
                fy = flag_cy - FLAG_H // 2
                _paste_flag_bordered(overlay, origin_flag, FLAG_PAD, fy)
                text_x = FLAG_PAD + origin_flag.width + BORDER * 2 + TEXT_GAP
            else:
                text_x = FLAG_PAD
            bb = draw.textbbox((0, 0), origin, font=font_stat)
            draw.text((text_x, flag_cy - (bb[3] - bb[1]) // 2 - bb[1]),
                      origin, font=font_stat, fill=(255, 255, 255, 255))

            # ── Arrow row centred ─────────────────────────────────────────
            arrow_y = blue_y + LINE_H
            bb = draw.textbbox((0, 0), '→', font=font_arrow)
            draw.text(((CANVAS_W - (bb[2] - bb[0])) // 2,
                       arrow_y + (ARROW_H - (bb[3] - bb[1])) // 2 - bb[1]),
                      '→', font=font_arrow, fill=(255, 255, 255, 200))

            # ── Destination: text RIGHT-aligned, flag RIGHT ───────────────
            dest_line_y = blue_y + LINE_H + ARROW_H
            flag_cy = dest_line_y + LINE_H // 2   # flag visual center
            if dest_flag:
                fx = CANVAS_W - FLAG_PAD - dest_flag.width
                fy = flag_cy - FLAG_H // 2
                _paste_flag_bordered(overlay, dest_flag, fx, fy)
                text_right = fx - BORDER * 2 - TEXT_GAP
            else:
                text_right = CANVAS_W - FLAG_PAD
            bb = draw.textbbox((0, 0), destination, font=font_stat)
            draw.text((text_right - (bb[2] - bb[0]),
                       flag_cy - (bb[3] - bb[1]) // 2 - bb[1]),
                      destination, font=font_stat, fill=(255, 255, 255, 255))

    # ── Save overlay PNG and composite with ffmpeg ────────────────────────
    tmp = tempfile.NamedTemporaryFile(
        suffix='.png', delete=False, dir=dst.parent, prefix='_banner_ovl_'
    )
    overlay.save(tmp.name)
    tmp.close()
    ovl_path = Path(tmp.name)

    cmd = [
        'ffmpeg', '-y',
        '-i', str(src),
        '-loop', '1', '-i', str(ovl_path),
        '-filter_complex', '[0:v][1:v]overlay=0:0:format=auto[out]',
        '-map', '[out]', '-map', '0:a',
        '-shortest',
        '-c:v', 'libx264', '-c:a', 'aac',
        '-crf', str(cfg['transitions']['crf']),
        '-preset', cfg['transitions']['preset'],
        '-pix_fmt', 'yuv420p', '-loglevel', 'error',
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    ovl_path.unlink(missing_ok=True)
    src.unlink()
    return dst


def _apply_cta_banner(src: Path, dst: Path, cfg: dict) -> Path:
    """
    Burn a bottom CTA banner onto *src* (9:16 vertical format).
    Uses the same PIL-overlay approach as _apply_banner (known to work).
      Red box near the bottom → "Full video in description ↓"
    """
    import subprocess
    import tempfile
    from PIL import Image as _Img, ImageDraw as _IDraw, ImageFont as _IFont
    from thumbnail import FONT_PATH, RED_COLOR

    CANVAS_W   = 1080
    CANVAS_H   = 1920
    ALPHA      = 185
    CTA_H      = 140
    FONT_CTA   = 72
    PAD_BOTTOM = 280

    def _load_font(size):
        if FONT_PATH.exists():
            return _IFont.truetype(str(FONT_PATH), size)
        return _IFont.load_default()

    overlay  = _Img.new('RGBA', (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    draw     = _IDraw.Draw(overlay)
    font_cta = _load_font(FONT_CTA)

    cta_y = CANVAS_H - CTA_H - PAD_BOTTOM
    draw.rectangle([(0, cta_y), (CANVAS_W, cta_y + CTA_H)],
                   fill=(*RED_COLOR, ALPHA))

    cta_text = 'Full video in description \u2193'
    bb = draw.textbbox((0, 0), cta_text, font=font_cta)
    draw.text(((CANVAS_W - (bb[2] - bb[0])) // 2,
               cta_y + (CTA_H - (bb[3] - bb[1])) // 2 - bb[1]),
              cta_text, font=font_cta, fill=(255, 255, 255, 255))

    tmp = tempfile.NamedTemporaryFile(
        suffix='.png', delete=False, dir=dst.parent, prefix='_cta_ovl_'
    )
    overlay.save(tmp.name)
    tmp.close()
    ovl_path = Path(tmp.name)

    cmd = [
        'ffmpeg', '-y',
        '-i', str(src),
        '-loop', '1', '-i', str(ovl_path),
        '-filter_complex', '[0:v][1:v]overlay=0:0:format=auto[out]',
        '-map', '[out]', '-map', '0:a',
        '-shortest',
        '-c:v', 'libx264', '-c:a', 'aac',
        '-crf', str(cfg['transitions']['crf']),
        '-preset', cfg['transitions']['preset'],
        '-pix_fmt', 'yuv420p', '-loglevel', 'error',
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    ovl_path.unlink(missing_ok=True)
    src.unlink()
    return dst


def _apply_fades(src: Path, dst: Path, fade_dur: float, cfg: dict) -> Path:
    """Add fade-in and fade-out to a clip (clip must already be in vertical format)."""
    d  = _get_duration(src)
    fo = max(0.0, d - fade_dur)
    vf = f'fade=t=in:st=0:d={fade_dur},fade=t=out:st={fo:.3f}:d={fade_dur}'
    af = f'afade=t=in:st=0:d={fade_dur},afade=t=out:st={fo:.3f}:d={fade_dur}'
    (
        ffmpeg
        .input(str(src))
        .output(
            str(dst),
            vf=vf, af=af,
            vcodec='libx264', acodec='aac',
            crf=cfg['transitions']['crf'],
            preset=cfg['transitions']['preset'],
            pix_fmt='yuv420p', loglevel='error',
        )
        .overwrite_output()
        .run()
    )
    return dst


# ── Main function ─────────────────────────────────────────────────────────

def create_short_video(project_dir: Path, cfg: dict,
                       skip_sec: int = 0, device: str = 'cpu') -> Path:
    """
    Build a short promotional video for the given project folder and
    return the path to the finished short_video.mp4.
    """
    short_dir = project_dir / 'short_video'
    short_dir.mkdir(parents=True, exist_ok=True)

    # ── Load video ────────────────────────────────────────────────────────
    video_path     = _find_video(project_dir)
    video_duration = _get_duration(video_path)

    # ── Try loading the full frame-data cache saved by main.py ───────────
    cached = _load_frame_cache(project_dir)
    if cached is not None:
        journey_start, journey_frames = cached
        print(f'[1/7] Loaded {len(journey_frames)} scored frames from cache '
              f'(journey_start={journey_start:.0f}s). Skipping detection & scoring.')
    else:
        # ── Fallback: recompute everything from embeddings ────────────────
        print('[1/7] No frame cache found — loading embeddings and recomputing...')
        frames, embedding_matrix = _load_frames_and_embeddings(
            project_dir, cfg, skip_sec
        )

        print('[2/7] Loading CLIP and running detectors...')
        clip_model, clip_preprocess = load_clip(cfg, device)
        frames, journey_start, _map_start, _map_end = detect_all(
            frames, cfg, clip_model, clip_preprocess, device
        )

        journey_frames  = [r for r in frames if r['timestamp'] >= journey_start]
        journey_indices = [i for i, r in enumerate(frames)
                           if r['timestamp'] >= journey_start]
        emb_journey     = embedding_matrix[journey_indices]

        if not journey_frames:
            raise RuntimeError('No journey frames found — try adjusting --skip.')

        print('[3/7] Computing scores...')
        journey_frames, emb_journey = compute_scores(
            journey_frames, emb_journey, video_duration, cfg
        )

        print('[4/7] Loading / computing aesthetic scores...')
        aesthetic_cache = project_dir / 'embeddings' / 'aesthetic_scores.npy'
        if aesthetic_cache.exists():
            scores = np.load(str(aesthetic_cache))
            if len(scores) == len(journey_frames):
                for rec, s in zip(journey_frames, scores):
                    rec['aesthetic_score'] = float(s)
                print(f'  Loaded {len(scores)} aesthetic scores from cache.')
            else:
                aclip, apre, amlp = load_aesthetic_predictor(device)
                journey_frames = compute_aesthetic_scores(
                    journey_frames, aclip, apre, amlp, device,
                    batch_size=cfg['embeddings']['batch_size'],
                    cache_path=aesthetic_cache,
                )
        else:
            aclip, apre, amlp = load_aesthetic_predictor(device)
            journey_frames = compute_aesthetic_scores(
                journey_frames, aclip, apre, amlp, device,
                batch_size=cfg['embeddings']['batch_size'],
                cache_path=aesthetic_cache,
            )

        # Save cache for future runs
        _save_frame_cache(project_dir, journey_start, journey_frames)
        print('  Frame data cache written.')

    # ── Combined score (same formula as the main pipeline) ───────────────
    for rec in journey_frames:
        rec['combined_score'] = (
            rec.get('global_score',    0.0) * 0.25 +
            rec.get('local_score',     0.0) * 0.25 +
            rec.get('aesthetic_score', 0.0) * 0.20 +
            float(rec.get('is_tunnel_entry', False) or
                  rec.get('is_bridge',       False))  * 0.15 +
            float(rec.get('is_cluster_highlight', False)) * 0.15
        )

    # ── Filter to eligible frames ─────────────────────────────────────────
    eligible = [
        r for r in journey_frames
        if not r.get('is_tunnel_interior', False)
        and not r.get('is_graphic',        False)
        and not r.get('is_non_scenic',     False)
        and not r.get('is_stationary',     False)
    ]
    if not eligible:
        raise RuntimeError('No eligible frames — check detection thresholds.')

    # ── Re-score on the vertical crop that will actually be shown ─────────
    print('[5a/7] Re-scoring frames on 9:16 center crop...')
    eligible = _compute_vertical_aesthetic(eligible, device)

    # ── Recompute combined score with vertical aesthetic ──────────────────
    for rec in eligible:
        rec['combined_score'] = (
            rec.get('global_score',    0.0) * 0.25 +
            rec.get('local_score',     0.0) * 0.25 +
            rec.get('aesthetic_score', 0.0) * 0.20 +
            float(rec.get('is_tunnel_entry', False) or
                  rec.get('is_bridge',       False))  * 0.15 +
            float(rec.get('is_cluster_highlight', False)) * 0.15
        )

    # ── Select the two key frames ─────────────────────────────────────────
    beauty_frame = max(eligible, key=lambda r: r.get('aesthetic_score', 0.0))
    top_frame    = max(eligible, key=lambda r: r['combined_score'])

    print(f'\n  Beauty frame   : t={beauty_frame["timestamp"]:.0f}s  '
          f'aesthetic={beauty_frame.get("aesthetic_score", 0):.3f}')
    print(f'  Top-value frame: t={top_frame["timestamp"]:.0f}s  '
          f'combined={top_frame["combined_score"]:.3f}\n')

    # ── Build clip windows ────────────────────────────────────────────────
    before   = MAX_CLIP_SEC * 0.4   # 40 % before the key frame
    after    = MAX_CLIP_SEC * 0.6   # 60 % after  the key frame
    hard_end = video_duration - cfg.get('skip_end_sec', 0)

    def _window(frame):
        s = max(journey_start, frame['timestamp'] - before)
        e = min(hard_end,      frame['timestamp'] + after)
        return s, e

    # Clip 1 — beauty
    clips_info = [('beauty', *_window(beauty_frame))]

    # Clip 2 — top value, only if its key frame is at least MIN_CLIP_GAP_SEC
    # away from the beauty frame
    gap = abs(top_frame['timestamp'] - beauty_frame['timestamp'])
    if gap >= MIN_CLIP_GAP_SEC:
        clips_info.append(('top_value', *_window(top_frame)))

    # Sort chronologically for a natural flow
    clips_info.sort(key=lambda c: c[1])

    # ── Extract + encode ──────────────────────────────────────────────────
    print('[5/7] Extracting clips...')
    fade_dur    = cfg['transitions']['fade_duration_sec']
    raw_clips   = []

    for i, (label, s, e) in enumerate(clips_info):
        out = short_dir / f'short_clip_{i+1:02d}_{label}.mp4'
        _extract_and_encode(video_path, s, e, out, cfg)
        print(f'  Clip {i+1} ({label}): {s:.0f}s → {e:.0f}s  ({e-s:.1f}s)')
        raw_clips.append(out)

    # ── Apply fade transitions ────────────────────────────────────────────
    print('[6/7] Adding fade transitions...')
    faded_clips = []
    for i, p in enumerate(raw_clips):
        fp = short_dir / f'short_clip_{i+1:02d}_faded.mp4'
        _apply_fades(p, fp, fade_dur, cfg)
        p.unlink()
        faded_clips.append(fp)

    # ── Concatenate ───────────────────────────────────────────────────────
    short_path = short_dir / 'short_video.mp4'
    if len(faded_clips) == 1:
        shutil.copy(str(faded_clips[0]), str(short_path))
        faded_clips[0].unlink()
    else:
        concat_txt = short_dir / '_concat.txt'
        with open(concat_txt, 'w') as f:
            for p in faded_clips:
                f.write(f"file '{p.resolve()}'\n")
        (
            ffmpeg
            .input(str(concat_txt), format='concat', safe=0)
            .output(str(short_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        concat_txt.unlink()
        for p in faded_clips:
            p.unlink()

    total_dur = _get_duration(short_path)
    print(f'\n  Short video: {short_path}  ({total_dur:.1f} s)')

    return short_path


# ── Fast-paced short helpers ──────────────────────────────────────────────

MIN_CLIP_GAP_SEC = 30.0  # minimum seconds between the start of any two clips


def _select_fast_triplets(eligible: list, n_clips: int) -> list:
    """
    Return up to *n_clips* frame-triplets (each a list [f_t, f_{t+1}, f_{t+2}])
    chosen from *eligible* so that:
      - the three frames are consecutive by frame_idx
      - each selected triplet starts at least MIN_CLIP_GAP_SEC seconds away
        from every other selected triplet
      - selection is by descending average combined_score of the three frames
    Returns the selected triplets in chronological order.
    """
    idx_map = {r['frame_idx']: r for r in eligible}

    triplets = []
    for rec in eligible:
        fi = rec['frame_idx']
        r1 = idx_map.get(fi + 1)
        r2 = idx_map.get(fi + 2)
        if r1 is None or r2 is None:
            continue
        avg_score = (
            rec.get('combined_score', 0.0) +
            r1.get('combined_score',  0.0) +
            r2.get('combined_score',  0.0)
        ) / 3.0
        triplets.append((avg_score, [rec, r1, r2]))

    if not triplets:
        return []

    triplets.sort(key=lambda x: x[0], reverse=True)

    selected, selected_times = [], []
    for avg_score, frames in triplets:
        t = frames[0]['timestamp']
        if any(abs(t - ts) < MIN_CLIP_GAP_SEC for ts in selected_times):
            continue
        selected_times.append(t)
        selected.append(frames)
        if len(selected) >= n_clips:
            break

    selected.sort(key=lambda frames: frames[0]['timestamp'])
    return selected


def create_fast_short_video(project_dir: Path, cfg: dict,
                             skip_sec: int = 0, device: str = 'cpu') -> Path:
    """
    Build a fast-paced short video (≈30 s) made of ≈5 clips of ≈6 s each.
    Each clip covers the video segment from frame t to frame t+2 (three
    consecutive frames).  Triplets are chosen by highest average combined
    score; any two selected triplets must start at least MIN_CLIP_GAP_SEC
    (30 s) apart to guarantee scene diversity.

    Output: <project_dir>/short_video/fast_short_video.mp4
    """
    short_dir = project_dir / 'short_video'
    short_dir.mkdir(parents=True, exist_ok=True)

    video_path     = _find_video(project_dir)
    video_duration = _get_duration(video_path)

    # ── Load / compute frame data (reuses the same cache as create_short_video) ──
    cached = _load_frame_cache(project_dir)
    if cached is not None:
        journey_start, journey_frames = cached
        print(f'[Fast 1/7] Loaded {len(journey_frames)} scored frames from cache '
              f'(journey_start={journey_start:.0f}s).')
    else:
        print('[Fast 1/7] No frame cache — loading embeddings and recomputing...')
        frames, embedding_matrix = _load_frames_and_embeddings(
            project_dir, cfg, skip_sec
        )

        print('[Fast 2/7] Loading CLIP and running detectors...')
        clip_model, clip_preprocess = load_clip(cfg, device)
        frames, journey_start, _map_start, _map_end = detect_all(
            frames, cfg, clip_model, clip_preprocess, device
        )

        journey_frames  = [r for r in frames if r['timestamp'] >= journey_start]
        journey_indices = [i for i, r in enumerate(frames)
                           if r['timestamp'] >= journey_start]
        emb_journey     = embedding_matrix[journey_indices]

        if not journey_frames:
            raise RuntimeError('No journey frames found — try adjusting --skip.')

        print('[Fast 3/7] Computing scores...')
        journey_frames, emb_journey = compute_scores(
            journey_frames, emb_journey, video_duration, cfg
        )

        print('[Fast 4/7] Loading / computing aesthetic scores...')
        aesthetic_cache = project_dir / 'embeddings' / 'aesthetic_scores.npy'
        if aesthetic_cache.exists():
            scores = np.load(str(aesthetic_cache))
            if len(scores) == len(journey_frames):
                for rec, s in zip(journey_frames, scores):
                    rec['aesthetic_score'] = float(s)
                print(f'  Loaded {len(scores)} aesthetic scores from cache.')
            else:
                aclip, apre, amlp = load_aesthetic_predictor(device)
                journey_frames = compute_aesthetic_scores(
                    journey_frames, aclip, apre, amlp, device,
                    batch_size=cfg['embeddings']['batch_size'],
                    cache_path=aesthetic_cache,
                )
        else:
            aclip, apre, amlp = load_aesthetic_predictor(device)
            journey_frames = compute_aesthetic_scores(
                journey_frames, aclip, apre, amlp, device,
                batch_size=cfg['embeddings']['batch_size'],
                cache_path=aesthetic_cache,
            )

        _save_frame_cache(project_dir, journey_start, journey_frames)
        print('  Frame data cache written.')

    # ── Combined score ────────────────────────────────────────────────────
    for rec in journey_frames:
        rec['combined_score'] = (
            rec.get('global_score',    0.0) * 0.25 +
            rec.get('local_score',     0.0) * 0.25 +
            rec.get('aesthetic_score', 0.0) * 0.20 +
            float(rec.get('is_tunnel_entry', False) or
                  rec.get('is_bridge',       False))  * 0.15 +
            float(rec.get('is_cluster_highlight', False)) * 0.15
        )

    # ── Filter to eligible frames ─────────────────────────────────────────
    eligible = [
        r for r in journey_frames
        if not r.get('is_tunnel_interior', False)
        and not r.get('is_graphic',        False)
        and not r.get('is_non_scenic',     False)
        and not r.get('is_stationary',     False)
    ]
    if not eligible:
        raise RuntimeError('No eligible frames — check detection thresholds.')

    print('[Fast 5a/7] Re-scoring frames on 9:16 center crop...')
    eligible = _compute_vertical_aesthetic(eligible, device)

    for rec in eligible:
        rec['combined_score'] = (
            rec.get('global_score',    0.0) * 0.25 +
            rec.get('local_score',     0.0) * 0.25 +
            rec.get('aesthetic_score', 0.0) * 0.20 +
            float(rec.get('is_tunnel_entry', False) or
                  rec.get('is_bridge',       False))  * 0.15 +
            float(rec.get('is_cluster_highlight', False)) * 0.15
        )

    # ── Select triplets ───────────────────────────────────────────────────
    interval_sec = cfg['frames']['interval_sec']
    clip_dur     = 2 * interval_sec          # frame t → frame t+2 = 2 intervals
    n_clips      = max(1, round(FAST_SHORT_TOTAL_SEC / clip_dur))

    print(f'[Fast 5/7] Selecting {n_clips} triplets '
          f'(≈{clip_dur:.1f} s each, target ≈{FAST_SHORT_TOTAL_SEC:.0f} s)...')

    triplets = _select_fast_triplets(eligible, n_clips=n_clips)
    if not triplets:
        raise RuntimeError(
            'No valid consecutive triplets found — check frame interval and clusters.'
        )

    hard_end = video_duration - cfg.get('skip_end_sec', 0)
    fade_dur = cfg['transitions']['fade_duration_sec']

    # ── Load station names (banner on first clip) ───────────────────────
    origin, destination, origin_cc, dest_cc = _load_journey_metadata(project_dir)

    print('[Fast 5/7] Extracting clips...')
    raw_clips = []
    for i, frames_trio in enumerate(triplets):
        s   = frames_trio[0]['timestamp']
        e   = min(hard_end, frames_trio[2]['timestamp'])
        out = short_dir / f'fast_clip_{i+1:02d}.mp4'
        _extract_and_encode(video_path, s, e, out, cfg)
        avg = sum(f.get('combined_score', 0.0) for f in frames_trio) / 3.0
        print(f'  Clip {i+1}: {s:.0f}s → {e:.0f}s  ({e-s:.1f}s)  avg_score={avg:.3f}')
        raw_clips.append(out)

    # ── Burn banner onto first clip ───────────────────────────────────────
    print('[5b/7] Applying banner to first clip...')
    origin, destination, origin_cc, dest_cc = _load_journey_metadata(project_dir)
    bannered = short_dir / f'{raw_clips[0].stem}_banner.mp4'
    _apply_banner(raw_clips[0], bannered, origin or '', destination or '',
                origin_cc or '', dest_cc or '', cfg)
    raw_clips[0] = bannered

    # ── Burn CTA onto first clip (on top of the existing banner) ─────────
    print('[5c/7] Applying CTA banner to first clip...')
    cta_first_out = short_dir / f'{raw_clips[0].stem}_cta.mp4'
    _apply_cta_banner(raw_clips[0], cta_first_out, cfg)
    raw_clips[0] = cta_first_out

    # ── Burn CTA onto last clip (if different from first) ─────────────────
    last_idx = len(raw_clips) - 1
    if last_idx > 0:
        print('[5d/7] Applying CTA banner to last clip...')
        cta_out = short_dir / f'{raw_clips[last_idx].stem}_cta.mp4'
        _apply_cta_banner(raw_clips[last_idx], cta_out, cfg)
        raw_clips[last_idx] = cta_out

    print('[Fast 6/7] Adding fade transitions...')
    faded_clips = []
    for i, p in enumerate(raw_clips):
        fp = short_dir / f'fast_clip_{i+1:02d}_faded.mp4'
        _apply_fades(p, fp, fade_dur, cfg)
        p.unlink()
        faded_clips.append(fp)

    fast_path = short_dir / 'fast_short_video.mp4'
    if len(faded_clips) == 1:
        shutil.copy(str(faded_clips[0]), str(fast_path))
        faded_clips[0].unlink()
    else:
        concat_txt = short_dir / '_fast_concat.txt'
        with open(concat_txt, 'w') as f:
            for p in faded_clips:
                f.write(f"file '{p.resolve()}'\n")
        (
            ffmpeg
            .input(str(concat_txt), format='concat', safe=0)
            .output(str(fast_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        concat_txt.unlink()
        for p in faded_clips:
            p.unlink()

    total_dur = _get_duration(fast_path)
    print(f'\n  Fast short video: {fast_path}  ({total_dur:.1f} s)')

def create_fast_short_video_loop(project_dir: Path, cfg: dict,
                             skip_sec: int = 0, device: str = 'cpu') -> Path:
    """
    Build a fast-paced short video (≈30 s) made of ≈5 clips of ≈6 s each.
    Each clip covers the video segment from frame t to frame t+2 (three
    consecutive frames).  Triplets are chosen by highest average combined
    score; any two selected triplets must start at least MIN_CLIP_GAP_SEC
    (30 s) apart to guarantee scene diversity.

    Output: <project_dir>/short_video/fast_short_video.mp4
    """
    short_dir = project_dir / 'short_video'
    short_dir.mkdir(parents=True, exist_ok=True)

    video_path     = _find_video(project_dir)
    video_duration = _get_duration(video_path)

    # ── Load / compute frame data (reuses the same cache as create_short_video) ──
    cached = _load_frame_cache(project_dir)
    if cached is not None:
        journey_start, journey_frames = cached
        print(f'[Fast 1/7] Loaded {len(journey_frames)} scored frames from cache '
              f'(journey_start={journey_start:.0f}s).')
    else:
        print('[Fast 1/7] No frame cache — loading embeddings and recomputing...')
        frames, embedding_matrix = _load_frames_and_embeddings(
            project_dir, cfg, skip_sec
        )

        print('[Fast 2/7] Loading CLIP and running detectors...')
        clip_model, clip_preprocess = load_clip(cfg, device)
        frames, journey_start, _map_start, _map_end = detect_all(
            frames, cfg, clip_model, clip_preprocess, device
        )

        journey_frames  = [r for r in frames if r['timestamp'] >= journey_start]
        journey_indices = [i for i, r in enumerate(frames)
                           if r['timestamp'] >= journey_start]
        emb_journey     = embedding_matrix[journey_indices]

        if not journey_frames:
            raise RuntimeError('No journey frames found — try adjusting --skip.')

        print('[Fast 3/7] Computing scores...')
        journey_frames, emb_journey = compute_scores(
            journey_frames, emb_journey, video_duration, cfg
        )

        print('[Fast 4/7] Loading / computing aesthetic scores...')
        aesthetic_cache = project_dir / 'embeddings' / 'aesthetic_scores.npy'
        if aesthetic_cache.exists():
            scores = np.load(str(aesthetic_cache))
            if len(scores) == len(journey_frames):
                for rec, s in zip(journey_frames, scores):
                    rec['aesthetic_score'] = float(s)
                print(f'  Loaded {len(scores)} aesthetic scores from cache.')
            else:
                aclip, apre, amlp = load_aesthetic_predictor(device)
                journey_frames = compute_aesthetic_scores(
                    journey_frames, aclip, apre, amlp, device,
                    batch_size=cfg['embeddings']['batch_size'],
                    cache_path=aesthetic_cache,
                )
        else:
            aclip, apre, amlp = load_aesthetic_predictor(device)
            journey_frames = compute_aesthetic_scores(
                journey_frames, aclip, apre, amlp, device,
                batch_size=cfg['embeddings']['batch_size'],
                cache_path=aesthetic_cache,
            )

        _save_frame_cache(project_dir, journey_start, journey_frames)
        print('  Frame data cache written.')

    # ── Combined score ────────────────────────────────────────────────────
    for rec in journey_frames:
        rec['combined_score'] = (
            rec.get('global_score',    0.0) * 0.25 +
            rec.get('local_score',     0.0) * 0.25 +
            rec.get('aesthetic_score', 0.0) * 0.20 +
            float(rec.get('is_tunnel_entry', False) or
                  rec.get('is_bridge',       False))  * 0.15 +
            float(rec.get('is_cluster_highlight', False)) * 0.15
        )

    # ── Filter to eligible frames ─────────────────────────────────────────
    eligible = [
        r for r in journey_frames
        if not r.get('is_tunnel_interior', False)
        and not r.get('is_graphic',        False)
        and not r.get('is_non_scenic',     False)
        and not r.get('is_stationary',     False)
    ]
    if not eligible:
        raise RuntimeError('No eligible frames — check detection thresholds.')

    print('[Fast 5a/7] Re-scoring frames on 9:16 center crop...')
    eligible = _compute_vertical_aesthetic(eligible, device)

    for rec in eligible:
        rec['combined_score'] = (
            rec.get('global_score',    0.0) * 0.25 +
            rec.get('local_score',     0.0) * 0.25 +
            rec.get('aesthetic_score', 0.0) * 0.20 +
            float(rec.get('is_tunnel_entry', False) or
                  rec.get('is_bridge',       False))  * 0.15 +
            float(rec.get('is_cluster_highlight', False)) * 0.15
        )

    # ── Select triplets ───────────────────────────────────────────────────
    interval_sec = cfg['frames']['interval_sec']
    clip_dur     = 2 * interval_sec          # frame t → frame t+2 = 2 intervals
    n_clips      = max(1, round(FAST_SHORT_TOTAL_SEC / clip_dur))

    TAIL_SEC = 4.0
    HEAD_SEC = 2.0

    triplets = _select_fast_triplets(eligible, n_clips=n_clips)
    if not triplets:
        raise RuntimeError('No valid consecutive triplets found...')

    hard_end = video_duration - cfg.get('skip_end_sec', 0)
    fade_dur = cfg['transitions']['fade_duration_sec']

    origin, destination, origin_cc, dest_cc = _load_journey_metadata(project_dir)

    print('[Fast 5/7] Extracting clips...')

    # ── Loop clip (triplet 0): split into tail (start) and head (end) ────────
    loop_start = triplets[0][0]['timestamp']
    loop_end   = min(hard_end, triplets[0][2]['timestamp'])

    tail_path, head_path = _split_clip_for_loop(
        video_path, loop_start, loop_end, short_dir, cfg,
        tail_sec=TAIL_SEC, head_sec=HEAD_SEC
    )

    # ── Middle clips (triplets 1..n-1) ────────────────────────────────────────
    middle_clips = []
    for i, frames_trio in enumerate(triplets[1:], start=1):
        s   = frames_trio[0]['timestamp']
        e   = min(hard_end, frames_trio[2]['timestamp'])
        out = short_dir / f'fast_clip_{i+1:02d}.mp4'
        _extract_and_encode(video_path, s, e, out, cfg)
        avg = sum(f.get('combined_score', 0.0) for f in frames_trio) / 3.0
        print(f'  Clip {i+1}: {s:.0f}s → {e:.0f}s  ({e-s:.1f}s)  avg_score={avg:.3f}')
        middle_clips.append(out)

    # ── Apply banner to tail (first segment shown) and head (last segment) ──
    print('[Fast 5b/7] Applying banners to loop segments...')
    tail_bannered = short_dir / 'loop_tail_banner.mp4'
    _apply_banner(tail_path, tail_bannered, origin or '', destination or '',
                origin_cc or '', dest_cc or '', cfg)

    head_bannered = short_dir / 'loop_head_banner.mp4'
    _apply_banner(head_path, head_bannered, origin or '', destination or '',
                origin_cc or '', dest_cc or '', cfg)

    # ── Burn CTA onto BOTH the first segment (tail) and last segment (head) ──
    print('[Fast 5c/7] Applying CTA banners...')
    tail_cta = short_dir / 'loop_tail_banner_cta.mp4'
    _apply_cta_banner(tail_bannered, tail_cta, cfg)

    head_cta = short_dir / 'loop_head_banner_cta.mp4'
    _apply_cta_banner(head_bannered, head_cta, cfg)

    # ── Assemble final clip order ─────────────────────────────────────────────
    raw_clips = [tail_cta] + middle_clips + [head_cta]

    # ── Apply fade transitions ────────────────────────────────────────────────
    # - tail_cta (first clip): fade-in only, no fade-out (flows into clip 2)
    # - middle clips: fade-in and fade-out
    # - head_cta (last clip): fade-out only, no fade-in
    #   (it's the continuation of tail_cta across the loop seam)
    print('[Fast 6/7] Adding fade transitions...')
    faded_clips = []
    for i, p in enumerate(raw_clips):
        fp = short_dir / f'fast_clip_{i+1:02d}_faded.mp4'
        d  = _get_duration(p)
        # if i == 0:
        #     vf = f'fade=t=in:st=0:d={fade_dur}'
        #     af = f'afade=t=in:st=0:d={fade_dur}'
        if i ==0 or  i == len(raw_clips) - 1:
            p.rename(fp)
            faded_clips.append(fp)
            continue
        else:
            fo = max(0.0, d - fade_dur)
            vf = f'fade=t=in:st=0:d={fade_dur},fade=t=out:st={fo:.3f}:d={fade_dur}'
            af = f'afade=t=in:st=0:d={fade_dur},afade=t=out:st={fo:.3f}:d={fade_dur}'
        (
            ffmpeg
            .input(str(p))
            .output(
                str(fp),
                vf=vf, af=af,
                vcodec='libx264', acodec='aac',
                crf=cfg['transitions']['crf'],
                preset=cfg['transitions']['preset'],
                pix_fmt='yuv420p', loglevel='error',
            )
            .overwrite_output()
            .run()
        )
        p.unlink()
        faded_clips.append(fp)

    # ── Concatenate ───────────────────────────────────────────────────────
    fast_path = short_dir / 'fast_short_loop_video.mp4'
    if len(faded_clips) == 1:
        shutil.copy(str(faded_clips[0]), str(fast_path))
        faded_clips[0].unlink()
    else:
        concat_txt = short_dir / '_fast_concat.txt'
        with open(concat_txt, 'w') as f:
            for p in faded_clips:
                f.write(f"file '{p.resolve()}'\n")
        (
            ffmpeg
            .input(str(concat_txt), format='concat', safe=0)
            .output(str(fast_path), c='copy', loglevel='error')
            .overwrite_output()
            .run()
        )
        concat_txt.unlink()
        for p in faded_clips:
            p.unlink()

    total_dur = _get_duration(fast_path)
    print(f'\n  Fast short video: {fast_path}  ({total_dur:.1f} s)')

    return fast_path


    return fast_path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Create a short promotional video from a cached project folder.'
    )
    parser.add_argument(
        '--project', required=True,
        help='Path to the project folder (e.g. ~/train_highlights_data/MyVideo)',
    )
    parser.add_argument(
        '--config', default='config.yaml',
        help='Path to config file (default: config.yaml)',
    )
    parser.add_argument(
        '--skip', default=0, type=int,
        help='Seconds skipped at the start when main.py was originally run '
             '(must match original --skip value; default: 0)',
    )
    parser.add_argument(
        '--origin', default=None,
        help='Departure station name — overrides journey.json (optional)',
    )
    parser.add_argument(
        '--dest', default=None,
        help='Arrival station name — overrides journey.json (optional)',
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)
    # Inject runtime flags expected by detect_all / editor
    cfg['skip_sec']     = args.skip
    cfg['skip_end_sec'] = cfg.get('arrival', {}).get('skip_end_sec', 0)
    cfg['has_map']      = False   # skip map detection for speed

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    project_dir = Path(args.project).expanduser().resolve()
    if not project_dir.exists():
        raise SystemExit(f'Project folder not found: {project_dir}')

    # CLI overrides for station names take precedence over journey.json
    if args.origin or args.dest:
        import json as _json_cli
        jpath = project_dir / 'journey.json'
        data  = _json_cli.loads(jpath.read_text()) if jpath.exists() else {}
        if args.origin:
            data['origin'] = args.origin
        if args.dest:
            data['destination'] = args.dest
        jpath.write_text(_json_cli.dumps(data), encoding='utf-8')

    short_path = create_short_video(project_dir, cfg,
                                    skip_sec=args.skip, device=device)
    print(f'\nDone!  →  {short_path}')

    # fast_path = create_fast_short_video_loop(project_dir, cfg,
    #                                     skip_sec=args.skip, device=device)
    # print(f'\nDone!  →  {fast_path}')
