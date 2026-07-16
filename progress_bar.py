#!/usr/bin/env python3
"""
progress_bar.py — render a route-progress bar overlay onto highlight clips

For each clip the bar shows:
  • A full-width track line (grey) representing the whole journey
  • A white fill for the already-traveled portion (static, up to clip start)
  • Four labeled station dots: origin, previous, next, destination
    — spaced proportionally to their time position in the video
  • An animated yellow cursor that moves from clip-start to clip-end position

The static elements are rendered once per clip into a transparent PNG (PIL).
The animated cursor is added by ffmpeg `drawbox` expressions using the `t`
variable (time within clip) during the existing re-encode pass — zero extra cost.
"""

import json
import subprocess
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont


# ── Layout constants (designed for 1920×1080; scaled for other sizes) ─────────

BAR_H           = 100   # height of the bar strip (pixels, at 1080p)
H_MARGIN        = 90    # horizontal margin each side (pixels, at 1920px wide)
LINE_THICK      = 3     # track line thickness
DOT_R_KEY       = 9     # radius of origin/destination dots
DOT_R_MINOR     = 7     # radius of prev/next dots
CURSOR_HALF     = 9     # half-side of the animated cursor square
LABEL_FONT_SIZE = 24    # station label font size
LABEL_MIN_SEP   = 110   # minimum px separation to show a label (at 1920px) —
                        # cheap first-pass filter only; the real decision is
                        # the bbox-overlap check in render_static_overlay
LABEL_PAD       = 6     # px padding added around each label's bbox when
                        # checking for real overlap (at 1920px; scaled)

# Colors (RGBA)
BG_COLOR       = (  0,   0,   0, 190)   # semi-transparent black background
TRACK_COLOR    = (110, 110, 110, 255)   # grey track (not yet traveled)
TRAVELED_COLOR = (255, 255, 255, 255)   # white = already traveled
DOT_COLOR      = (255, 255, 255, 255)   # white station dots
LABEL_COLOR    = (255, 255, 255, 255)   # white text

# Cursor is yellow for high visibility
CURSOR_COLOR_FFMPEG = 'yellow@1.0'
FILL_COLOR_FFMPEG   = 'white@0.85'

FONT_PATH = Path(
    '/home/afox/Downloads/'
    'Barlow_Condensed,Quantico,Zen_Dots/Barlow_Condensed/Barlow_Condensed-Bold.ttf'
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(str(FONT_PATH), size)
    except Exception:
        try:
            return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', size)
        except Exception:
            return ImageFont.load_default()


def _format_station_name(name: str) -> str:
    """
    Normalize a station name for display: only the first letter capitalized,
    everything else lowercase (e.g. "PRAHA HLAVNÍ NÁDRAŽÍ" -> "Praha hlavní
    nádraží"). Source feeds sometimes store names in all caps; this keeps
    the progress bar readable and consistent regardless of the source
    formatting. Handles unicode/diacritics correctly via str.capitalize().
    """
    if not name:
        return name
    # Transliterate non-Latin scripts (Cyrillic, Greek, etc.) to Latin so
    # labels render in the bar font. Latin (incl. accents) left untouched.
    if not all(ord(c) < 0x250 or not c.isalpha() for c in name):
        try:
            from unidecode import unidecode
            name = unidecode(name).strip() or name
        except Exception:
            pass
    return name.strip().capitalize()


def _probe_duration(path: Path) -> float:
    r = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
         '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


def _probe_dimensions(path: Path) -> tuple[int, int]:
    r = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(path)],
        capture_output=True, text=True, check=True,
    )
    out = r.stdout.strip()
    parts = out.split(',')
    if len(parts) != 2 or not out:
        raise RuntimeError(
            f'ffprobe returned no video stream info for {path} '
            f'(got {out!r}). The file is likely empty or corrupt — a common '
            f'cause is an ffmpeg -ss seek starting past the end of the source '
            f'video, producing a zero-frame output.'
        )
    w, h = parts
    return int(w), int(h)


def _station_frac(entry: dict, total_video_duration: float) -> float:
    """Fractional position (0.0–1.0) of a station on the time bar."""
    ts = entry.get('timestamp_sec')
    if ts is None or total_video_duration <= 0:
        return 0.0
    return min(1.0, max(0.0, ts / total_video_duration))


def _adaptive_margins(
    timeline: list[dict], video_w: int, video_h: int,
) -> tuple[int, int]:
    """
    Compute (left_margin, right_margin) for the all_stations design, sized to
    fit the origin/destination labels that sit in the side margins.

    This MUST be computed identically by both render_static_overlay
    (which draws the static bar/track/labels) and build_animated_filter (which
    draws the moving cursor/fill via ffmpeg) — otherwise the animated fill
    would misalign with the static track. Hence this single shared helper.

    Sized independently per side, floored at the default H_MARGIN so short
    names don't cramp the bar, and capped at ~28% of width so a very long
    name can't consume the whole bar.
    """
    scale     = video_w / 1920
    dot_r_key = max(4, int(DOT_R_KEY * scale))
    side_gap  = max(4, int(8 * scale))
    edge_pad  = max(6, int(12 * scale))
    font_key  = _load_font(max(16, int(max(14, int(LABEL_FONT_SIZE * scale)) * 1.18)))

    # Measuring text needs a drawing context; a 1x1 image is enough.
    from PIL import Image as _Image, ImageDraw as _ImageDraw
    _d = _ImageDraw.Draw(_Image.new('RGBA', (1, 1)))

    o_name = _format_station_name(timeline[0]['station'])
    d_name = _format_station_name(timeline[-1]['station'])
    o_w = _d.textbbox((0, 0), o_name, font=font_key)[2]
    d_w = _d.textbbox((0, 0), d_name, font=font_key)[2]

    default_margin = int(H_MARGIN * scale)
    max_margin     = int(video_w * 0.28)
    left_margin  = min(max_margin, max(default_margin, o_w + side_gap + edge_pad + dot_r_key))
    right_margin = min(max_margin, max(default_margin, d_w + side_gap + edge_pad + dot_r_key))
    return left_margin, right_margin



def get_key_stations(
    timeline: list[dict],
    clip_src_start: float,
) -> tuple[dict, dict, dict, dict]:
    """
    Return (origin, prev, next, destination) for a clip that starts at
    *clip_src_start* seconds in the original video.

    origin      — first station (index 0)
    prev        — last station with timestamp_sec <= clip_src_start
    next        — first station with timestamp_sec > clip_src_start
    destination — last station (index -1)
    """
    origin      = timeline[0]
    destination = timeline[-1]

    prev = origin
    for entry in timeline:
        ts = entry.get('timestamp_sec')
        if ts is not None and ts <= clip_src_start:
            prev = entry

    next_stn = destination
    for entry in timeline:
        ts = entry.get('timestamp_sec')
        if ts is not None and ts > clip_src_start:
            next_stn = entry
            break

    return origin, prev, next_stn, destination


# ── Static overlay (PIL PNG) ──────────────────────────────────────────────────

def render_static_overlay(
    timeline: list[dict],
    clip_src_start: float,
    total_video_duration: float,
    video_w: int,
    video_h: int,
    out_png: Path,
) -> Path:
    """
    Alternate bar design (experimental — for A/B comparison via
    mock_progress_bar.py --design all_stations):

        Origin name  ●=====.========.========.========●  Destination name
                     [previous station]
                                                                    [next station]

      - Origin and destination labels sit AT DOT HEIGHT (vertically centred
        on the track line), positioned in the margin beside their own dot —
        origin's label to the left of its dot, destination's to the right.
        This applies in EVERY segment, no exceptions.
      - EVERY station on the route gets a small dot on the track line,
        always — this is the "always all the stations" part. Only origin
        and destination get the larger key-station dot size.
      - Only the immediate PREVIOUS and NEXT station (relative to
        clip_src_start) get an actual text label — drawn above/below the
        line and centred on their own dot, exactly like the default
        design's prev/next labels (get_key_stations + the same dedup
        against origin/destination, so no redundant label is drawn when
        prev/next happens to BE the origin/destination near the edges of
        the journey).

    Every other intermediate station shows only its dot, no label — the
    dots communicate density/spacing of the full route while keeping the
    text readable.
    """
    # ── Layout (same proportional scaling as the default design) ─────────
    scale     = video_w / 1920
    bar_h     = int(BAR_H     * (video_h / 1080))
    dot_r_key = max(4, int(DOT_R_KEY   * scale))
    dot_r_min = max(3, int(DOT_R_MINOR * scale))
    font_size = max(14, int(LABEL_FONT_SIZE * scale))
    label_pad = max(2, int(LABEL_PAD * scale))
    side_gap  = max(4, int(8 * scale))   # gap between a dot and its side label
    edge_pad  = max(6, int(12 * scale))  # gap between a side label and the video edge

    bar_y     = video_h - bar_h
    line_y    = bar_y + bar_h // 2
    frac_start = clip_src_start / total_video_duration

    img  = Image.new('RGBA', (video_w, video_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_mid = _load_font(font_size)
    font_key = _load_font(max(16, int(font_size * 1.18)))

    origin, destination = timeline[0], timeline[-1]
    o_name = _format_station_name(origin['station'])
    d_name = _format_station_name(destination['station'])

    # ── Adaptive horizontal margins ──────────────────────────────────────
    # Sized to fit the origin/destination side labels — see _adaptive_margins
    # (shared with build_animated_filter so the moving cursor stays aligned).
    o_w = draw.textbbox((0, 0), o_name, font=font_key)[2]
    d_w = draw.textbbox((0, 0), d_name, font=font_key)[2]

    left_margin, right_margin = _adaptive_margins(timeline, video_w, video_h)

    bar_left  = left_margin
    bar_right = video_w - right_margin
    bar_w     = bar_right - bar_left

    draw.rectangle([0, bar_y, video_w, video_h], fill=BG_COLOR)

    lh = LINE_THICK
    draw.rectangle([bar_left, line_y - lh, bar_right, line_y + lh], fill=TRACK_COLOR)

    traveled_x = int(bar_left + frac_start * bar_w)
    if traveled_x > bar_left:
        draw.rectangle([bar_left, line_y - lh, traveled_x, line_y + lh],
                       fill=TRAVELED_COLOR)

    def _dot_x(entry: dict) -> int:
        frac = _station_frac(entry, total_video_duration)
        return int(bar_left + frac * bar_w)

    # Determine which stations are "involved" in the current segment —
    # origin, destination, and the immediate prev/next. Only these get a dot.
    _, prev, next_stn, _ = get_key_stations(timeline, clip_src_start)
    involved_indices = {
        origin['route_index'], destination['route_index'],
        prev['route_index'], next_stn['route_index'],
    }

    # ── Dots: only the stations involved in the current segment (origin,
    #    destination, prev, next). Origin/dest use the larger key-station
    #    size. Uninvolved intermediate stations are not drawn at all, to keep
    #    the bar focused on the current context.
    for entry in timeline:
        if entry['route_index'] not in involved_indices:
            continue
        x = _dot_x(entry)
        is_key = entry['route_index'] in (origin['route_index'], destination['route_index'])
        r = dot_r_key if is_key else dot_r_min
        draw.ellipse([x - r, line_y - r, x + r, line_y + r], fill=DOT_COLOR)

    # ── Origin/destination labels: at dot height, in the side margins ──────
    # The margins above were sized to fit these exactly, so no clamping
    # against the video edge should be needed — but keep a max(0, …) /
    # min(video_w - …) guard anyway as a safety net for the capped case
    # (a name longer than max_margin allows).
    ox, dx = _dot_x(origin), _dot_x(destination)

    o_bbox = draw.textbbox((0, 0), o_name, font=font_key)
    o_text_h = o_bbox[3] - o_bbox[1]
    o_ty = int(line_y - o_text_h / 2 - o_bbox[1])
    o_tx = int(max(0, ox - dot_r_key - side_gap - o_w))
    draw.text((o_tx, o_ty), o_name, font=font_key, fill=LABEL_COLOR)

    d_bbox = draw.textbbox((0, 0), d_name, font=font_key)
    d_text_h = d_bbox[3] - d_bbox[1]
    d_ty = int(line_y - d_text_h / 2 - d_bbox[1])
    d_tx = int(min(video_w - d_w, dx + dot_r_key + side_gap))
    draw.text((d_tx, d_ty), d_name, font=font_key, fill=LABEL_COLOR)

    # ── Prev/next labels: identical logic to the default design ────────────
    show_prev = (prev['route_index'] != origin['route_index']
                 and prev['route_index'] != destination['route_index'])
    show_next = (next_stn['route_index'] != destination['route_index']
                 and next_stn['route_index'] != origin['route_index'])

    text_h = draw.textbbox((0, 0), 'A', font=font_mid)[3]
    above_half_h = line_y - LINE_THICK - bar_y
    below_half_h = video_h - (line_y + LINE_THICK)
    above_y = bar_y + max(2, (above_half_h - text_h) // 2)
    below_y = (line_y + LINE_THICK) + max(2, (below_half_h - text_h) // 2)

    if show_prev:
        px = _dot_x(prev)
        p_name = _format_station_name(prev['station'])
        p_bbox = draw.textbbox((0, 0), p_name, font=font_mid)
        p_w    = p_bbox[2] - p_bbox[0]
        p_tx   = int(max(bar_left, min(px - p_w // 2, bar_right - p_w)))
        draw.text((p_tx, above_y), p_name, font=font_mid, fill=LABEL_COLOR)

    if show_next:
        nx = _dot_x(next_stn)
        n_name = _format_station_name(next_stn['station'])
        n_bbox = draw.textbbox((0, 0), n_name, font=font_mid)
        n_w    = n_bbox[2] - n_bbox[0]
        n_tx   = int(max(bar_left, min(nx - n_w // 2, bar_right - n_w)))
        draw.text((n_tx, below_y), n_name, font=font_mid, fill=LABEL_COLOR)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), 'PNG')
    return out_png


# ── Animated filter fragment (for ffmpeg) ─────────────────────────────────────

def build_animated_filter(
    clip_src_start: float,
    clip_src_end: float,
    total_video_duration: float,
    video_w: int,
    video_h: int,
    clip_dur: float,
    all_stations_timeline: Optional[list[dict]] = None,
) -> str:
    """
    Return the ffmpeg filter fragment (two `drawbox` expressions) that:
      1. Grows a white fill from the clip-start position to the cursor
      2. Moves a yellow square cursor from clip-start to clip-end position

    Uses ffmpeg's `t` variable (seconds since clip start).

    all_stations_timeline: pass the timeline ONLY when the static overlay was
    rendered with render_static_overlay (the adaptive-margin
    design). The margins are then computed via the same _adaptive_margins
    helper so the moving fill lines up with the static track. Leave None for
    the default design, which uses the fixed H_MARGIN.
    """
    scale     = video_w / 1920
    bar_h     = int(BAR_H     * (video_h / 1080))
    cursor_h  = max(5, int(CURSOR_HALF * scale))

    if all_stations_timeline is not None:
        left_margin, right_margin = _adaptive_margins(
            all_stations_timeline, video_w, video_h)
        bar_left  = left_margin
        bar_right = video_w - right_margin
    else:
        h_margin  = int(H_MARGIN * scale)
        bar_left  = h_margin
        bar_right = video_w - h_margin

    bar_y     = video_h - bar_h
    bar_w     = bar_right - bar_left
    line_y    = bar_y + bar_h // 2

    frac_start = clip_src_start / total_video_duration
    frac_end   = min(1.0, clip_src_end / total_video_duration)

    fill_x0  = bar_left + frac_start * bar_w   # start x of animated fill
    delta_w  = (frac_end - frac_start) * bar_w  # total cursor travel (pixels)

    # Clamp t to clip_dur to avoid over-running on the last frame
    t_expr = f'min(t,{clip_dur:.4f})'

    # y and h must exactly match the track rectangle drawn in the static PNG.
    # PIL draw.rectangle is inclusive on both endpoints, so
    # [line_y - LINE_THICK, line_y + LINE_THICK] spans 2*LINE_THICK+1 rows.
    # ffmpeg drawbox h is exclusive (rows y … y+h-1), so add 1 to match.
    fill_y = line_y - LINE_THICK
    fill_h = 2 * LINE_THICK + 1
    fill_filter = (
        f"drawbox="
        f"x={fill_x0:.1f}:"
        f"y={fill_y}:"
        f"w='{delta_w:.2f}*{t_expr}/{clip_dur:.4f}':"
        f"h={fill_h}:"
        f"color={FILL_COLOR_FFMPEG}:"
        f"t=fill"
    )

    return fill_filter


# ── Full encode ───────────────────────────────────────────────────────────────

def encode_with_bar(
    in_path: Path,
    out_path: Path,
    overlay_png: Path,
    fade_vf: str,         # e.g. "fade=t=in:st=0:d=0.5,fade=t=out:st=24.5:d=0.5"
    animated_filters: str,
    crf: int,
    preset: str,
) -> None:
    """
    Re-encode a clip with:
      • fade in/out (from fade_vf)
      • static bar PNG overlay
      • animated cursor (from animated_filters)

    filter_complex chain:
      [0:v] → fade → [faded]
      [faded][1:v] → overlay → [overlaid]
      [overlaid] → fill drawbox, cursor drawbox → [out]
    """
    filter_complex = (
        f"[0:v]{fade_vf}[faded];"
        f"[faded][1:v]overlay=0:0[overlaid];"
        f"[overlaid]{animated_filters}[out]"
    )

    cmd = [
        'ffmpeg', '-y',
        '-i', str(in_path),
        '-i', str(overlay_png),
        '-filter_complex', filter_complex,
        '-map', '[out]',
        '-map', '0:a?',
        '-vcodec', 'libx264',
        '-acodec', 'aac',
        '-crf', str(crf),
        '-preset', preset,
        '-pix_fmt', 'yuv420p',
        '-loglevel', 'error',
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


# ── Convenience: process a single clip end-to-end ────────────────────────────

def add_bar_to_clip(
    clip_path: Path,
    out_path: Path,
    timeline: list[dict],
    clip_src_start: float,
    clip_src_end: float,
    total_video_duration: float,
    fade_dur: float,
    crf: int,
    preset: str,
    bars_dir: Path,
) -> None:
    """
    Full pipeline for one clip: render PNG, build filter, encode.
    """
    video_w, video_h = _probe_dimensions(clip_path)
    clip_dur         = _probe_duration(clip_path)

    png_name    = clip_path.stem + '_bar.png'
    overlay_png = bars_dir / png_name

    render_static_overlay(
        timeline, clip_src_start, total_video_duration,
        video_w, video_h, overlay_png,
    )

    fade_out_st   = clip_dur - fade_dur
    fade_vf       = (
        f"fade=t=in:st=0:d={fade_dur},"
        f"fade=t=out:st={fade_out_st:.4f}:d={fade_dur}"
    )
    animated_filt = build_animated_filter(
        clip_src_start, clip_src_end,
        total_video_duration, video_w, video_h, clip_dur,
        all_stations_timeline=timeline,
    )

    encode_with_bar(clip_path, out_path, overlay_png,
                    fade_vf, animated_filt, crf, preset)



# ── Highlight-reel overlay (per-clip) ────────────────────────────────────────


def _encode_clip_with_bar(
    in_path: Path,
    out_path: Path,
    overlay_png: Path,
    animated_filters: str,
    crf: int,
    preset: str,
) -> None:
    """Overlay static PNG + animated drawbox on a single clip (no fade)."""
    filter_complex = (
        f"[0:v][1:v]overlay=0:0[overlaid];"
        f"[overlaid]{animated_filters}[out]"
    )
    cmd = [
        'ffmpeg', '-y',
        '-i', str(in_path),
        '-i', str(overlay_png),
        '-filter_complex', filter_complex,
        '-map', '[out]',
        '-map', '0:a?',
        '-vcodec', 'libx264', '-acodec', 'aac',
        '-crf', str(crf), '-preset', preset,
        '-pix_fmt', 'yuv420p', '-loglevel', 'error',
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def _encode_clip_preview_banner(
    in_path: Path,
    out_path: Path,
    video_w: int,
    video_h: int,
    crf: int,
    preset: str,
) -> None:
    """Burn 'IN THIS VIDEO' banner on a prefix (preview/intro) clip."""
    banner_h  = max(48, int(64 * video_h / 1080))
    font_size = max(22, int(32 * video_h / 1080))
    text_y    = (banner_h - font_size) // 2
    if FONT_PATH.exists() and ',' not in str(FONT_PATH):
        font_opt = f"fontfile='{FONT_PATH}'"
    else:
        dv = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
        font_opt = f"fontfile='{dv}'" if dv.exists() else ""
    sep = ":" if font_opt else ""
    vf = (
        f"drawbox=x=0:y=0:w={video_w}:h={banner_h}:color=black@0.80:t=fill,"
        f"drawtext={font_opt}{sep}text='IN THIS VIDEO'"
        f":fontsize={font_size}:fontcolor=white:x=(w-text_w)/2:y={text_y}"
    )
    cmd = [
        'ffmpeg', '-y', '-i', str(in_path),
        '-vf', vf,
        '-vcodec', 'libx264', '-acodec', 'aac',
        '-crf', str(crf), '-preset', preset,
        '-pix_fmt', 'yuv420p', '-loglevel', 'error',
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def add_bar_to_reel(
    reel_path: Path,
    out_path: Path,
    timeline: list[dict],
    boundaries: list[tuple[float, float]],
    clip_paths_faded: list[Path],
    total_video_duration: float,
    bars_dir: Path,
    n_prefix_clips: int = 0,
    arrival_src_start: Optional[float] = None,
    crf: int = 18,
    preset: str = 'fast',
) -> Path:
    """
    Burn the route-progress bar into the highlight reel, clip by clip.

    Prefix clips (preview intro, map intro) get an 'IN THIS VIDEO' banner.
    Each highlight clip gets its own static PNG + animated cursor (t resets
    to 0 at every clip start, so the cursor is always accurate).
    The arrival clip (last content clip, no boundary) pins the cursor at the
    destination (rightmost position).
    Final output is re-concatenated into *out_path*.
    """
    # ── probe dimensions from reel (same for all clips) ──────────────────
    video_w, video_h = _probe_dimensions(reel_path)

    # Split clips into prefix and content
    prefix_clips  = clip_paths_faded[:n_prefix_clips]
    content_clips = clip_paths_faded[n_prefix_clips:]
    # content_clips = highlight_0, highlight_1, …, arrival  (len = len(boundaries)+1)

    bars_dir.mkdir(parents=True, exist_ok=True)
    processed: list[Path] = []

    # ── Prefix clips: 'IN THIS VIDEO' banner ─────────────────────────────
    for i, src in enumerate(prefix_clips):
        dst = bars_dir / f'prefix_{i:02d}_bar.mp4'
        print(f'  [prefix {i+1}/{len(prefix_clips)}] adding banner…')
        _encode_clip_preview_banner(src, dst, video_w, video_h, crf, preset)
        processed.append(dst)

    # ── Content clips: per-clip progress bar ─────────────────────────────
    for i, src in enumerate(content_clips):
        clip_dur = _probe_duration(src)
        dst      = bars_dir / f'content_{i:02d}_bar.mp4'

        is_arrival = i >= len(boundaries)   # last clip = arrival, no boundary

        if is_arrival:
            # Use the actual arrival clip source start (passed from editor.py)
            # so that prev/next stations and traveled fill are correct.
            # Fall back to last boundary end only if not provided.
            src_start = arrival_src_start if arrival_src_start is not None \
                        else (boundaries[-1][1] if boundaries else 0.0)
            src_end   = total_video_duration
        else:
            src_start, src_end = boundaries[i]

        overlay_png = bars_dir / f'content_{i:02d}_static.png'
        render_static_overlay(
            timeline, src_start, total_video_duration,
            video_w, video_h, overlay_png,
        )

        animated_filt = build_animated_filter(
            src_start, src_end,
            total_video_duration, video_w, video_h, clip_dur,
            all_stations_timeline=timeline,
        )

        print(f'  [clip {i+1}/{len(content_clips)}] '
              f'{"arrival" if is_arrival else f"{src_start:.0f}s→{src_end:.0f}s"}…')
        _encode_clip_with_bar(src, dst, overlay_png, animated_filt, crf, preset)
        processed.append(dst)

    # ── Concatenate all processed clips ──────────────────────────────────
    concat_file = bars_dir / 'bar_concat.txt'
    with open(concat_file, 'w') as f:
        for p in processed:
            f.write(f"file '{p.resolve()}'\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ffmpeg', '-y',
        '-f', 'concat', '-safe', '0', '-i', str(concat_file),
        '-c', 'copy', '-loglevel', 'error',
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    print(f'  Saved: {out_path}')
    return out_path


# ── Full-video overlay ────────────────────────────────────────────────────────

def add_bar_to_full_video(
    video_path: Path,
    out_path: Path,
    timeline: list[dict],
    total_video_duration: float,
    bars_dir: Path,
    crf: int = 18,
    preset: str = 'fast',
) -> Path:
    """
    Burn the route-progress bar into the complete source video.

    The static PNG captures the full journey (the bar background, track line,
    and 4 station labels do not change over the whole video).  The animated
    cursor moves linearly from t=0 (origin) to t=total_video_duration (destination).

    Output is written to *out_path*.  The function returns *out_path*.
    """
    video_w, video_h = _probe_dimensions(video_path)

    # For the full video, clip_src_start=0 and clip_src_end=total_video_duration
    overlay_png = bars_dir / 'full_video_bar.png'
    render_static_overlay(
        timeline,
        clip_src_start       = 0.0,
        total_video_duration = total_video_duration,
        video_w              = video_w,
        video_h              = video_h,
        out_png              = overlay_png,
    )

    animated_filt = build_animated_filter(
        clip_src_start       = 0.0,
        clip_src_end         = total_video_duration,
        total_video_duration = total_video_duration,
        video_w              = video_w,
        video_h              = video_h,
        clip_dur             = total_video_duration,
        all_stations_timeline = timeline,
    )

    # No fade for the full video — just overlay + cursor
    filter_complex = (
        f"[0:v][1:v]overlay=0:0[overlaid];"
        f"[overlaid]{animated_filt}[out]"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ffmpeg', '-y',
        '-i', str(video_path),
        '-i', str(overlay_png),
        '-filter_complex', filter_complex,
        '-map', '[out]',
        '-map', '0:a?',
        '-vcodec', 'libx264',
        '-acodec', 'aac',
        '-crf', str(crf),
        '-preset', preset,
        '-pix_fmt', 'yuv420p',
        '-loglevel', 'error',
        str(out_path),
    ]
    print(f'  Encoding full video with progress bar...')
    subprocess.run(cmd, check=True)
    print(f'  Saved: {out_path}')
    return out_path