#!/usr/bin/env python3
# preview_banner.py
"""
Render a static preview image showing how the vertical-short banners will
look on an actual video frame, without processing any video.

What is rendered (top → bottom):
  ┌─────────────────────────────┐
  │  [red]  CAB RIDE HIGHLIGHTS │  ← top banner (always)
  │  [blue] Origin station      │  ← station block (if known)
  │  [blue] Destination station │
  │                             │
  │      (video frame)          │
  │                             │
  │  [red] Full video in        │  ← CTA banner at bottom
  │        description ↓        │
  └─────────────────────────────┘

Usage:
  # Pick a frame automatically from a project folder:
  python preview_banner.py --project ~/train_highlights_data/MyVideo

  # Supply a specific frame image:
  python preview_banner.py --frame ~/path/to/frame.jpg

  # Override station names:
  python preview_banner.py --project ... --origin "Zurich HB" --dest "Basel SBB"

  # Save to a custom path instead of opening the system viewer:
  python preview_banner.py --project ... --output ~/Desktop/preview.png
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ── Re-use the same constants as thumbnail.py ─────────────────────────────
from thumbnail import FONT_PATH, RED_COLOR, BLUE_COLOR

# ── Layout constants (must match make_short._apply_banner / _apply_cta_banner)
CANVAS_W     = 1080
CANVAS_H     = 1920
BANNER_ALPHA = 185          # semi-transparent fill (0 = clear, 255 = solid)

# Top banner
PAD_TOP    = 60
RED_H      = 155
GAP        = 20
LINE_H     = 130
ARROW_H    = 60
FONT_TITLE = 90
FONT_STAT  = 88
FONT_ARROW = 56
FLAG_H     = 60    # smaller flags
FLAG_PAD   = 30    # distance from canvas edge to flag
TEXT_GAP   = 16    # gap between flag (incl. border) and text
BORDER     = 3     # white border around flag

# Bottom CTA
CTA_H      = 140
FONT_CTA   = 72
PAD_BOTTOM = 280  # clear the YouTube Shorts UI bar at the bottom


# ── Helpers ───────────────────────────────────────────────────────────────

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    if FONT_PATH.exists() and FONT_PATH.stat().st_size > 1000:
        return ImageFont.truetype(str(FONT_PATH), size)
    # Graceful fallback to PIL's built-in bitmap font (no size control)
    print(f'  Warning: Barlow Condensed Bold not found at {FONT_PATH}')
    print('  Falling back to PIL default font — sizes will not match exactly.')
    return ImageFont.load_default()


def _rgba(rgb: tuple, alpha: int) -> tuple:
    return (*rgb, alpha)


def _pick_frame(project_dir: Path) -> Path:
    """Return the middle frame from the project's frames/ directory."""
    frames = sorted((project_dir / 'frames').glob('frame_*.jpg'))
    if not frames:
        raise SystemExit(f'No frames found in {project_dir / "frames"}')
    return frames[len(frames) // 2]


def _load_journey(project_dir: Path, origin_arg: str, dest_arg: str):
    """Load station names and country codes, preferring CLI args over journey.json.
    Missing country codes are resolved via _get_country_code (same as thumbnail.py)
    and written back to journey.json.
    """
    origin    = origin_arg or None
    dest      = dest_arg   or None
    origin_cc = None
    dest_cc   = None

    json_path = project_dir / 'journey.json'
    if json_path.exists():
        try:
            data      = json.loads(json_path.read_text(encoding='utf-8'))
            origin    = origin    or data.get('origin')
            dest      = dest      or data.get('destination')
            origin_cc = data.get('origin_cc')
            dest_cc   = data.get('dest_cc')
        except Exception:
            pass

    # Resolve missing country codes exactly as generate_thumbnails does
    try:
        from thumbnail import _get_country_code
        if origin and not origin_cc:
            print(f'  Resolving country for "{origin}"...')
            origin_cc = _get_country_code(origin)
        if dest and not dest_cc:
            print(f'  Resolving country for "{dest}"...')
            dest_cc = _get_country_code(dest)
    except Exception as e:
        print(f'  Warning: country code resolution failed ({e})')

    # Write back so future runs are instant
    if (origin or dest) and json_path.parent.exists():
        try:
            json_path.write_text(
                json.dumps({'origin': origin, 'destination': dest,
                            'origin_cc': origin_cc, 'dest_cc': dest_cc}),
                encoding='utf-8',
            )
        except Exception:
            pass

    return origin, dest, origin_cc, dest_cc


def _crop_vertical(img: Image.Image) -> Image.Image:
    """Center-crop a 16:9 image to 9:16, then resize to CANVAS_W × CANVAS_H."""
    w, h = img.size
    new_w = int(h * 9 / 16)
    left  = (w - new_w) // 2
    img   = img.crop((left, 0, left + new_w, h))
    return img.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)


def render_preview(frame_path: Path, origin: str, destination: str,
                   output_path: Path,
                   origin_cc: str = '', dest_cc: str = '') -> None:
    """Compose and save the preview image."""
    # ── Load and crop frame ───────────────────────────────────────────────
    base = Image.open(frame_path).convert('RGBA')
    base = _crop_vertical(base)

    # ── Overlay layer (all banners drawn here, then composited) ───────────
    overlay = Image.new('RGBA', base.size, (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay)

    font_title = _load_font(FONT_TITLE)
    font_stat  = _load_font(FONT_STAT)
    font_arrow = _load_font(FONT_ARROW)
    font_cta   = _load_font(FONT_CTA)

    # ── Red "CAB RIDE HIGHLIGHTS" box ─────────────────────────────────────
    red_y = PAD_TOP
    draw.rectangle(
        [(0, red_y), (CANVAS_W, red_y + RED_H)],
        fill=_rgba(RED_COLOR, BANNER_ALPHA),
    )
    title_text = 'CAB RIDE HIGHLIGHTS'
    bbox = draw.textbbox((0, 0), title_text, font=font_title)
    tw   = bbox[2] - bbox[0]
    th   = bbox[3] - bbox[1]
    tx   = (CANVAS_W - tw) // 2
    ty   = red_y + (RED_H - th) // 2
    draw.text((tx, ty), title_text, font=font_title, fill=(255, 255, 255, 255))

    # ── Blue station block ────────────────────────────────────────────────
    def _paste_flag_bordered(canvas, flag, x, y):
        bw = flag.width  + BORDER * 2
        bh = flag.height + BORDER * 2
        border_img = Image.new('RGBA', (bw, bh), (255, 255, 255, 255))
        canvas.paste(border_img, (x - BORDER, y - BORDER), border_img)
        canvas.paste(flag, (x, y), flag)

    n_lines = 2 if (origin and destination) else (1 if (origin or destination) else 0)
    if n_lines > 0:
        blue_y = red_y + RED_H + GAP
        blue_h = LINE_H * n_lines + (ARROW_H if n_lines == 2 else 0)
        draw.rectangle(
            [(0, blue_y), (CANVAS_W, blue_y + blue_h)],
            fill=_rgba(BLUE_COLOR, BANNER_ALPHA),
        )

        try:
            from thumbnail import _get_flag_image
            origin_flag = _get_flag_image(origin_cc, height=FLAG_H) if origin_cc and origin else None
            dest_flag   = _get_flag_image(dest_cc,   height=FLAG_H) if dest_cc   and destination else None
        except Exception as e:
            print(f'  Warning: flags skipped ({e})')
            origin_flag = dest_flag = None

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
            flag_cy = origin_line_y + LINE_H // 2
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
            flag_cy = dest_line_y + LINE_H // 2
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

    # ── Red CTA box at bottom ─────────────────────────────────────────────
    cta_y = CANVAS_H - CTA_H - PAD_BOTTOM
    draw.rectangle(
        [(0, cta_y), (CANVAS_W, cta_y + CTA_H)],
        fill=_rgba(RED_COLOR, BANNER_ALPHA),
    )
    cta_text = 'Full video in description \u2193'
    bbox = draw.textbbox((0, 0), cta_text, font=font_cta)
    tw   = bbox[2] - bbox[0]
    th   = bbox[3] - bbox[1]
    tx   = (CANVAS_W - tw) // 2
    ty   = cta_y + (CTA_H - th) // 2
    draw.text((tx, ty), cta_text, font=font_cta, fill=(255, 255, 255, 255))

    # ── Composite and save ────────────────────────────────────────────────
    result = Image.alpha_composite(base, overlay).convert('RGB')
    result.save(str(output_path), quality=95)
    print(f'  Preview saved → {output_path}')


def _open_image(path: Path) -> None:
    """Open the image with the default system viewer."""
    if sys.platform.startswith('linux'):
        for viewer in ('eog', 'feh', 'xdg-open', 'display'):
            try:
                subprocess.Popen([viewer, str(path)],
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                return
            except FileNotFoundError:
                continue
        print('  Could not find an image viewer — open the file manually.')
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', str(path)])
    else:
        subprocess.Popen(['start', str(path)], shell=True)


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Preview the vertical-short banners on a video frame.'
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--project',
                     help='Project folder — a middle frame is picked automatically')
    src.add_argument('--frame',
                     help='Explicit path to a frame image (JPG/PNG)')
    parser.add_argument('--origin',  default='',
                        help='Departure station (overrides journey.json)')
    parser.add_argument('--dest',    default='',
                        help='Arrival station (overrides journey.json)')
    parser.add_argument('--output',  default='',
                        help='Output PNG path (default: <project>/short_video/banner_preview.png '
                             'or ./banner_preview.png)')
    args = parser.parse_args()

    if args.project:
        project_dir = Path(args.project).expanduser().resolve()
        frame_path  = _pick_frame(project_dir)
        origin, destination, origin_cc, dest_cc = _load_journey(
            project_dir, args.origin, args.dest
        )
        default_out = project_dir / 'short_video' / 'banner_preview.png'
    else:
        frame_path  = Path(args.frame).expanduser().resolve()
        project_dir = frame_path.parent
        origin      = args.origin or None
        destination = args.dest   or None
        origin_cc   = None
        dest_cc     = None
        default_out = Path('banner_preview.png').resolve()

    output_path = Path(args.output).expanduser().resolve() if args.output else default_out
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f'  Frame   : {frame_path}')
    print(f'  Origin  : {origin or "(none)"}  [{origin_cc or "?"}]')
    print(f'  Dest    : {destination or "(none)"}  [{dest_cc or "?"}]')

    render_preview(frame_path, origin or '', destination or '', output_path,
                   origin_cc or '', dest_cc or '')
    _open_image(output_path)
