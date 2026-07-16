# thumbnail.py
import re
import json
import urllib.request
import urllib.parse
import numpy as np
from pathlib import Path
from typing import Optional
from PIL import Image, ImageDraw, ImageFont
import requests
import clip
import torch


# ── Constants ─────────────────────────────────────────────────────────────
THUMBNAIL_W    = 1920
THUMBNAIL_H    = 1080
FLAG_CACHE_DIR = Path(__file__).parent / '.flag_cache'

BLUE_COLOR   = (0, 80, 180)
RED_COLOR    = (200, 20, 20)
WHITE_COLOR  = (255, 255, 255)

FONT_PATH = Path('/home/afox/Downloads/Barlow_Condensed,Quantico,Zen_Dots/Barlow_Condensed/Barlow_Condensed-Bold.ttf')


# ── AI upscaler (Real-ESRGAN, lazy singleton) ─────────────────────────────

_realesrgan_upsampler = None   # loaded once on first use

def _get_upsampler():
    """
    Load RealESRGAN_x2plus via spandrel on first call and cache the instance.
    2x upscale is sufficient to produce a sharp 1920x1080 thumbnail from a
    typical 1280x720 or 1920x1080 source frame, and uses far less VRAM than 4x.
    Requires: pip install spandrel
    Downloads ~67 MB model weights on first use (cached in ~/.cache/upscaler/).
    Returns None if the package is not installed.
    """
    global _realesrgan_upsampler
    if _realesrgan_upsampler is not None:
        return _realesrgan_upsampler

    try:
        from spandrel import ModelLoader

        weights_url   = ('https://github.com/xinntao/Real-ESRGAN/releases'
                         '/download/v0.2.1/RealESRGAN_x2plus.pth')
        weights_cache = Path.home() / '.cache' / 'upscaler' / 'RealESRGAN_x2plus.pth'
        weights_cache.parent.mkdir(parents=True, exist_ok=True)
        if not weights_cache.exists():
            print('  Downloading RealESRGAN_x2plus weights (~67 MB)...')
            urllib.request.urlretrieve(weights_url, weights_cache)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model  = ModelLoader().load_from_file(str(weights_cache))
        model  = model.model.to(device).eval()
        _realesrgan_upsampler = (model, device)
        print(f'  RealESRGAN_x2plus loaded on {device}.')
        return _realesrgan_upsampler

    except ImportError:
        print('  spandrel not installed — falling back to LANCZOS upscaling.')
        print('  To enable AI upscaling: pip install spandrel')
        return None


def _ai_upscale(frame_path: str) -> Image.Image:
    """
    Upscale the source frame 2× with RealESRGAN_x2plus using tiled inference,
    then LANCZOS-resize to the thumbnail canvas size.
    2x is sufficient for sharp 1920x1080 output from typical video frames and
    uses much less VRAM than 4x.
    Falls back to plain LANCZOS if spandrel is unavailable.
    """
    upsampler = _get_upsampler()
    src = Image.open(frame_path).convert('RGB')

    if upsampler is not None:
        model, device = upsampler
        img_np = np.array(src).astype(np.float32) / 255.0  # H W C  [0,1]
        h, w   = img_np.shape[:2]
        scale  = 2
        tile   = 512   # 512 input → 1024 output — ample context, ~300 MB VRAM
        pad    = 16    # overlap to remove seam artifacts

        out_h = h * scale
        out_w = w * scale
        output = np.zeros((out_h, out_w, 3), dtype=np.float32)

        for y in range(0, h, tile):
            for x in range(0, w, tile):
                x0 = max(0, x - pad);  y0 = max(0, y - pad)
                x1 = min(w, x + tile + pad);  y1 = min(h, y + tile + pad)

                tile_np = img_np[y0:y1, x0:x1]
                tile_t  = torch.from_numpy(tile_np).permute(2, 0, 1).unsqueeze(0).to(device)

                with torch.no_grad():
                    out_t = model(tile_t).clamp(0, 1)

                out_np = out_t.squeeze(0).permute(1, 2, 0).cpu().numpy()

                crop_x0 = (x - x0) * scale;  crop_y0 = (y - y0) * scale
                crop_x1 = crop_x0 + min(tile, w - x) * scale
                crop_y1 = crop_y0 + min(tile, h - y) * scale

                ox0 = x * scale;  oy0 = y * scale
                ox1 = min(out_w, ox0 + min(tile, w - x) * scale)
                oy1 = min(out_h, oy0 + min(tile, h - y) * scale)

                output[oy0:oy1, ox0:ox1] = out_np[crop_y0:crop_y1, crop_x0:crop_x1]

        upscaled = Image.fromarray((output * 255).astype(np.uint8))
    else:
        upscaled = src

    return upscaled.resize((THUMBNAIL_W, THUMBNAIL_H), Image.LANCZOS).convert('RGBA')


# ── Country / flag helpers ────────────────────────────────────────────────


# Fallback map for well-known cities/stations that Nominatim might miss or
# that are commonly used in train cab-ride videos.
_KNOWN_CITIES: dict[str, str] = {
    # Scandinavia
    'oslo': 'NO', 'bergen': 'NO', 'trondheim': 'NO', 'stavanger': 'NO',
    'stockholm': 'SE', 'gothenburg': 'SE', 'göteborg': 'SE', 'malmo': 'SE', 'malmö': 'SE',
    'copenhagen': 'DK', 'københavn': 'DK',
    'helsinki': 'FI',
    # UK & Ireland
    'london': 'GB', 'edinburgh': 'GB', 'glasgow': 'GB', 'manchester': 'GB',
    'birmingham': 'GB', 'leeds': 'GB', 'bristol': 'GB', 'cardiff': 'GB',
    'dublin': 'IE',
    # Western Europe
    'paris': 'FR', 'lyon': 'FR', 'marseille': 'FR', 'bordeaux': 'FR', 'lille': 'FR',
    'amsterdam': 'NL', 'rotterdam': 'NL', 'utrecht': 'NL',
    'brussels': 'BE', 'bruxelles': 'BE', 'antwerp': 'BE', 'antwerpen': 'BE',
    'berlin': 'DE', 'munich': 'DE', 'münchen': 'DE', 'hamburg': 'DE',
    'frankfurt': 'DE', 'cologne': 'DE', 'köln': 'DE', 'stuttgart': 'DE',
    'zurich': 'CH', 'zürich': 'CH', 'bern': 'CH', 'geneva': 'CH', 'genève': 'CH',
    'vienna': 'AT', 'wien': 'AT', 'salzburg': 'AT', 'innsbruck': 'AT',
    'rome': 'IT', 'roma': 'IT', 'milan': 'IT', 'milano': 'IT',
    'florence': 'IT', 'firenze': 'IT', 'venice': 'IT', 'venezia': 'IT',
    'naples': 'IT', 'napoli': 'IT', 'turin': 'IT', 'torino': 'IT',
    'madrid': 'ES', 'barcelona': 'ES', 'seville': 'ES', 'sevilla': 'ES',
    'lisbon': 'PT', 'lisboa': 'PT', 'porto': 'PT',
    # Central & Eastern Europe
    'prague': 'CZ', 'praha': 'CZ', 'brno': 'CZ',
    'warsaw': 'PL', 'warszawa': 'PL', 'krakow': 'PL', 'kraków': 'PL',
    'budapest': 'HU', 'bratislava': 'SK',
    'bucharest': 'RO', 'bucurești': 'RO',
    'sofia': 'BG', 'zagreb': 'HR', 'ljubljana': 'SI', 'belgrade': 'RS',
    # Russia & former Soviet
    'moscow': 'RU', 'moskva': 'RU', 'saint petersburg': 'RU', 'st. petersburg': 'RU',
    'kyiv': 'UA', 'kiev': 'UA',
    # Asia
    'tokyo': 'JP', 'osaka': 'JP', 'kyoto': 'JP',
    'beijing': 'CN', 'shanghai': 'CN',
    'mumbai': 'IN', 'delhi': 'IN', 'new delhi': 'IN',
}


def _get_country_code(station_name: str) -> Optional[str]:
    """
    Return the ISO-2 country code for a station/city name.
    Checks a local fallback dictionary first, then queries Nominatim
    with retries and an increased timeout.
    """
    # ── 1. Local fallback ─────────────────────────────────────────────────
    key = station_name.strip().lower()
    if key in _KNOWN_CITIES:
        return _KNOWN_CITIES[key]

    # ── 2. Nominatim with retries ─────────────────────────────────────────
    params = urllib.parse.urlencode({
        'q':              station_name,
        'format':         'json',
        'limit':          '1',
        'addressdetails': '1',
    })
    url = f'https://nominatim.openstreetmap.org/search?{params}'
    req = urllib.request.Request(url, headers={'User-Agent': 'TrainCabRideHighlights/1.0'})

    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                results = json.loads(resp.read())
            if results:
                cc = results[0].get('address', {}).get('country_code', '')
                return cc.upper() if cc else None
            break  # got a valid (empty) response — no point retrying
        except Exception as e:
            if attempt < 2:
                import time
                time.sleep(1.5 * (attempt + 1))
            else:
                print(f'  Geocoding failed for "{station_name}" after 3 attempts: {e}')
    return None


def _get_flag_image(country_code: str, height: int = 100) -> Optional[Image.Image]:
    """
    Download (and locally cache) a flag PNG for the ISO-2 country code.
    Returns a PIL RGBA image resized to the requested height.
    """
    FLAG_CACHE_DIR.mkdir(exist_ok=True)
    cc         = country_code.lower()
    cache_path = FLAG_CACHE_DIR / f'{cc}.png'

    if not cache_path.exists():
        url = f'https://flagcdn.com/h120/{cc}.png'
        req = urllib.request.Request(
            url, headers={'User-Agent': 'TrainCabRideHighlights/1.0'}
        )
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                cache_path.write_bytes(resp.read())
        except Exception as e:
            print(f'  Flag download failed for {cc.upper()}: {e}')
            return None

    try:
        flag   = Image.open(cache_path).convert('RGBA')
        new_w  = int(height * flag.width / flag.height)
        return flag.resize((new_w, height), Image.LANCZOS)
    except Exception:
        return None


def _colorfulness(path: str) -> float:
    """
    Hasler & Süsstrunk colorfulness metric — higher means more vivid colours.
    """
    img = np.array(Image.open(path).convert('RGB'), dtype=np.float32)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    rg = R - G
    yb = 0.5 * (R + G) - B
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) +
                 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def select_thumbnail_frames(frames_to_process: list,
                             embedding_matrix: np.ndarray,
                             clip_model, clip_preprocess,
                             device: str) -> tuple:
    """
    Select thumbnail frames by combining:
      • CLIP scenic score
      • Colorfulness (Hasler & Süsstrunk metric)
      • Brightness sweet-spot (prefer 90–190 mean brightness)
    Stationary and tunnel frames are excluded before scoring.
    Returns the two best frames ranked by the combined score.
    """

    good_prompts = [
        'a scenic view from a train window',
        'beautiful landscape seen from a moving train',
        'train tracks through countryside',
        'view from train cab of railway ahead',
        'scenic railway journey',
    ]
    bad_prompts = [
        'camera settings text overlay',
        'black screen with text',
        'channel logo or watermark',
        'graphic overlay on video',
        'dark screen with white text',
        'camera information display',
        'static image with text',
    ]

    all_prompts  = good_prompts + bad_prompts
    text_tokens  = clip.tokenize(all_prompts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # ── Pre-filter: drop stationary, tunnel, and graphic frames ──────────
    candidates = [
        (i, rec) for i, rec in enumerate(frames_to_process)
        if not rec.get('is_stationary', False)
        and not rec.get('is_tunnel_interior', False)
        and not rec.get('is_graphic', False)
    ]

    if len(candidates) < 2:
        # Fallback: use everything
        candidates = list(enumerate(frames_to_process))

    cand_indices = [i for i, _ in candidates]
    cand_frames  = [rec for _, rec in candidates]
    cand_embs    = embedding_matrix[cand_indices]

    # ── CLIP scenic score ─────────────────────────────────────────────────
    print('  Scoring frames for thumbnail selection...')
    scenic_scores = []
    for rec in cand_frames:
        emb = torch.tensor(rec['embedding']).unsqueeze(0).to(device)
        with torch.no_grad():
            sims = (emb @ text_features.T).squeeze(0).cpu().numpy()
        scenic_scores.append(
            sims[:len(good_prompts)].mean() - sims[len(good_prompts):].mean()
        )
    scenic_scores = np.array(scenic_scores)

    # ── Colorfulness score ────────────────────────────────────────────────
    color_scores = np.array([_colorfulness(rec['path']) for rec in cand_frames])

    # ── Brightness sweet-spot score (peaks at brightness ~140) ───────────
    brightness = np.array([rec.get('brightness', 128) for rec in cand_frames])
    bright_scores = 1.0 - np.abs(brightness - 140) / 140   # 1.0 at 140, 0 at 0/280

    # ── Normalise each component to [0, 1] ───────────────────────────────
    def _norm(arr):
        lo, hi = arr.min(), arr.max()
        return (arr - lo) / (hi - lo + 1e-8)

    combined = (
        0.5 * _norm(scenic_scores) +
        0.3 * _norm(color_scores)  +
        0.2 * _norm(bright_scores)
    )

    # Only consider frames with a positive CLIP scenic score
    valid_mask = scenic_scores > 0
    if valid_mask.sum() >= 2:
        combined = np.where(valid_mask, combined, -1.0)
    else:
        print('  Warning: very few scenic frames found, using full candidate set.')

    # ── Average frame: closest to the mean CLIP embedding ─────────────────
    from sklearn.metrics.pairwise import cosine_distances
    mean_emb   = cand_embs.mean(axis=0, keepdims=True)
    distances  = cosine_distances(cand_embs, mean_emb).flatten()
    avg_idx    = int(np.argmin(distances))
    avg_frame  = cand_frames[avg_idx]
    # ── Beauty frame: highest LAION aesthetic score ─────────────────────────
    aesthetic_scores = np.array([rec.get('aesthetic_score', 0.0) for rec in cand_frames])
    beauty_idx   = int(np.argmax(aesthetic_scores))
    beauty_frame = cand_frames[beauty_idx]
    # ── 4 best combined-score frames, each ≥60 s apart ───────────────────
    ranked   = np.argsort(-combined)
    top4     = []
    selected_times: list[float] = []

    for idx in ranked:
        t = cand_frames[idx]['timestamp']
        if all(abs(t - st) >= 60 for st in selected_times):
            top4.append(cand_frames[idx])
            selected_times.append(t)
        if len(top4) == 4:
            break

    # Pad with next-best if video is too short for 4 distinct windows
    for idx in ranked:
        if len(top4) == 4:
            break
        if cand_frames[idx] not in top4:
            top4.append(cand_frames[idx])

    print(f'  Valid candidate frames: {len(cand_frames)}/{len(frames_to_process)}')
    print(f'  Average frame  : t={avg_frame["timestamp"]:.0f}s')
    print(f'  Beauty frame   : t={beauty_frame["timestamp"]:.0f}s  '
          f'aesthetic={aesthetic_scores[beauty_idx]:.3f}')
    for i, f in enumerate(top4, 1):
        idx = cand_frames.index(f)
        print(f'  Top-{i} frame    : t={f["timestamp"]:.0f}s  '
              f'score={combined[idx]:.3f}  '
              f'(scenic={scenic_scores[idx]:.3f}  '
              f'color={color_scores[idx]:.1f}  '
              f'brightness={brightness[idx]:.0f})')

    return avg_frame, beauty_frame, *top4




# ── Font loader ───────────────────────────────────────────────────────────

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    if not FONT_PATH.exists() or FONT_PATH.stat().st_size < 1000:
        import subprocess
        subprocess.run([
            'wget', '-q',
            'https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-Bold.ttf',
            '-O', str(FONT_PATH)
        ], check=True)
    return ImageFont.truetype(str(FONT_PATH), size)


# ── Station name extractor ────────────────────────────────────────────────

def extract_stations(title: str) -> tuple:
    """
    Try to extract origin and destination station names from video title.
    Uses regex first, falls back to LLM if no match found.
    Returns (origin, destination) or (None, None) if extraction fails.
    """
    patterns = [
        r'([A-Za-zÀ-ž\s\.\-]+?)\s*[-–→➜]+\s*([A-Za-zÀ-ž\s\.\-]+?)(?:\s*\d|$|\|)',
        r'(?:from|von|de|da|od)\s+([A-Za-zÀ-ž\s]+?)\s+(?:to|nach|à|a|do)\s+([A-Za-zÀ-ž\s]+?)(?:\s*\d|$|\|)',
    ]

    for pattern in patterns:
        match = re.search(pattern, title, re.IGNORECASE)
        if match:
            origin      = match.group(1).strip()
            destination = match.group(2).strip()
            if len(origin) > 2 and len(destination) > 2:
                return origin, destination

    return _extract_stations_llm(title)


def _extract_stations_llm(title: str) -> tuple:
    import urllib.request
    payload = json.dumps({
        'model'     : 'claude-sonnet-4-20250514',
        'max_tokens': 100,
        'messages'  : [{
            'role'   : 'user',
            'content': (
                f'Extract the origin and destination station names from this train cab ride video title. '
                f'Reply with ONLY a JSON object like {{"origin": "...", "destination": "..."}}. '
                f'If you cannot find them, reply with {{"origin": null, "destination": null}}.\n\n'
                f'Title: {title}'
            )
        }]
    }).encode()

    req = urllib.request.Request(
        'https://api.anthropic.com/v1/messages',
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )

    try:
        with urllib.request.urlopen(req) as resp:
            data   = json.loads(resp.read())
            text   = data['content'][0]['text'].strip()
            result = json.loads(text)
            return result.get('origin'), result.get('destination')
    except Exception as e:
        print(f'  LLM extraction failed: {e}')
        return None, None


def confirm_stations(origin: str, destination: str) -> tuple:
    """
    Ask user to confirm extracted station names.
    Allows manual correction if wrong.
    """
    print(f'\n  Extracted stations:')
    print(f'    Origin      : {origin or "NOT FOUND"}')
    print(f'    Destination : {destination or "NOT FOUND"}')

    answer = input('\n  Are these correct? [y/n]: ').strip().lower()

    if answer != 'y':
        new_origin = input(
            f'  Enter origin station [{origin or ""}]: '
        ).strip()
        new_destination = input(
            f'  Enter destination station [{destination or ""}]: '
        ).strip()

        # Keep original if user just hits enter
        if new_origin:
            origin = new_origin
        if new_destination:
            destination = new_destination

    return origin, destination


def _confirm_country(station_name: str, detected_cc: Optional[str]) -> Optional[str]:
    """
    Show the auto-detected ISO-2 country code for a station and let the user
    correct it. Press Enter to accept, or type a new 2-letter code.
    Type 'none' to skip the flag for this station.
    """
    label = station_name or 'station'
    print(f'\n  Country for "{label}": {detected_cc or "NOT FOUND"}')
    answer = input(
        f'  Press Enter to confirm, or type a 2-letter country code (or "none" to skip): '
    ).strip()

    if answer.lower() == 'none':
        return None
    if answer:
        return answer.upper()
    return detected_cc



def _compose_thumbnail(frame_path: str, origin: str, destination: str,
                        output_path: Path,
                        origin_flag: Optional[Image.Image] = None,
                        dest_flag:   Optional[Image.Image] = None,
                        duration_min: Optional[int] = None):
    """
    Compose a single thumbnail from a frame image.
    Banners are semi-transparent; flags are placed at the edges of the
    bottom banner if supplied.
    duration_min, when given, is shown in the top-right badge as
    "N MINUTES HIGHLIGHTS".
    """
    # Underscores in station names are always displayed as spaces
    origin      = (origin      or '').replace('_', ' ')
    destination = (destination or '').replace('_', ' ')

    img = _ai_upscale(frame_path)

    # ── Subtle visual enhancement ─────────────────────────────────────────
    from PIL import ImageEnhance
    img_rgb = img.convert('RGB')
    img_rgb = ImageEnhance.Contrast(img_rgb).enhance(1.12)
    img_rgb = ImageEnhance.Color(img_rgb).enhance(1.20)
    img_rgb = ImageEnhance.Sharpness(img_rgb).enhance(1.10)
    img     = img_rgb.convert('RGBA')

    # ── Font sizes ────────────────────────────────────────────────────────
    font_station = _load_font(110)   # station names — larger
    font_badge   = _load_font(80)    # badge text — larger

    # ── Semi-transparent overlay layer ────────────────────────────────────
    BANNER_ALPHA = 185   # 0 = fully transparent, 255 = fully opaque (~73 %)
    overlay      = Image.new('RGBA', img.size, (0, 0, 0, 0))
    ov_draw      = ImageDraw.Draw(overlay)

    # ── Bottom blue banner ────────────────────────────────────────────────
    if origin and destination:
        station_text = f'{origin}  →  {destination}'
    elif origin:
        station_text = origin
    else:
        station_text = 'Unknown Route'

    tmp_draw = ImageDraw.Draw(img)   # measure only — img not modified yet

    banner_pad_x = 50
    banner_pad_y = 55

    # Lock banner height to the maximum (110 pt) font so it never shrinks
    _bbox_max = tmp_draw.textbbox((0, 0), station_text, font=font_station)
    banner_h  = (_bbox_max[3] - _bbox_max[1]) + banner_pad_y * 2
    banner_y  = THUMBNAIL_H - banner_h

    # Pre-compute flag widths so we know how much horizontal space is taken
    _flag_h   = banner_h - 24   # same formula used when pasting flags below
    _flag_gap = 20              # minimum gap between flag edge and text
    _flag_pad = 35
    left_used  = 0
    right_used = 0
    if origin_flag:
        _fw = int(_flag_h * origin_flag.width / origin_flag.height)
        left_used = _flag_pad + _fw + _flag_gap
    if dest_flag:
        _fw = int(_flag_h * dest_flag.width / dest_flag.height)
        right_used = _flag_pad + _fw + _flag_gap

    available_text_w = THUMBNAIL_W - left_used - right_used - 2 * banner_pad_y

    # Shrink font_station until text fits the available width (minimum 50 pt)
    font_size = 110
    while True:
        bbox   = tmp_draw.textbbox((0, 0), station_text, font=font_station)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        if text_w <= available_text_w or font_size <= 50:
            break
        font_size   -= 4
        font_station = _load_font(font_size)

    ov_draw.rectangle(
        [(0, banner_y), (THUMBNAIL_W, THUMBNAIL_H)],
        fill=(*BLUE_COLOR, BANNER_ALPHA),
    )

    # ── Top-right red badge ────────────────────────────────────────────────
    # Include the duration ("N MINUTES HIGHLIGHTS") when available, otherwise
    # fall back to the plain "CAB RIDE HIGHLIGHTS" label.
    if duration_min:
        badge_text = f'{duration_min} MINUTES HIGHLIGHTS'
    else:
        badge_text = 'CAB RIDE HIGHLIGHTS'
    bbox       = tmp_draw.textbbox((0, 0), badge_text, font=font_badge)
    bw         = bbox[2] - bbox[0]
    bh         = bbox[3] - bbox[1]
    pad        = 28

    badge_w = bw + pad * 2
    badge_h = bh + pad * 2   # symmetric top + bottom padding
    badge_x = THUMBNAIL_W - badge_w - 16
    badge_y = 16

    ov_draw.rectangle(
        [(badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h)],
        fill=(*RED_COLOR, BANNER_ALPHA),
    )

    # ── Composite overlay onto image ──────────────────────────────────────
    img  = Image.alpha_composite(img, overlay)

    # ── Paste flags into the banner (after overlay, before text) ─────────
    flag_pad    = 35
    flag_h      = banner_h - 24   # leave 12 px breathing room top and bottom
    flag_y      = banner_y + (banner_h - flag_h) // 2
    border_size = 4                # white border thickness in px

    def _resize_flag(f: Image.Image) -> Image.Image:
        new_w = int(flag_h * f.width / f.height)
        return f.resize((new_w, flag_h), Image.LANCZOS)

    def _paste_flag_with_border(f: Image.Image, x: int, y: int) -> None:
        """Paste a white rectangle slightly larger than the flag, then the flag."""
        bw = f.width  + border_size * 2
        bh = f.height + border_size * 2
        border = Image.new('RGBA', (bw, bh), (255, 255, 255, 255))
        img.paste(border, (x - border_size, y - border_size), border)
        img.paste(f, (x, y), f)

    if origin_flag:
        of = _resize_flag(origin_flag)
        _paste_flag_with_border(of, flag_pad, flag_y)

    if dest_flag:
        df = _resize_flag(dest_flag)
        _paste_flag_with_border(df, THUMBNAIL_W - flag_pad - df.width, flag_y)

    draw = ImageDraw.Draw(img)

    # ── Station name text (with shadow) ───────────────────────────────────
    text_x = (THUMBNAIL_W - text_w) // 2
    text_y = banner_y + (banner_h - text_h) // 2   # vertically centred even if font was shrunk
    draw.text((text_x + 3, text_y + 3), station_text,
              font=font_station, fill=(0, 0, 0, 180))
    draw.text((text_x, text_y), station_text,
              font=font_station, fill=WHITE_COLOR)

    # ── Badge text ────────────────────────────────────────────────────────
    draw.text(
        (badge_x + pad - bbox[0], badge_y + pad - bbox[1]),
        badge_text,
        font=font_badge,
        fill=WHITE_COLOR,
    )

    img.convert('RGB').save(str(output_path), quality=95)
    print(f'  Saved: {output_path.name}')


# ── Main entry point ──────────────────────────────────────────────────────

def generate_thumbnails(frames_to_process: list,
                        embedding_matrix: np.ndarray,
                        title: str,
                        project_dir: Path,
                        clip_model=None,
                        clip_preprocess=None,
                        device: str = 'cpu',
                        origin: str = None,
                        destination: str = None,
                        origin_cc: Optional[str] = None,
                        dest_cc: Optional[str] = None,
                        duration_min: Optional[int] = None) -> tuple:

    thumbs_dir = project_dir / 'thumbnails'
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # ── Extract and confirm station names (skip if already confirmed) ────
    if origin is None or destination is None:
        origin, destination = extract_stations(title)
        origin, destination = confirm_stations(origin, destination)
    print(f'  Using: {origin} → {destination}')

    # ── Video duration in minutes (for the badge) ────────────────────────
    # Derive from the frames if not supplied: the last frame's timestamp is
    # the video length in seconds. Rounded to the nearest minute.
    if duration_min is None and frames_to_process:
        last_ts = max((f.get('timestamp', 0) for f in frames_to_process), default=0)
        duration_min = int(round(last_ts / 60)) or None

    # ── Geocode stations and fetch flags (skip if already confirmed) ────
    print('  Fetching country flags...')
    if origin_cc is None and origin:
        origin_cc = _get_country_code(origin)
        origin_cc = _confirm_country(origin, origin_cc)
    if dest_cc is None and destination:
        dest_cc = _get_country_code(destination)
        dest_cc = _confirm_country(destination, dest_cc)

    origin_flag = _get_flag_image(origin_cc) if origin_cc else None
    dest_flag   = _get_flag_image(dest_cc)   if dest_cc   else None
    if origin_cc:
        print(f'    Origin      : {origin_cc} {"✓" if origin_flag else "(flag unavailable)"}')
    if dest_cc:
        print(f'    Destination : {dest_cc} {"✓" if dest_flag else "(flag unavailable)"}')

    # ── Select frames using CLIP scenic scoring ───────────────────────────
    avg_frame, beauty_frame, *top4_frames = select_thumbnail_frames(
        frames_to_process, embedding_matrix,
        clip_model, clip_preprocess, device
    )

    # ── Compose thumbnails ────────────────────────────────────────────
    thumb_avg    = thumbs_dir / 'thumbnail_avg.jpg'
    thumb_beauty = thumbs_dir / 'thumbnail_beauty.jpg'
    _compose_thumbnail(avg_frame['path'],    origin, destination, thumb_avg,
                       origin_flag, dest_flag, duration_min)
    _compose_thumbnail(beauty_frame['path'], origin, destination, thumb_beauty,
                       origin_flag, dest_flag, duration_min)

    top4_paths = []
    for i, frame in enumerate(top4_frames, 1):
        path = thumbs_dir / f'thumbnail_{i}.jpg'
        _compose_thumbnail(frame['path'], origin, destination, path,
                           origin_flag, dest_flag, duration_min)
        top4_paths.append(path)

    all_thumbs = [thumb_avg, thumb_beauty] + top4_paths
    return *all_thumbs, origin, destination

# ── Standalone mode ───────────────────────────────────────────────────────

def reel_duration_min(project_dir: Path) -> Optional[int]:
    """
    Auto-detect the highlight reel's duration in minutes (rounded) by probing
    the reel file in <project>/videos/. Prefers *_with_bar.mp4, then
    *reel*/*highlight*. Returns None if no reel can be found/probed.
    """
    import subprocess
    videos_dir = project_dir / 'videos'
    if not videos_dir.exists():
        return None
    candidates = (sorted(videos_dir.glob('*_with_bar.mp4'))
                  + sorted(videos_dir.glob('*reel*.mp4'))
                  + sorted(videos_dir.glob('*highlight*.mp4')))
    for path in candidates:
        try:
            out = subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            return int(round(float(out) / 60))
        except Exception:
            continue
    return None


if __name__ == '__main__':
    import argparse
    import glob
    import torch
    import clip

    parser = argparse.ArgumentParser(
        description='Generate thumbnails for a processed video project'
    )
    parser.add_argument('--project', required=True,
                        help='Path to project folder')
    parser.add_argument('--title',   required=True,
                        help='Original video title')
    parser.add_argument('--reel', default=None,
                        help='Path to the highlight reel, to read its duration for '
                             'the thumbnail badge (default: auto-detect in videos/).')
    parser.add_argument('--duration-min', type=int, default=None,
                        help='Override the badge duration in minutes (default: '
                             'auto-detected from the reel).')
    args = parser.parse_args()

    project_dir = Path(args.project)

    # Reel duration for badge: explicit --duration-min > --reel file > auto-detect.
    duration_min = args.duration_min
    if duration_min is None and args.reel:
        import subprocess
        try:
            out = subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'default=noprint_wrappers=1:nokey=1', args.reel],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            duration_min = int(round(float(out) / 60))
        except Exception as e:
            print(f'  Could not probe --reel: {e}')
    if duration_min is None:
        duration_min = reel_duration_min(project_dir)
    if duration_min is not None:
        print(f'  Badge duration: {duration_min} min')
    else:
        print('  No reel found — badge will derive duration from frames (full video).')

    device      = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # Load CLIP
    print('Loading CLIP...')
    clip_model, clip_preprocess = clip.load('ViT-B/32', device=device)
    clip_model.eval()

    # Load frames
    frame_files = sorted(glob.glob(
        str(project_dir / 'frames' / 'frame_*.jpg')
    ))
    if not frame_files:
        raise RuntimeError(f'No frames found in {project_dir / "frames"}')

    frames = [
        {'frame_idx': i, 'timestamp': i * 3, 'path': path}
        for i, path in enumerate(frame_files)
    ]

    # Load cached embeddings
    emb_path = project_dir / 'embeddings' / 'embeddings.npy'
    if not emb_path.exists():
        raise RuntimeError(
            f'No embeddings found at {emb_path}. Run the full pipeline first.'
        )

    embedding_matrix = np.load(str(emb_path))
    print(f'Loaded {len(frames)} frames and embeddings {embedding_matrix.shape}')

    # Restore embeddings into frame records
    for i, rec in enumerate(frames):
        rec['embedding'] = embedding_matrix[i]

    print(f'Loaded {len(frames)} frames and embeddings {embedding_matrix.shape}')

    # Generate thumbnails
    *thumbs, origin, destination = generate_thumbnails(
        frames, embedding_matrix, args.title, project_dir,
        clip_model=clip_model,
        clip_preprocess=clip_preprocess,
        device=device,
        duration_min=duration_min,
    )
    print(f'\nThumbnails created!')