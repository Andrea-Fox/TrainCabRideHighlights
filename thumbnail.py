# thumbnail.py
import re
import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import requests
import clip
import torch


# ── Constants ─────────────────────────────────────────────────────────────
THUMBNAIL_W  = 2560
THUMBNAIL_H  = 1440
BADGE_H      = int(THUMBNAIL_H * 0.09)
BANNER_PADDING_X = 30  # horizontal padding inside station banner
BANNER_PADDING_Y = 40  # vertical padding inside station banner

BLUE_COLOR   = (0, 80, 180)
RED_COLOR    = (200, 20, 20)
WHITE_COLOR  = (255, 255, 255)

# FONT_PATH    = Path('/tmp/Montserrat-Bold.ttf')
FONT_PATH = Path('/home/afox/Downloads/Barlow_Condensed,Quantico,Zen_Dots/Barlow_Condensed/Barlow_Condensed-Bold.ttf')  # --- IGNORE --- Use a different font for testing


def select_thumbnail_frames(frames_to_process: list,
                             embedding_matrix: np.ndarray,
                             clip_model, clip_preprocess,
                             device: str) -> tuple:
    """
    Select thumbnail frames by scoring against 'good scenic view' prompts.
    Returns (avg_frame, div_frame) both guaranteed to be actual scenery.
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

    # Score all frames
    print('  Scoring frames for thumbnail selection...')
    scenic_scores = []

    for i, rec in enumerate(frames_to_process):
        emb   = torch.tensor(rec['embedding']).unsqueeze(0).to(device)
        with torch.no_grad():
            sims  = (emb @ text_features.T).squeeze(0).cpu().numpy()
        score = (sims[:len(good_prompts)].mean() -
                 sims[len(good_prompts):].mean())
        scenic_scores.append(score)

    scenic_scores = np.array(scenic_scores)

    # Only consider frames with positive scenic score
    valid_mask    = scenic_scores > 0
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) < 2:
        print('  Warning: very few valid scenic frames found, relaxing threshold.')
        valid_indices = np.argsort(-scenic_scores)[:max(10, len(frames_to_process) // 10)]

    valid_frames   = [frames_to_process[i] for i in valid_indices]
    valid_embeddings = embedding_matrix[valid_indices]

    print(f'  Valid scenic frames: {len(valid_frames)}/{len(frames_to_process)}')

    # Among valid frames: pick most average and most diverse
    from sklearn.metrics.pairwise import cosine_distances
    mean_emb  = valid_embeddings.mean(axis=0, keepdims=True)
    distances = cosine_distances(valid_embeddings, mean_emb).flatten()

    avg_idx   = int(np.argmin(distances))
    div_idx   = int(np.argmax(distances))

    avg_frame = valid_frames[avg_idx]
    div_frame = valid_frames[div_idx]

    print(f'  Thumbnail A (average): t={avg_frame["timestamp"]:.0f}s  scenic={scenic_scores[valid_indices[avg_idx]]:.3f}')
    print(f'  Thumbnail B (diverse): t={div_frame["timestamp"]:.0f}s  scenic={scenic_scores[valid_indices[div_idx]]:.3f}')

    return avg_frame, div_frame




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


# ── Thumbnail composer ────────────────────────────────────────────────────

def _compose_thumbnail(frame_path: str, origin: str, destination: str,
                        output_path: Path):
    """
    Compose a single thumbnail from a frame image.
    Banner height adapts to text size.
    """
    img  = Image.open(frame_path).convert('RGB')
    img  = img.resize((THUMBNAIL_W, THUMBNAIL_H), Image.LANCZOS)
    draw = ImageDraw.Draw(img)

    # ── Font sizes ────────────────────────────────────────────────────────
    font_station = _load_font(78)  # station names size
    font_arrow   = _load_font(78)  # arrow size
    font_badge   = _load_font(52)  # HIGHLIGHTS badge size

    # ── Bottom blue banner (station names) ────────────────────────────────
    if origin and destination:
        station_text = f'{origin}  →  {destination}'
    elif origin:
        station_text = origin
    else:
        station_text = 'Unknown Route'

    # Measure text to size banner dynamically
    bbox    = draw.textbbox((0, 0), station_text, font=font_station)
    text_w  = bbox[2] - bbox[0]
    text_h  = bbox[3] - bbox[1]

    banner_h = text_h + BANNER_PADDING_Y * 2
    banner_y = THUMBNAIL_H - banner_h

    draw.rectangle(
        [(0, banner_y), (THUMBNAIL_W, THUMBNAIL_H)],
        fill=BLUE_COLOR
    )

    text_x = (THUMBNAIL_W - text_w) // 2
    text_y = banner_y + BANNER_PADDING_Y
    draw.text((text_x, text_y), station_text,
              font=font_station, fill=WHITE_COLOR)

    # ── Top right red badge (Highlights) ─────────────────────────────────
    badge_text = 'HIGHLIGHTS'
    bbox       = draw.textbbox((0, 0), badge_text, font=font_badge)
    text_w     = bbox[2] - bbox[0]
    text_h     = bbox[3] - bbox[1]
    padding    = 20

    badge_w = text_w + padding * 2
    badge_h = text_h + padding
    badge_x = THUMBNAIL_W - badge_w - 10
    badge_y = 10

    draw.rectangle(
        [(badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h)],
        fill=RED_COLOR
    )
    draw.text(
        (badge_x + padding, badge_y + padding // 2),
        badge_text,
        font=font_badge,
        fill=WHITE_COLOR
    )

    img.save(str(output_path), quality=95)
    print(f'  Saved: {output_path.name}')


# ── Main entry point ──────────────────────────────────────────────────────

def generate_thumbnails(frames_to_process: list,
                        embedding_matrix: np.ndarray,
                        title: str,
                        project_dir: Path,
                        clip_model=None,
                        clip_preprocess=None,
                        device: str = 'cpu') -> tuple:

    thumbs_dir = project_dir / 'thumbnails'
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # ── Extract and confirm station names ─────────────────────────────────
    origin, destination = extract_stations(title)
    origin, destination = confirm_stations(origin, destination)
    print(f'  Using: {origin} → {destination}')

    # ── Select frames using CLIP scenic scoring ───────────────────────────
    avg_frame, div_frame = select_thumbnail_frames(
        frames_to_process, embedding_matrix,
        clip_model, clip_preprocess, device
    )

    # ── Compose thumbnails ────────────────────────────────────────────────
    thumb_a = thumbs_dir / 'thumbnail_A.jpg'
    thumb_b = thumbs_dir / 'thumbnail_B.jpg'

    _compose_thumbnail(avg_frame['path'], origin, destination, thumb_a)
    _compose_thumbnail(div_frame['path'], origin, destination, thumb_b)

    return thumb_a, thumb_b, origin, destination

# ── Standalone mode ───────────────────────────────────────────────────────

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
    args = parser.parse_args()

    project_dir = Path(args.project)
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

    # embedding_matrix = np.load(str(emb_path))

    embedding_matrix = np.load(str(emb_path))
    print(f'Loaded {len(frames)} frames and embeddings {embedding_matrix.shape}')

    # Restore embeddings into frame records
    for i, rec in enumerate(frames):
        rec['embedding'] = embedding_matrix[i]

    print(f'Loaded {len(frames)} frames and embeddings {embedding_matrix.shape}')

    # Generate thumbnails
    thumb_a, thumb_b = generate_thumbnails(
        frames, embedding_matrix, args.title, project_dir,
        clip_model=clip_model,
        clip_preprocess=clip_preprocess,
        device=device
    )
    print(f'\nDone!')
    print(f'  Thumbnail A: {thumb_a}')
    print(f'  Thumbnail B: {thumb_b}')