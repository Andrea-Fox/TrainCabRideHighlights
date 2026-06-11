# aesthetic.py
#
# LAION improved-aesthetic-predictor integration.
# Uses CLIP ViT-L/14 embeddings (768-dim) fed into a small MLP trained
# on SAC + Logos + AVA1 datasets to predict aesthetic quality (1–10 scale).
# Reference: https://github.com/christophschuhmann/improved-aesthetic-predictor

import urllib.request
import clip
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from pathlib import Path


_WEIGHTS_URL = (
    'https://github.com/christophschuhmann/improved-aesthetic-predictor'
    '/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth'
)
_WEIGHTS_CACHE = Path.home() / '.cache' / 'aesthetic_predictor' / 'sac+logos+ava1-l14-linearMSE.pth'


# ── MLP architecture (must match LAION checkpoint exactly) ───────────────

class _AestheticMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ── Load predictor ────────────────────────────────────────────────────────

def load_aesthetic_predictor(device: str) -> tuple:
    """
    Load CLIP ViT-L/14 and the LAION aesthetic MLP weights.
    Weights are downloaded from GitHub on first use (~17 MB) and cached locally.
    Returns (clip_model, clip_preprocess, mlp).
    """
    print('  Loading CLIP ViT-L/14 for aesthetic scoring...')
    clip_model, clip_preprocess = clip.load('ViT-L/14', device=device)
    clip_model.eval()

    print('  Loading LAION aesthetic predictor weights...')
    if not _WEIGHTS_CACHE.exists():
        _WEIGHTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        print('  Downloading weights from GitHub (~17 MB)...')
        urllib.request.urlretrieve(_WEIGHTS_URL, _WEIGHTS_CACHE)
    weights_path = _WEIGHTS_CACHE

    mlp = _AestheticMLP()
    state = torch.load(weights_path, map_location=device, weights_only=True)
    mlp.load_state_dict(state)
    mlp.to(device)
    mlp.eval()

    print('  Aesthetic predictor ready.')
    return clip_model, clip_preprocess, mlp


# ── Score frames ──────────────────────────────────────────────────────────

def compute_aesthetic_scores(frames: list, clip_model, clip_preprocess,
                              mlp, device: str,
                              batch_size: int = 32,
                              cache_path=None) -> list:
    """
    Score each frame with the LAION aesthetic MLP.

    Raw MLP output is on an approximate 1–10 scale. Scores are normalised
    to [0, 1] relative to the current video so they are comparable with
    global_score and local_score in the combined ranking.

    Results stored as rec['aesthetic_score'] on each frame record.
    A cache file (cache_path .npy) is used on re-runs to avoid recomputing.
    """
    if cache_path is not None and Path(cache_path).exists():
        scores = np.load(str(cache_path))
        for rec, s in zip(frames, scores):
            rec['aesthetic_score'] = float(s)
        print(f'  Loaded {len(scores)} aesthetic scores from cache.')
        return frames

    raw_scores = []

    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]
        images = torch.stack([
            clip_preprocess(Image.open(r['path']).convert('RGB'))
            for r in batch
        ]).to(device)

        with torch.no_grad():
            emb = clip_model.encode_image(images).float()
            emb /= emb.norm(dim=-1, keepdim=True)
            batch_scores = mlp(emb).squeeze(1).cpu().numpy()

        raw_scores.extend(batch_scores.tolist())

        if (i // batch_size) % 5 == 0:
            n_done = min(i + batch_size, len(frames))
            print(f'  Aesthetic scored {n_done}/{len(frames)} frames...')

    raw = np.array(raw_scores)

    # Normalise to [0, 1] relative to this video so the score is
    # on the same scale as global_score and local_score.
    norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

    for rec, s in zip(frames, norm.tolist()):
        rec['aesthetic_score'] = float(s)

    if cache_path is not None:
        np.save(str(cache_path), norm)
        print('  Aesthetic scores cached.')

    mean_raw = float(raw.mean())
    print(f'  Aesthetic scoring done. Mean raw score: {mean_raw:.2f}/10')
    return frames
