# embedder.py
import clip
import torch
import numpy as np
from PIL import Image


def load_clip(cfg: dict, device: str) -> tuple:
    """
    Load CLIP model and preprocessor.
    Returns (model, preprocess).
    """
    model_name = cfg['embeddings']['model']
    print(f'  Loading CLIP ({model_name}) on {device}...')
    model, preprocess = clip.load(model_name, device=device)
    model.eval()
    print(f'  CLIP loaded.')
    return model, preprocess


def compute_embeddings(frames: list, cfg: dict, clip_model, clip_preprocess,
                       device: str) -> tuple:
    """
    Compute CLIP image embeddings for all frames in batches.
    Stores embedding in each frame record in-place.
    Returns (frames, embedding_matrix).
    """
    batch_size = cfg['embeddings']['batch_size']
    all_embeddings = []

    for i in range(0, len(frames), batch_size):
        batch  = frames[i:i + batch_size]
        images = torch.stack([
            clip_preprocess(Image.open(r['path']).convert('RGB'))
            for r in batch
        ]).to(device)

        with torch.no_grad():
            emb = clip_model.encode_image(images)
            emb /= emb.norm(dim=-1, keepdim=True)
            emb = emb.cpu().numpy()

        for rec, e in zip(batch, emb):
            rec['embedding'] = e

        all_embeddings.append(emb)

        if (i // batch_size) % 5 == 0:
            print(f'  Embedded {min(i + batch_size, len(frames))}/{len(frames)} frames...')

    embedding_matrix = np.vstack(all_embeddings)
    print(f'  Embedding matrix shape: {embedding_matrix.shape}')
    return frames, embedding_matrix