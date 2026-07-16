"""Frames -> CLIP embeddings, cached to data/cache/{id}.npy. The only slow step."""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CACHE_DIR = Path(__file__).parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_model = None
_preprocess = None
_tokenizer = None


def _load():
    global _model, _preprocess, _tokenizer
    if _model is None:
        import open_clip
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        _model.eval()
        _tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return _model, _preprocess, _tokenizer


@torch.no_grad()
def embed_images(images: list[Image.Image]) -> np.ndarray:
    """List of PIL images -> (N,512) L2-normalized embeddings."""
    model, preprocess, _ = _load()
    batch = torch.stack([preprocess(im.convert("RGB")) for im in images])
    feats = model.encode_image(batch)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.numpy().astype(np.float32)


@torch.no_grad()
def embed_texts(prompts: list[str]) -> np.ndarray:
    model, _, tokenizer = _load()
    feats = model.encode_text(tokenizer(prompts))
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.numpy().astype(np.float32)


def embed_item(item_id: str, frame_paths: list[str]) -> np.ndarray:
    """Embed all frames for one item, cached by id. Never re-embeds."""
    cache = CACHE_DIR / f"{item_id}.npy"
    if cache.exists():
        feats = np.load(cache)
        if len(feats) == len(frame_paths):
            return feats
        # frame set changed since caching (e.g. thumbnail -> full video): re-embed
    images = [Image.open(p) for p in frame_paths]
    feats = embed_images(images)
    np.save(cache, feats)
    return feats
