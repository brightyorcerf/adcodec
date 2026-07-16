"""Stage 1 sanity: plumbing smoke test, NOT a result. The target (face present
/ not) is CLIP-zero-shot-labeled on the same embeddings the readout is fit on,
so it is trivially separable by construction — high r/acc is guaranteed and
proves only that ingest -> encode -> pool -> fit -> predict is wired correctly.
Expected r > 0.7 / acc > 0.8, else the pipeline is broken."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split

import encode
import pool
from model import ALPHAS

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

FACE_PROMPTS = ["a close-up of a human face", "a product with no people"]


def face_scores(X_pooled: np.ndarray) -> np.ndarray:
    """Continuous face score: cos(face prompt) - cos(no-people prompt)."""
    T = encode.embed_texts(FACE_PROMPTS)
    return X_pooled @ T[0] - X_pooled @ T[1]


def run_sanity(ads) -> dict:
    X = np.stack([pool.mean(encode.embed_item(a.id, a.frame_paths)) for a in ads])
    score = face_scores(X)
    label = (score > 0).astype(float)

    Xtr, Xte, ytr, yte, str_, ste = train_test_split(
        X, score, label, test_size=0.4, random_state=0)
    m = RidgeCV(alphas=ALPHAS).fit(Xtr, ytr)
    pred = m.predict(Xte)
    r, _ = pearsonr(yte, pred)
    acc = float(((pred > 0).astype(float) == ste).mean())

    out = {"n": len(ads), "n_test": len(yte),
           "pearson_r": round(float(r), 4), "accuracy": round(acc, 4),
           "pass": bool(r > 0.7 or acc > 0.8)}
    _write("sanity", out)
    return out


def _write(key, value):
    p = RESULTS / "metrics.json"
    metrics = json.loads(p.read_text()) if p.exists() else {}
    metrics[key] = value
    p.write_text(json.dumps(metrics, indent=2))
