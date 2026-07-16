"""POST /encode: image -> {embedding, has_face, predicted_engagement}.
Run: uvicorn api:app --port 8000"""
import io

import numpy as np
from fastapi import FastAPI, UploadFile
from PIL import Image

import encode
import ingest
import model
import run as runmod
from sanity import face_scores

app = FastAPI(title="adcodec")

_readout = None


def readout():
    global _readout
    if _readout is None:
        ads = [a for a in ingest.load_labels() if a.views > 0]
        X = runmod.pooled_matrix(ads)
        y = np.log1p(np.array([a.y for a in ads]) * 1000)
        _readout = model.fit_full(X, y)
    return _readout


@app.post("/encode")
async def encode_image(file: UploadFile):
    img = Image.open(io.BytesIO(await file.read()))
    emb = encode.embed_images([img])  # (1,512)
    return {
        "embedding": emb[0].tolist(),
        "has_face": bool(face_scores(emb)[0] > 0),
        "predicted_engagement": float(readout().predict(emb)[0]),
    }
