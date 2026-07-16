# adcodec — an encoding model for ad creative

A comp-neuro–style encoding model on ad creative: frozen CLIP (ViT-B/32, laion2b) features
→ ridge readout → predicted engagement (like/view), evaluated honestly with
leave-one-brand-out CV. CPU-only, zero paid APIs, embeddings cached so every
iteration after the first is seconds.

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run.py --stage ingest      # yt-dlp: ~150 ads across ~10 brand channels
.venv/bin/python run.py --stage sanity      # de-risk: prove the pipeline on a CLIP-predictable target
.venv/bin/python run.py --stage eval        # KFold + leave-one-brand-out → results/
.venv/bin/python run.py --stage ablate      # pooling ablation: mean | early | max
uvicorn api:app --port 8000                 # POST /encode an image → {embedding, has_face, predicted_engagement}
```

Ingest degrades, never fails: video frames at 1 fps (T1) → thumbnail only (T2) →
local static images (T3). Downstream code can't tell which tier produced an item.

## Result (n=147 ads, 10 brands, ~2,900 frames)

**Sanity** (face present / not, CLIP-zero-shot-labeled, held-out ridge readout):
**r = 0.92, accuracy = 1.00** — the encoding pipeline is sound.

**Engagement** (target: `log1p(1000·likes/views)`, mean pooling):

| protocol | Pearson r | Spearman ρ |
|---|---|---|
| KFold(5), random (leaky) | **0.38** | 0.27 |
| Leave-one-brand-out (honest) | **−0.43** | −0.45 |

The gap between the two rows *is* the finding (`results/encoding_eval.png`):
under random CV the readout looks mildly predictive, but that signal is brand
identity leaking through pixels — ads from the same channel are visually
recognizable and share an engagement level. Held out by brand, the correlation
turns *negative*: the corpus contains heavily promoted videos (e.g. Old Spice
spots with >200M views and a few hundred likes, like/view ≈ 0) concentrated in
particular brands, so predicting "content-typical" engagement for a held-out
brand is anti-correlated with its channel economics. Conclusion: **like/view is
dominated by channel/spend effects, not creative content** — at this n, a
pixels-only encoding model of this target does not transfer across brands.
That is the honest, directional answer random KFold would have hidden.

Pooling ablation (mean / early-weighted / max) shifts nothing meaningfully:
KFold r 0.38 / 0.32 / 0.34; LOBO r −0.43 / −0.40 / −0.39. Full numbers in
`results/metrics.json`.

## Known weaknesses (lead with them)

- n≈150, ~10 brands → LOBO has ~10 folds, wide error bars. The result is **directional**; the method is the deliverable.
- Target is like/view — a proxy confounded by channel size, spend, recency. Engagement ≠ neural response ≠ purchase intent.
- **No noise ceiling:** without repeat measurements I can't bound achievable r, so a low r is uninterpretable — "bad model" vs "noisy target" are indistinguishable. Most important gap.
- Mean pooling discards temporal structure — the exact thing a second-by-second product is about.
- Frames only, no audio.

## Two questions

1. What's the noise ceiling on your ground truth? Without repeat measures, is r=0.6 a mediocre model or a near-ceiling one on a noisy target?
2. Is your readout linear on frozen features, or do you fine-tune the encoder? i.e. is the interesting work upstream in the representation, or in the readout?

## Decisions (deliberate, not defaults)

- **Ridge, not XGBoost** — p≫n (d=512, n≈150); a linear readout on frozen features *is* the encoding-model paradigm.
- **Frozen CLIP, no fine-tuning** — 150 samples would collapse the representation.
- **Pearson r + Spearman ρ**, never "accuracy", for the engagement target. ρ because ranking is what an agency actually needs.
- **LOBO by brand is the headline eval**; random KFold is shown only as the leaky contrast.
- **CPU + `.npy` cache** — embedding is the only slow step and it runs once.

## File structure

| file | role |
|---|---|
| `ingest.py` | Downloads ads via yt-dlp (video→thumbnail→local fallback), samples frames, persists labels.csv |
| `encode.py` | Loads frozen CLIP ViT-B/32, embeds frames to (N,512), caches to `.npy` so never re-embeds |
| `pool.py` | Three strategies to collapse (N,512)→(512,): mean, early-weighted, max |
| `model.py` | RidgeCV readout + two eval protocols (random KFold and leave-one-brand-out) with Pearson/Spearman metrics |
| `sanity.py` | Stage-1 de-risk: labels faces via CLIP zero-shot, proves pipeline works (r=0.92) before trusting engagement |
| `run.py` | CLI entrypoint (--stage ingest\|sanity\|eval\|ablate), holds brand URLs, orchestrates pipeline, writes plot |
| `warm_cache.py` | Helper that embeds completed frame dirs while ingest downloads, overlapping the slow CLIP step |
| `api.py` | ~30-line FastAPI: POST /encode → {embedding, has_face, predicted_engagement} |
| `data/labels.csv` | Persisted id, brand, views, likes, n_frames — ingest runs once |
| `data/frames/{id}/` | Sampled JPEG frames per ad (1 fps, ≤30, or single thumbnail) |
| `data/cache/{id}.npy` | The load-bearing cache: one (N,512) CLIP embedding matrix per ad |
| `results/metrics.json` | All numbers: sanity, engagement (KFold+LOBO), pooling ablation |
| `results/encoding_eval.png` | Two-panel predicted-vs-actual scatter (leaky KFold \| honest LOBO) |

Load path: `run.py` → `ingest.py` (once) → `encode.py`+`pool.py` (cached) → `model.py` → `results/`.
