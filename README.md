# adcodec 

> Can a frozen vision model predict how an ad performs from pixels alone?

<p>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/compute-CPU%20only-2EA44F" alt="CPU only">
  <img src="https://img.shields.io/badge/encoder-CLIP%20ViT--B%2F32%20(frozen)-7DD3FC" alt="CLIP ViT-B/32">
  <img src="https://img.shields.io/badge/eval-leave--one--brand--out-F472B6" alt="LOBO eval">
</p>

Engagement prediction from frozen CLIP features does not transfer across brands. 
Random cross-validation says r = +0.38. Leave-one-brand-out says r = −0.43.

| protocol | Pearson r | Spearman ρ | what it measures |
|---|:---:|:---:|---|
| KFold(5), random | +0.38 | +0.27 | channel recognition (leaky) |
| Leave-one-brand-out | **−0.43** | **−0.45** | true generalization (honest) |

**Why the two protocols disagree.** Ads from the same channel are visually
recognizable and share an engagement level. Random KFold puts every brand in both
train and test, so the model scores points by recognizing the channel, not by
reading the creative. Hold each brand out entirely and that shortcut disappears.

**Why the honest number is negative, not just zero.** The corpus contains heavily
promoted videos (Old Spice spots with over 200M views and a few hundred likes,
like/view near 0) concentrated in particular brands. A model trained on the other
brands predicts "content-typical" engagement for the held-out one, and that
prediction inverts the held-out brand's channel economics.

**What it means.** Like/view is dominated by channel and spend effects, not
creative content. At this sample size, a pixels-only model of this target has no
cross-brand validity, and only the honest protocol reveals it. A deployed version
of the KFold model would look good in backtests and mislead on every new client.

<br>

<p align="center">
  <img src="results/encoding_eval.png" alt="Predicted vs actual engagement, leaky KFold on the left, honest LOBO on the right" width="88%">
</p>

## The experiment

```
  yt-dlp ingest      frames, 1 fps      frozen CLIP         pooling          RidgeCV
  147 ads       ───▶  ~2,900 jpgs  ───▶  (N, 512)      ───▶  (512,)     ───▶  KFold vs LOBO
  10 brands           cached once        ViT-B/32, laion2b   mean|early|max   Pearson r, Spearman ρ
```

- **Corpus:** 147 ads from 10 official brand channels, roughly 2,900 frames.
- **Target:** `log1p(1000 · likes/views)`, log-compressed because like/view is heavy-tailed.
- **Readout:** RidgeCV on frozen embeddings. No fine-tuning, no gradient touches the encoder.
- **Cache:** every embedding is written to `.npy` once; every run after the first takes seconds.

Two supporting checks:

1. **Sanity stage, a plumbing smoke test and not a result.** Its target (face
   present or not) is labeled by CLIP zero-shot on the same embeddings the readout
   is fit on, so it is trivially separable by construction. r = 0.92 / acc = 1.00
   was guaranteed before running it. It proves only that ingest, encode, pool,
   fit, and predict are wired correctly.
2. **Pooling ablation** (mean / early-weighted / max) shifts nothing meaningfully:
   KFold r 0.38 / 0.32 / 0.34, LOBO r −0.43 / −0.40 / −0.39. Full numbers in
   [`results/metrics.json`](results/metrics.json).

<br>

## Limitations, stated up front

| limitation | consequence |
|---|---|
| n ≈ 150, ~10 brands | LOBO has ~10 folds and wide error bars; the result is directional, the method is the deliverable |
| Target is like/view | a proxy confounded by channel size, spend, recency; engagement is not neural response and not purchase intent |
| No noise ceiling | without repeat measurements, achievable r is unbounded; "bad model" and "noisy target" are indistinguishable. The most important gap |
| Mean pooling | discards temporal structure, the exact thing a second-by-second product is about |
| Frames only | no audio |

<br>

## Quickstart

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python run.py --stage ingest    # download ~150 ads across ~10 brand channels
.venv/bin/python run.py --stage sanity    # smoke test: pipeline wiring (trivial by construction)
.venv/bin/python run.py --stage eval      # KFold + leave-one-brand-out, writes results/
.venv/bin/python run.py --stage ablate    # pooling ablation: mean | early | max
```

Ingest degrades instead of failing: video frames at 1 fps (T1), then thumbnail
only (T2), then local static images (T3). Downstream code cannot tell which tier
produced an item.

### API

```bash
uvicorn api:app --port 8000
```

`POST /encode` with an image returns:

```json
{
  "embedding": [512 floats],
  "has_face": true,
  "predicted_engagement": 2.08,
  "caveat": "predicted_engagement is not validated out-of-brand (LOBO r < 0); demo only"
}
```

The caveat ships in every response on purpose. The eval says the prediction does
not transfer across brands, so the endpoint says it too.

<br>

## Design decisions

| decision | reason |
|---|---|
| Ridge, not XGBoost | p ≫ n (d = 512, n ≈ 150); a linear readout on frozen features is the encoding-model paradigm |
| Frozen CLIP, no fine-tuning | 150 samples would collapse the representation |
| Pearson r + Spearman ρ, never "accuracy" | ρ because ranking is what an agency actually needs |
| LOBO by brand as the headline eval | random KFold is shown only as the leaky contrast |
| CPU + `.npy` cache | embedding is the only slow step and it runs once |

<br>

## Repo map

| file | role |
|---|---|
| `run.py` | CLI entrypoint (`--stage ingest\|sanity\|eval\|ablate`), holds brand URLs, orchestrates the pipeline, writes the plot |
| `ingest.py` | Downloads ads via yt-dlp with tiered fallback, samples frames, persists `labels.csv` |
| `encode.py` | Loads frozen CLIP ViT-B/32, embeds frames to (N, 512), caches to `.npy` |
| `pool.py` | Three strategies to collapse (N, 512) into (512,): mean, early-weighted, max |
| `model.py` | RidgeCV readout plus both eval protocols with Pearson/Spearman metrics |
| `sanity.py` | Plumbing smoke test, trivial by construction; catches wiring bugs early |
| `warm_cache.py` | Embeds completed frame dirs while ingest is still downloading |
| `api.py` | Small FastAPI app: `POST /encode` |
| `data/labels.csv` | Persisted `id, brand, views, likes, n_frames`; ingest runs once |
| `data/frames/{id}/` | Sampled JPEG frames per ad (1 fps, max 30, or a single thumbnail) |
| `data/cache/{id}.npy` | The load-bearing cache: one (N, 512) CLIP embedding matrix per ad |
| `results/metrics.json` | All numbers: sanity, engagement, pooling ablation |
| `results/encoding_eval.png` | Two-panel predicted-vs-actual scatter |

Load path: `run.py` → `ingest.py` (once) → `encode.py` + `pool.py` (cached) → `model.py` → `results/`.

<br>

## Two questions for anyone with real data

1. What is the noise ceiling on your ground truth? Without repeat measures, is
   r = 0.6 a mediocre model or a near-ceiling one on a noisy target?
2. Is your readout linear on frozen features, or do you fine-tune the encoder?
   In other words, is the interesting work upstream in the representation, or in
   the readout?
