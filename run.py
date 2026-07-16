"""CLI: python run.py --stage {ingest,sanity,predict,eval,ablate}"""
import argparse
import json
from pathlib import Path

import numpy as np

import encode
import ingest
import pool
import model
from sanity import run_sanity, _write

ROOT = Path(__file__).parent

# brand = source channel: official brand YouTube channels, /videos tab
CHANNELS = {
    "nike": "https://www.youtube.com/@nike/videos",
    "apple": "https://www.youtube.com/@Apple/videos",
    "google": "https://www.youtube.com/@Google/videos",
    "samsung": "https://www.youtube.com/@Samsung/videos",
    "playstation": "https://www.youtube.com/@PlayStation/videos",
    "gopro": "https://www.youtube.com/@GoPro/videos",
    "redbull": "https://www.youtube.com/@redbull/videos",
    "audi": "https://www.youtube.com/@Audi/videos",
    "adidas": "https://www.youtube.com/@Adidas/videos",
    "oldspice": "https://www.youtube.com/@OldSpice/videos",
}


def load_ads():
    if not ingest.LABELS_CSV.exists():
        raise SystemExit("No corpus yet: run `python run.py --stage ingest` first")
    ads = ingest.load_labels()
    if not ads:
        raise SystemExit("labels.csv exists but no frames found on disk")
    return ads


def pooled_matrix(ads, pool_name="mean"):
    fn = pool.POOLS[pool_name]
    return np.stack([fn(encode.embed_item(a.id, a.frame_paths)) for a in ads])


def stage_ingest(args):
    ads = ingest.build_corpus(CHANNELS, per_channel=args.per_channel,
                              thumbnail_only=args.thumbnails, limit=args.limit)
    print(f"corpus: {len(ads)} ads, {len(set(a.brand for a in ads))} brands")


def stage_sanity(args):
    ads = load_ads()
    out = run_sanity(ads)
    print(json.dumps(out, indent=2))
    if not out["pass"]:
        raise SystemExit("SANITY FAILED — pipeline is broken, fix before proceeding")


def stage_eval(args, pool_name="mean", write=True):
    ads = load_ads()
    labeled = [a for a in ads if a.views > 0 and a.likes >= 0]
    print(f"{len(labeled)}/{len(ads)} ads have view counts and visible likes")
    X = pooled_matrix(labeled, pool_name)
    y = np.array([a.y for a in labeled])
    y = np.log1p(y * 1000)  # like/view is heavy-tailed; log-compress
    groups = [a.brand for a in labeled]

    kf, kf_pred = model.eval_kfold(X, y)
    lobo, lobo_pred = model.eval_lobo(X, y, groups)
    out = {"target": "log1p(1000*likes/views)", "pool": pool_name,
           "n": len(labeled), "n_brands": len(set(groups)),
           "kfold": kf, "lobo": lobo}
    if write:
        _write("engagement", out)
        plot(y, kf_pred, lobo_pred, kf, lobo)
    print(json.dumps(out, indent=2))
    return out


def stage_ablate(args):
    table = {p: stage_eval(args, pool_name=p, write=False) for p in pool.POOLS}
    _write("pooling_ablation", {p: {"kfold": t["kfold"], "lobo": t["lobo"]}
                                for p, t in table.items()})
    print(f"{'pool':8} {'kfold r':>8} {'kfold rho':>10} {'lobo r':>8} {'lobo rho':>10}")
    for p, t in table.items():
        print(f"{p:8} {t['kfold']['pearson_r']!s:>8} {t['kfold']['spearman_rho']!s:>10} "
              f"{t['lobo']['pearson_r']!s:>8} {t['lobo']['spearman_rho']!s:>10}")


def plot(y, kf_pred, lobo_pred, kf, lobo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, pred, m, name in [(axes[0], kf_pred, kf, "KFold (leaky)"),
                              (axes[1], lobo_pred, lobo, "Leave-one-brand-out (honest)")]:
        ok = ~np.isnan(pred)
        ax.scatter(y[ok], pred[ok], s=18, alpha=0.7)
        lo, hi = y.min(), y.max()
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, alpha=0.5)
        ax.set_title(f"{name}\nr={m['pearson_r']}  ρ={m['spearman_rho']}")
        ax.set_xlabel("actual log-engagement")
    axes[0].set_ylabel("predicted")
    fig.suptitle("CLIP → ridge encoding model: predicted vs actual engagement")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "encoding_eval.png", dpi=150)
    print("wrote results/encoding_eval.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["ingest", "sanity", "predict", "eval", "ablate"])
    ap.add_argument("--per-channel", type=int, default=15)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--thumbnails", action="store_true",
                    help="T2 only: skip video download, use thumbnails")
    args = ap.parse_args()
    {"ingest": stage_ingest, "sanity": stage_sanity,
     "predict": stage_eval, "eval": stage_eval, "ablate": stage_ablate}[args.stage](args)
