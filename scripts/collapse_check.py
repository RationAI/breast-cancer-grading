"""Collapse check: score the 50 unseen MMCI carcinoma slides with the frozen artifact.

REPORT.md §11: "if a fifth of genuinely unseen tumours read as tumour-free, that
changes what we ship". Scores all 100 `Breast MMCI Full Test` slides (50 carcinoma /
50 not, per slides.parquet) with the 5 frozen fold weights and compares 1 - p(N)
and the grade spread between carcinoma and non-carcinoma slides, split by whether
the slide was already in our training labels.

CPU only: MLP over precomputed embeddings, no encoder (same argument as
scripts/attention_masks.py).

    python scripts/collapse_check.py            # run inside a job pod
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.attention_masks import GRADES, load_models, score_bag  # noqa: E402,F401

BASE = Path("/mnt/projects/breast_cancer/brc_grading")
ARTIFACT = BASE / "artifacts" / "foldavg-20261111-1718"
BAGS = Path(
    "/mnt/projects/breast_cancer/bc/tile_embeddings/virchow2/Breast MMCI Full Test"
)
SLIDES = Path(
    "/mnt/projects/breast_cancer/bc/tiling_parquets_sharded/"
    "Breast MMCI Full Test/PGP/slides/slides.parquet"
)


def _slide_name(path: str) -> str:
    # MammaPrint slides are flat (…/mammaprint/P2023_03063.mrxs) — the slide name is
    # the file stem; bioptic_tree slides are …/<case>/<slide>/<slide>.mrxs — the parent.
    return Path(path).stem if "mammaprint" in path else Path(path).parent.name
OUT = BASE / "reports" / "collapse_check"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_models(sorted(str(p) for p in (ARTIFACT / "weights").glob("*.ckpt")))

    meta = pd.read_parquet(SLIDES)
    meta["slide"] = meta["path"].map(_slide_name)
    car = dict(zip(meta["slide"], meta["carcinoma"]))

    labels = pd.read_csv(BASE / "labels.csv")
    seen = set(labels["slide_id"])  # slides already inside the 1735-slide cohort

    rows = []
    for pt in sorted(BAGS.glob("*.pt")):
        slide = pt.stem
        obj = torch.load(pt, map_location="cpu", weights_only=False)
        # the bc project's bags: dict with an embedding tensor, or a bare tensor
        feats = obj["embedding"] if isinstance(obj, dict) else obj
        if isinstance(feats, dict):
            feats = feats.get("embedding", feats.get("features"))
        feats = np.asarray(feats, dtype=np.float32)
        probs, _ = score_bag(models, feats)
        rows.append(
            {
                "slide": slide,
                "carcinoma": bool(car.get(slide, False)),
                "in_training_cohort": slide in seen,
                "n_tiles": len(feats),
                "p_N": round(float(probs[0]), 4),
                "pred": int(probs.argmax()),
                "probs": [round(float(v), 4) for v in probs],
            }
        )
        print(f"[collapse] {slide} p_N={probs[0]:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "collapse_check.csv", index=False)

    def block(name: str, sub: pd.DataFrame) -> None:
        if sub.empty:
            print(f"{name}: (empty)")
            return
        one_minus_N = 1 - sub["p_N"]
        print(
            f"{name}: n={len(sub)} | 1-p(N) median={one_minus_N.median():.3f} "
            f"p10={one_minus_N.quantile(0.1):.3f} | p(N)>0.5: {(sub['p_N'] > 0.5).sum()} "
            f"| pred dist={sub['pred'].value_counts().sort_index().to_dict()}",
            flush=True,
        )

    print("\n=== summary ===", flush=True)
    block("carcinoma, unseen", df[df.carcinoma & ~df.in_training_cohort])
    block("carcinoma, in cohort", df[df.carcinoma & df.in_training_cohort])
    block("non-carcinoma", df[~df.carcinoma])
    block("all", df)

    with (OUT / "summary.json").open("w") as fh:
        json.dump(
            {
                "n": len(df),
                "carcinoma_unseen": int((df.carcinoma & ~df.in_training_cohort).sum()),
                "carcinoma_unseen_pN_gt_half": int(
                    (df.carcinoma & ~df.in_training_cohort & (df.p_N > 0.5)).sum()
                ),
            },
            fh,
            indent=2,
        )
    print(f"\nwrote {OUT/'collapse_check.csv'}", flush=True)


if __name__ == "__main__":
    main()