# Latest results — what we are using

**12. 11. 2026 · one-page summary.** Full evidence and definitions: [`REPORT.md`](../REPORT.md).
Ops facts: [`STATUS.md`](../STATUS.md).

## What we are using

**A 5-fold-averaged MIL (multiple-instance learning) classifier for the Nottingham grade.**

| | |
|---|---|
| **Task** | 4 classes: **N** (no tumour epithelium) / **G1** / **G2** / **G3** on whole slides |
| **Input** | per-tile Virchow2 embeddings (one parquet per slide), whole bags — no tile cap |
| **Architecture** | attention pooling (not mean pooling), head dropout **0.2** |
| **Training** | plain cross-entropy, 5-fold cross-validation, patience 5 |
| **Inference** | average of the **5 fold models'** softmax probabilities — no seed choice, no decision rule (λ = 0) |
| **Frozen artifact** | `/mnt/projects/breast_cancer/brc_grading/artifacts/foldavg-20261111-1718/` (five `best.ckpt` + `manifest.json`) |
| **Also from these weights** | the xOpat attention overlays and the pathologist report — same model, same numbers |

## Latest results — shipped artifact, 266-slide test split (zero test-set choices)

| balanced accuracy | AUROC | raw accuracy | quadratic κ | undercalls |
|---|---|---|---|---|
| **0.7449** | **0.9528** | **0.8534** | **0.928** | 25 / 266 (9.4 %) |

Recall per class (from the actual per-slide predictions of the shipped ensemble):

| | N | G1 | G2 | G3 |
|---|---|---|---|---|
| recall | **0.99** (130/131) | **0.50** (7/14) | **0.74** (43/58) | **0.75** (47/63) |

- **Raw accuracy 85.3 % is inflated** by the 131 tumour-free slides (99 % correct).
  On the 135 tumour-bearing slides the grade is right in **72 %**.
- G1 has only 14 test slides — one slide moves its recall 7 points, so G1 ≈ 50 % is
  a small-sample number, not necessarily a wall.
- In plain language: nearly always separates tumour-free from tumour (98 %+),
  ranking is strong (AUROC 0.95), naming the exact grade — especially G1 — is the weak part.

## Expert review of the worst errors (pathologist, 14 Nov 2026)

The pathologist reviewed the 8 largest grade-jump "errors" (notes preserved in
[`zprava_pro_patologa_komentare.md`](zprava_pro_patologa_komentare.md)):

| verdict | slides |
|---|---|
| **model was right — label is wrong** | 3 (`2021_01085-02-N` is DCIS, not N; `2021_02976-08-T1` is the G3 tumour of a 3-tumour breast, labelled G1; `2024_01350-1-T` "G1 is correct") |
| defensible — label semantics / mismatch | 3 (`2021_00353-21-T2` mucinous ca should be G2 not G3; `2021_06916-02-T` model followed the predominant G3 DCIS, label tracks the minor invasive G1; `2020_00168-02-T` score 7 = G2) |
| genuine borderline | 1 (`2024_00279-2-T`) |
| **real model error** | **1** (`2024_05767-2-T`, mitosis-driven G3, 3+2+3) |

**Implication: the headline numbers are a lower bound.** The worst-error bucket is dominated by
single-reader label noise, not model failure — the model even *found* a DCIS that the N label ignores
(focused attention, 173/6 316 tiles, called G3). Known label defects to fix in a v2 cohort (never
silently — the test set must not be re-graded only where the model was wrong): multi-tumour grade
assignment, mucinous 8480-vs-8500 codes, DCIS inside class N.

## MammaPrint cross-model check (25 Nov 2026) — the end goal, measured

Our grade model vs the official MammaPrint run on **304 explain slides**, tile-for-tile (grid coverage
1.000). Details: [`../mammaprint_agreement_summary.md`](../mammaprint_agreement_summary.md),
[`REPORT.md` §15](../REPORT.md).

| question | answer |
|---|---|
| do both models look at the same tiles? | **no** — ρ **+0.02** against his leave-one-out risk drivers (52 % positive = coin flip) |
| do both prefer tumour over background? | **yes** — ρ **+0.62** against his raw attention, 96 % of slides |
| do the verdicts track? | **yes** — his index vs our P(G3): **−0.72** predicted, **−0.53** measured (high genomic risk → we call G3 more often: 48 % vs 13 %) |

**Plain language: both systems look at the tumour, but which part of it makes the genome risky is invisible
to our grade attention.** The two models measure different properties of the same stain — which is also an
independent check on the grader, since nothing genomic ever touched it. Caveat: the sign readings assume
his target is the raw index (low = high risk); awaiting confirmation from the ML owner.

## What we rejected recently (why the numbers above did not move)

| experiment | result | verdict |
|---|---|---|
| prior rule λ ≈ 0.9 | +5.0 balanced accuracy, but **significantly worse per slide** (McNemar p = 0.0135), ~15 new undercalls per one removed | rejected — ship λ = 0 |
| bag cap 1024 / 4096 (newest MLflow runs, e.g. `kf1_tf4096` κ 0.912) | whole bags win: −1.6 (p = 0.062) / **−3.0 (p = 0.0008)** | rejected — whole bags stay |
| ordinal cross-entropy, class-weighted CE, learned boundary, mean pooling | no gain / worse (REPORT.md §6–§8, full tables) | rejected |

## Where to look

- **MLflow**: experiment **82 „BRC Grading"** (`mlflow-s3.rationai-mlflow`) — graded runs carry
  `test/kappa`; the report pages are runs named `MIL overlay report …` (newest: `c9c975a3`).
- **REPORT.md** — every metric's definition, noise floor (±2.6 points on the test split), and the
  graveyard of rejected arms.

> Note: `REPORT.md` §4 prints recalls `0.98 / 0.55 / 0.69 / 0.83` in the shipped row — that column is
> stale (it does not average to the stated balanced accuracy 0.7449). The table above is recomputed
> from the shipped ensemble's per-slide predictions and matches the confusion matrix the pathologist
> report was built from.
