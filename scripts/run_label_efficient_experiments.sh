#!/usr/bin/env bash
# Submit 3 label-efficient method experiments for the grading model.
# All use the proven-safe memory shape (cache_mb 768/512/512, 4 workers, 32Gi).
#
# Experiments:
#   1. focal: Focal loss (gamma=2), class_balanced sampling
#   2. focal_weighted: Focal loss (gamma=2) + inverse-frequency class weights
#   3. aggressive_sampling: Standard CE + more aggressive class weights (squared inverse)
#
# Baseline for comparison: lc-100 run (cross_entropy, class_balanced=true)
#   balanced acc 0.7424, AUROC 0.9430, F1 0.7402, κ 0.9100

set -euo pipefail

NS="rationai-jobs-ns"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

cd "$REPO_DIR"

# Common settings
export TRAIN_MEMORY="32Gi"
export TRAIN_CPU="8"
export TRAIN_GPU="A40"

# Memory-safe overrides (proven shape from lc-50/lc-100)
MEMORY_OVERRIDES="datamodule.num_workers=4 datamodule.train.cache_mb=768 datamodule.val.cache_mb=512 datamodule.test.cache_mb=512"

echo "=== Submitting label-efficient method experiments ==="
echo "Repo: $REPO_DIR"
echo "Namespace: $NS"
echo

# Experiment 1: Focal loss (gamma=2)
echo "[1/3] Submitting focal loss experiment..."
TRAIN_OVERRIDES="$MEMORY_OVERRIDES ml/loss=focal" \
TRAIN_JOB_NAME="brc-grading-train-mil-attention-focal-jiri-buchta" \
python scripts/run_train.py

sleep 5

# Experiment 2: Weighted focal loss (gamma=2 + class weights)
echo "[2/3] Submitting weighted focal loss experiment..."
TRAIN_OVERRIDES="$MEMORY_OVERRIDES ml/loss=focal_weighted" \
TRAIN_JOB_NAME="brc-grading-train-mil-attention-focal-weighted-jiri-buchta" \
python scripts/run_train.py

sleep 5

# Experiment 3: Aggressive class-weighted sampling
# Current class_balanced uses inverse frequency: weight = 1/count
# More aggressive: weight = (1/count)^0.5 (sqrt, so G1 gets ~2.5x more weight instead of ~4x)
# Actually, let's try the opposite: MORE aggressive means higher weight for rare classes
# Current: 1/count -> G1 gets weight 1/68 ≈ 0.0147
# More aggressive: (1/count)^1.5 -> G1 gets weight (1/68)^1.5 ≈ 0.0018 (even smaller, so higher effective weight)
# Wait, that's backwards. Let me think...
#
# WeightedRandomSampler: samples are drawn proportional to their weights.
# Current: weight = 1/count[grade], so G1 (count=68) gets weight 1/68 ≈ 0.0147
# G0 (count=593) gets weight 1/593 ≈ 0.0017
# So G1 is already sampled ~8.7x more often than G0.
#
# "More aggressive" could mean:
#   a) Even higher weight for G1 (e.g., weight = 1/count^0.5, so G1 gets ~0.12 vs G0 ~0.04)
#   b) Use weighted_cross_entropy loss instead of just sampling
#
# Let's try option (b): use weighted_cross_entropy loss (already has class weights [0.28, 2.48, 0.66, 0.58])
# This is different from the sampler weights — it's loss-level weighting.
echo "[3/3] Submitting aggressive sampling experiment (weighted CE loss)..."
TRAIN_OVERRIDES="$MEMORY_OVERRIDES ml/loss=weighted_cross_entropy" \
TRAIN_JOB_NAME="brc-grading-train-mil-attention-weighted-ce-jiri-buchta" \
python scripts/run_train.py

echo
echo "=== All 3 experiments submitted ==="
echo "Monitor with: kubectl get jobs -n $NS -l job-name~'brc-grading-train-mil-attention-(focal|weighted-ce)'"
echo
echo "Expected completion: ~1.5-2 hours (based on lc-100 timing)"
