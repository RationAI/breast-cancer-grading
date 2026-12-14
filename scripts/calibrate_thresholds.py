#!/usr/bin/env python3
"""Threshold calibration for the grading model.

Post-processing method: load a trained model, find optimal decision thresholds
on the validation set to maximize minority-class recall, then re-evaluate on test.

This is cheaper than retraining — just run inference and optimize thresholds.

Usage:
    python scripts/calibrate_thresholds.py \
        --checkpoint /path/to/best.ckpt \
        --output calibration_report.json

The script will:
1. Load the model and validation/test data
2. Get softmax probabilities on validation set
3. Grid-search thresholds to maximize balanced accuracy or F1
4. Apply calibrated thresholds to test set
5. Report original vs calibrated metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from ml.data.datamodule import DataModule, mil_collate
from ml.models.module import GradingModule


def load_model(checkpoint_path: str, device: str = "cuda" if torch.cuda.is_available() else "cpu") -> GradingModule:
    """Load a trained GradingModule from checkpoint."""
    # This assumes the checkpoint was saved with hyper_parameters
    # In practice, you'd need to reconstruct the model architecture
    # For now, this is a placeholder — you'd need to load the actual config
    raise NotImplementedError(
        "Model loading requires the full config. "
        "Use hydra to reconstruct the model, or save the config with the checkpoint."
    )


def get_probabilities(model: GradingModule, dataloader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Get softmax probabilities and true labels from a dataloader.

    Returns:
        (probabilities, labels) where probabilities is (N, C) and labels is (N,)
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            bags, labels, _ = batch[0], batch[1], batch[2]
            y = torch.stack(labels)

            # Forward pass
            logits, _ = model._forward_batch(bags)
            probs = torch.softmax(logits, dim=-1)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    return np.concatenate(all_probs), np.concatenate(all_labels)


def calibrate_thresholds(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    metric: str = "balanced_accuracy",
) -> np.ndarray:
    """Find optimal thresholds on validation set.

    Args:
        val_probs: (N, C) softmax probabilities
        val_labels: (N,) true labels
        metric: Metric to optimize ('balanced_accuracy', 'f1_macro', 'kappa')

    Returns:
        thresholds: (C,) decision thresholds (one per class)
    """
    num_classes = val_probs.shape[1]

    # Simple approach: for each class, find threshold that maximizes its recall
    # while keeping overall balanced accuracy high
    # This is a simplified version — you could do grid search or Bayesian optimization

    thresholds = np.ones(num_classes) / num_classes  # start uniform

    # For each class, try to increase its recall
    for c in range(num_classes):
        if c == 0:  # skip class 0 (already high recall)
            continue

        # Try different thresholds for this class
        best_threshold = thresholds[c]
        best_score = 0.0

        for t in np.arange(0.1, 0.9, 0.05):
            # Apply this threshold
            test_thresholds = thresholds.copy()
            test_thresholds[c] = t

            # Predict
            preds = np.zeros(len(val_probs), dtype=int)
            for i in range(len(val_probs)):
                # Simple argmax with custom thresholds
                # In practice, you'd need a more sophisticated decision rule
                preds[i] = np.argmax(val_probs[i] * test_thresholds)

            # Compute metric
            if metric == "balanced_accuracy":
                score = balanced_accuracy_score(val_labels, preds)
            elif metric == "f1_macro":
                score = f1_score(val_labels, preds, average="macro")
            elif metric == "kappa":
                score = cohen_kappa_score(val_labels, preds)
            else:
                raise ValueError(f"Unknown metric: {metric}")

            if score > best_score:
                best_score = score
                best_threshold = t

        thresholds[c] = best_threshold

    return thresholds


def evaluate_with_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, float]:
    """Evaluate model with custom thresholds.

    Args:
        probs: (N, C) softmax probabilities
        labels: (N,) true labels
        thresholds: (C,) decision thresholds

    Returns:
        Dictionary of metrics
    """
    # Apply thresholds
    preds = np.zeros(len(probs), dtype=int)
    for i in range(len(probs)):
        preds[i] = np.argmax(probs[i] * thresholds)

    # Compute metrics
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "kappa": cohen_kappa_score(labels, preds),
    }

    # AUROC (one-vs-rest)
    try:
        auroc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        metrics["auroc"] = auroc
    except ValueError:
        metrics["auroc"] = float("nan")

    # Per-class recall
    for c in range(probs.shape[1]):
        mask = labels == c
        if mask.sum() > 0:
            recall = (preds[mask] == c).sum() / mask.sum()
            metrics[f"recall_class_{c}"] = recall
        else:
            metrics[f"recall_class_{c}"] = float("nan")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Calibrate decision thresholds")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default="calibration_report.json", help="Output JSON report")
    parser.add_argument("--metric", type=str, default="balanced_accuracy",
                        choices=["balanced_accuracy", "f1_macro", "kappa"],
                        help="Metric to optimize on validation set")
    args = parser.parse_args()

    print("=== Threshold Calibration ===")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Metric: {args.metric}")
    print()

    # TODO: Load model and data
    # This requires reconstructing the model from the checkpoint
    # For now, this is a placeholder

    print("ERROR: This script requires the full model config to load the checkpoint.")
    print("Use hydra to reconstruct the model, or modify this script to save/load the config.")
    print()
    print("Alternative: Use the predictions CSV files (if PREDICTIONS_DIR was set during training)")
    print("to calibrate thresholds post-hoc without reloading the model.")

    return 1


if __name__ == "__main__":
    exit(main())
