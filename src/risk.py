"""Cost and operating-point calculations for cancellation models."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def operating_point(target, scores, threshold):
    """Measure classification quality and business cost at an inclusive score cutoff.

    Args:
        target (ArrayLike): Binary cancellation outcomes, one per order.
        scores (np.ndarray): One cancellation probability per target row.
        threshold (float): Minimum score that triggers intervention.

    Returns:
        Confusion counts, precision, recall, F1 and cost in INR per 1,000 orders.
    """
    labels = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(target, labels, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        target, labels, average="binary", zero_division=0
    )
    expected = [tp / max(1, tp + fp), tp / max(1, tp + fn), 2 * tp / max(1, 2 * tp + fp + fn)]
    assert np.allclose([precision, recall, f1], expected)
    return dict(
        threshold=threshold,
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
        precision=precision,
        recall=recall,
        F1=f1,
        cost_per_1000=(120 * fn + 15 * fp) * 1000 / len(target),
    )


def sweep(target, scores):
    """Evaluate operating points at every hundredth from 0.05 through 0.95.

    Args:
        target (ArrayLike): Binary outcomes in evaluation order.
        scores (np.ndarray): Cancellation probabilities aligned with the outcomes.
    """
    return pd.DataFrame(operating_point(target, scores, value / 100) for value in range(5, 96))
