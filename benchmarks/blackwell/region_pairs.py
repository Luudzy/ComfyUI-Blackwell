"""One-to-one region diagnostics. Never infer a Detailer execution from a detected box."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def correspond(ref, cand, threshold):
    # Keep original detection indices. Scores can swap order between two eyes.
    a = [i for i, (score, _) in enumerate(ref) if score >= threshold]
    b = [j for j, (score, _) in enumerate(cand) if score >= threshold]
    pairs = []
    if a and b:
        overlaps = np.array([[iou(ref[i][1], cand[j][1]) for j in b] for i in a])
        rows, cols = linear_sum_assignment(overlaps, maximize=True)
        for r, c in zip(rows, cols):
            if overlaps[r, c] <= 0:
                continue
            i, j = a[r], b[c]
            pairs.append(dict(ref=i, cand=j, iou=float(overlaps[r, c]),
                              margin_ref=ref[i][0] - threshold, margin_cand=cand[j][0] - threshold))
    missing = sorted(set(a) - {p["ref"] for p in pairs})
    additional = sorted(set(b) - {p["cand"] for p in pairs})
    return dict(threshold=threshold, pairs=pairs, missing=missing, additional=additional,
                min_matched_iou=min((p["iou"] for p in pairs), default=None),
                worst_reference_iou=0.0 if missing else min((p["iou"] for p in pairs), default=None))
