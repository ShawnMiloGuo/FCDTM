"""FCDTM from sampled features immediately before the binary output head."""
import numpy as np


def sample_indices(valid, seed, limit=2048):
    """Sample valid spatial indices without replacement, separately per image."""
    ids = np.flatnonzero(valid)
    if not ids.size or limit < 1:
        raise ValueError("Expected valid pixels and a positive limit")
    return np.random.default_rng(seed).choice(ids, min(limit, ids.size), replace=False)


def score(source_z, source_y, target_z, probability, weight, bias, *,
          prediction=None, alpha=10.0, epsilon=1e-6):
    """Return HardPL and SoftPL for one batch or task. No target labels.

    Rows are pixels. Head rows are background then foreground.
    prediction is the optional Boolean mask from the two frozen model logits.
    """
    s, t, p, w, b = [np.asarray(x, dtype=np.float64)
                     for x in (source_z, target_z, probability, weight, bias)]
    y = np.asarray(source_y)
    if s.ndim != 2 or t.ndim != 2 or not t.size or s.shape[1] != t.shape[1]:
        raise ValueError("Expected nonempty feature matrices with a common width")
    if y.shape != (len(s),) or not np.isin(y, [0, 1]).all() or not y.any():
        raise ValueError("Expected a binary source mask containing foreground")
    if w.shape != (2, t.shape[1]) or b.shape != (2,):
        raise ValueError("Expected weight [2,D] and bias [2]")
    if p.shape != (len(t),) or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected a foreground probability per target pixel")
    if epsilon <= 0 or not all(np.isfinite(x).all() for x in (s, t, p, w, b, alpha, epsilon)):
        raise ValueError("Inputs must be finite and epsilon positive")
    mask = p > 0.5 if prediction is None else np.asarray(prediction)
    if mask.shape != p.shape or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected binary predictions aligned with target features")
    mask = mask.astype(bool)
    mu = s[y.astype(bool)].mean(axis=0)
    den = np.where(np.abs(mu) < epsilon, epsilon, mu)
    # The frozen network computes the two contrasts in the head dtype.
    if np.asarray(weight).dtype == np.float32:
        w = w.astype(np.float32)
    if np.asarray(bias).dtype == np.float32:
        b = b.astype(np.float32)
    direction = alpha * (w[0] - w[1]).astype(np.float64) + float(b[0] - b[1])

    def project(mean):
        return float(((mean - mu) / den) @ direction)

    weighted = t * p[:, None]
    if np.asarray(target_z).dtype == np.float32 and np.asarray(probability).dtype == np.float32:
        weighted = weighted.astype(np.float32)
    return {
        "HardPL": project(t[mask].mean(axis=0)) if mask.any() else np.nan,
        "SoftPL": project(weighted.sum(axis=0, dtype=np.float64) / p.sum()) if p.sum() > 0 else np.nan,
    }
