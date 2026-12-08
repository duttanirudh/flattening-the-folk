"""Pitch tracking and deviation from the nearest equal-tempered (piano) note.

Folk singers don't tune to A=440, so we first find each clip's own tuning offset
(the circular mean of every frame's position between two piano notes), then measure
how far each frame sits from the nearest note of THAT shifted grid. This way a singer
who is uniformly 30 cents sharp is not penalised; only drift between notes counts.
"""
import numpy as np
import librosa


def track_f0(y, sr, fmin, fmax):
    f0, voiced, prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=256
    )
    return f0, voiced, prob


def cents_deviation(f0, voiced, prob, min_prob):
    """Return (deviation of each voiced frame in cents, in [-50, 50), tuning offset)."""
    mask = voiced & (prob >= min_prob) & np.isfinite(f0) & (f0 > 0)
    f = f0[mask]
    if f.size == 0:
        return np.array([], dtype=np.float32), np.nan
    cents = 1200.0 * np.log2(f / 440.0)
    angle = 2 * np.pi * cents / 100.0
    offset = float(np.angle(np.mean(np.exp(1j * angle))) * 100.0 / (2 * np.pi))
    dev = np.mod(cents - offset + 50.0, 100.0) - 50.0
    return dev.astype(np.float32), offset


def clip_metrics(dev, snap_cents):
    """Per-clip summary. median_abs_dev: 0 = perfectly on the grid, 25 = random."""
    if dev.size == 0:
        return {"n_voiced": 0, "median_abs_dev": np.nan, "snap_rate": np.nan}
    a = np.abs(dev)
    return {
        "n_voiced": int(dev.size),
        "median_abs_dev": float(np.median(a)),
        "snap_rate": float(np.mean(a <= snap_cents)),
    }
