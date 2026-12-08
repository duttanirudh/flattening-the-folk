"""Audio loading, the shared 'common channel', and segmentation."""
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


def load_mono(path, sr):
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def rms_db(y):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(y))) + 1e-12))


def common_channel(y, sr, bandlimit_hz, target_rms_db):
    """Apply the SAME processing to every clip, real or generated.

    Field recordings are band-limited and noisy; AI output is clean and wide-band.
    Without this, a classifier could learn 'recording quality' instead of 'tradition'.
    """
    y = np.asarray(y, dtype=np.float64)
    if bandlimit_hz and bandlimit_hz < sr / 2:
        sos = butter(8, bandlimit_hz, btype="low", fs=sr, output="sos")
        y = sosfiltfilt(sos, y)
    y = y - y.mean()
    y = y * 10 ** ((target_rms_db - rms_db(y)) / 20)
    peak = np.max(np.abs(y))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def segments(y, sr, seg_s, hop_s, min_db, max_n=None):
    """Cut fixed-length segments, skipping near-silent ones. Returns [(start_s, array)]."""
    seg_len, hop = int(seg_s * sr), int(hop_s * sr)
    out = []
    start = 0
    while start < len(y):
        seg = y[start:start + seg_len]
        if len(seg) < seg_len:
            # A last piece that is at least 90% long is padded with silence instead of dropped.
            # (MusicGen returns 19.94 s for a "20 s" request, which used to lose its second half.)
            if len(seg) < 0.9 * seg_len:
                break
            seg = np.pad(seg, (0, seg_len - len(seg)))
        if rms_db(seg) >= min_db:
            out.append((start / sr, seg))
            if max_n and len(out) >= max_n:
                break
        start += hop
    return out
