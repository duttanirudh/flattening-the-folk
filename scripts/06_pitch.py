"""RQ2: do generated melodies snap to piano notes while real singing drifts between them?

1. (optional) separate vocals with Demucs, so the tracker follows the voice, not the harmonium.
2. pYIN pitch tracking on each clip.
3. Deviation of every voiced frame from the nearest note of the clip's OWN tuning grid.

Writes outputs/results/pitch_clips.csv and outputs/features/pitch_dev.npz.
Usage: python scripts/06_pitch.py [--config config.yaml] [--no-separate]
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from tqdm import tqdm

from ftf.audio import load_mono
from ftf.config import cli, ensure, load_config
from ftf.pitch import clip_metrics, cents_deviation, track_f0


def separate_vocals(manifest, clips_root, out_root):
    """Run Demucs (htdemucs, vocals vs rest) on clips that don't have a vocals file yet."""
    todo = [clips_root / p for p, cid in zip(manifest["path"], manifest["clip_id"])
            if not (out_root / "htdemucs" / cid / "vocals.wav").exists()]
    if not todo:
        return True
    print(f"Separating vocals for {len(todo)} clips with Demucs (slow on CPU; use a GPU if you can)...")
    for i in tqdm(range(0, len(todo), 50)):
        cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
               "-o", str(out_root)] + [str(p) for p in todo[i:i + 50]]
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            print("Demucs failed or is not installed (pip install demucs). Using the full mix instead.")
            return False
    return True


def main():
    parser = cli(__doc__)
    parser.add_argument("--no-separate", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    pc = cfg["pitch"]
    clips_root = Path(cfg["paths"]["clips"])
    manifest = pd.read_csv(clips_root / "clips.csv")
    sep_root = ensure(clips_root.parent / "vocals")

    use_sep = pc["separate_vocals"] and not args.no_separate
    if use_sep:
        use_sep = separate_vocals(manifest, clips_root, sep_root)

    rows, devs = [], {}
    for r in tqdm(manifest.itertuples(), total=len(manifest), desc="pitch"):
        vocal = sep_root / "htdemucs" / r.clip_id / "vocals.wav"
        src = vocal if (use_sep and vocal.exists()) else clips_root / r.path
        y = load_mono(src, pc["analysis_sr"])
        f0, voiced, prob = track_f0(y, pc["analysis_sr"], pc["fmin_hz"], pc["fmax_hz"])
        dev, offset = cents_deviation(f0, voiced, prob, pc["min_voiced_prob"])
        m = clip_metrics(dev, pc["snap_cents"])
        if m["n_voiced"] < pc["min_voiced_frames"]:
            m["median_abs_dev"] = m["snap_rate"] = np.nan    # too little singing to judge
        rows.append({"clip_id": r.clip_id, "source": r.source, "model": r.model, "condition": r.condition,
                     "form_id": r.form_id, "group_id": r.group_id, "tuning_offset_cents": offset,
                     "separated": bool(use_sep and vocal.exists()), **m})
        devs[r.clip_id] = dev[::4]   # thinned, for histograms

    out = pd.DataFrame(rows)
    out.to_csv(ensure(cfg["paths"]["results"]) / "pitch_clips.csv", index=False)
    dev_arr = np.empty(len(devs), dtype=object)       # ragged: one array per clip
    for i, d in enumerate(devs.values()):
        dev_arr[i] = d
    np.savez_compressed(ensure(cfg["paths"]["features"]) / "pitch_dev.npz",
                        clip_ids=np.array(list(devs), dtype=object), dev=dev_arr)
    valid = out.dropna(subset=["median_abs_dev"])
    print(f"\n{len(valid)}/{len(out)} clips had enough voiced frames.")
    print("Median of per-clip median |deviation| in cents (0 = on the piano grid, 25 = random):")
    print(valid.groupby(["form_id", "model"])["median_abs_dev"].median().unstack().round(1).to_string())


if __name__ == "__main__":
    main()
