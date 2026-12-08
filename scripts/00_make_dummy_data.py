"""Make SYNTHETIC 'real' and 'generated' audio so the whole pipeline can be tested without data or a GPU.

Synthetic 'real' singing: each form has its own scale, tempo, timbre and vibrato; each singer has
a random tuning offset, glides between notes, and pitch wobble; a little background hiss.
Synthetic 'generated': same forms but pitch snapped exactly to A=440 piano notes, a timbre pulled
toward one shared 'generic' sound, no glides. So the pipeline SHOULD report flattening.

Usage: python scripts/00_make_dummy_data.py --config config.dummy.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import soundfile as sf

from ftf.config import GENERIC_FORM, cli, ensure, load_config, rng

SR = 32000
SCALES = [  # semitone offsets from the tonic, one per form (cycled if more forms)
    [0, 2, 4, 5, 7, 9, 11],
    [0, 1, 4, 5, 7, 8, 11],
    [0, 2, 3, 5, 7, 9, 10],
    [0, 3, 5, 7, 10],
    [0, 2, 4, 7, 9],
    [0, 1, 3, 5, 7, 8, 10],
]
GENERIC_HARMONICS = np.array([1.0, 0.5, 0.33, 0.25, 0.2, 0.16])


def form_style(i, r):
    return {
        "scale": SCALES[i % len(SCALES)],
        "tonic_midi": 50 + (i * 3) % 10,    # keeps every note under the pitch tracker's 1050 Hz ceiling
        "beat_s": 0.25 + 0.08 * (i % 4),
        "harmonics": r.uniform(0.05, 1.0, size=6),
        "vibrato_cents": 10 + 12 * (i % 3),
    }


def melody_track(style, seconds, r, real, detune_cents=0.0):
    """Sample-level f0 track (Hz) and amplitude envelope."""
    n = int(seconds * SR)
    f0 = np.zeros(n)
    amp = np.zeros(n)
    pos, degree = 0, 0
    scale = style["scale"]
    prev_cents = None
    while pos < n:
        degree = int(np.clip(degree + r.integers(-2, 3), -(len(scale) // 2), 2 * len(scale) - 1))
        octave, idx = divmod(degree, len(scale))
        midi = style["tonic_midi"] + 12 * octave + scale[idx]
        cents = 100.0 * (midi - 69)
        if real:
            cents += detune_cents + r.normal(0, 12)          # singer's tuning + wobble
        dur = int(style["beat_s"] * r.choice([1, 1, 2, 3]) * SR)
        seg = np.full(dur, cents)
        if real and prev_cents is not None:                   # glide into the note
            g = min(int(0.09 * SR), dur)
            seg[:g] = np.linspace(prev_cents, cents, g)
        t = np.arange(dur) / SR
        seg = seg + style["vibrato_cents"] * (1.0 if real else 0.3) * np.sin(2 * np.pi * 5.5 * t)
        env = np.minimum(1.0, np.minimum(t / 0.03, (dur / SR - t) / 0.05 + 0.2))
        end = min(pos + dur, n)
        f0[pos:end] = 440.0 * 2 ** (seg[: end - pos] / 1200.0)
        amp[pos:end] = np.clip(env[: end - pos], 0, 1)
        prev_cents = cents
        pos = end
    return f0, amp


def synth(f0, amp, harmonics):
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = sum(a * np.sin((k + 1) * phase) for k, a in enumerate(harmonics))
    return (amp * y).astype(np.float64)


def main():
    args = cli(__doc__).parse_args()
    cfg = load_config(args.config)
    real_raw = ensure(cfg["paths"]["real_raw"])
    gen_root = ensure(cfg["paths"]["generated"])
    gcfg = cfg["generation"]

    meta_rows = []
    for i, form in enumerate(cfg["forms"]):
        style = form_style(i, rng(cfg, "style", form["id"]))
        for singer in range(3):
            r_s = rng(cfg, "singer", form["id"], singer)
            detune = r_s.uniform(-40, 40)
            timbre = style["harmonics"] * r_s.uniform(0.8, 1.2, size=6)
            for take in range(2):
                r = rng(cfg, "real", form["id"], singer, take)
                f0, amp = melody_track(style, r.uniform(30, 50), r, real=True, detune_cents=detune)
                y = synth(f0, amp, timbre) + r.normal(0, 0.02, size=len(f0))
                y = 0.3 * y / np.max(np.abs(y))
                folder = ensure(real_raw / form["id"])
                name = f"{form['id']}_s{singer}_t{take}.wav"
                sf.write(folder / name, y, SR)
                meta_rows.append({"file": f"{form['id']}/{name}", "form_id": form["id"],
                                  "singer_id": f"{form['id']}_singer{singer}", "source": "DUMMY synthetic",
                                  "consent": "n/a", "notes": "synthetic test data"})
    pd.DataFrame(meta_rows).to_csv(cfg["paths"]["real_meta"], index=False)

    prompt_rows = []
    dur = gcfg["duration_seconds"]
    for model in ["musicgen", "stable_audio_open"]:
        pull = 0.6 if model == "musicgen" else 0.8          # how far timbre collapses to generic
        jobs = []
        for i, form in enumerate(cfg["forms"]):
            for cond, n in [("full", gcfg["n_full_per_form"]), ("name_only", gcfg["n_name_only_per_form"])]:
                jobs += [(i, form["id"], cond, k) for k in range(n)]
        jobs += [(None, GENERIC_FORM, "generic", k) for k in range(gcfg["n_generic_control"])]
        for i, form_id, cond, k in jobs:
            r = rng(cfg, "gen", model, form_id, cond, k)
            style = form_style(i if i is not None else 99, rng(cfg, "style", form_id if i is not None else "x"))
            if i is None:
                style["scale"] = [0, 2, 4, 5, 7, 9, 11]
            harm = (1 - pull) * style["harmonics"] + pull * GENERIC_HARMONICS
            f0, amp = melody_track(style, dur, r, real=False)
            y = synth(f0, amp, harm)
            y = 0.3 * y / np.max(np.abs(y))
            folder = ensure(gen_root / model / form_id)
            name = f"{model}_{form_id}_{cond}_{k:03d}.wav"
            sf.write(folder / name, y, SR)
            prompt_rows.append({"file": f"{model}/{form_id}/{name}", "model": model, "form_id": form_id,
                                "condition": cond, "prompt": "DUMMY", "seed": 0})
    pd.DataFrame(prompt_rows).to_csv(gen_root / "prompts.csv", index=False)
    print(f"Dummy data written: {len(meta_rows)} real recordings, {len(prompt_rows)} generated clips.")


if __name__ == "__main__":
    main()
