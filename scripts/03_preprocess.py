"""Cut every real and generated recording into 10-second segments and pass them all through the
same 'common channel' (low-pass + loudness). Writes data/clips/**.wav and data/clips/clips.csv.

Usage: python scripts/03_preprocess.py [--config config.yaml]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from ftf.audio import common_channel, load_mono, segments
from ftf.config import cli, ensure, forms_by_id, load_config


def process(src, out_dir, base_id, p):
    sr = p["sample_rate"]
    y = load_mono(src, sr)
    segs = segments(y, sr, p["segment_seconds"], p["hop_seconds"], p["min_segment_rms_db"],
                    p["max_segments_per_recording"])
    rows = []
    for i, (start, seg) in enumerate(segs):
        clip_id = f"{base_id}__{i:02d}"
        path = out_dir / f"{clip_id}.wav"
        sf.write(path, common_channel(seg, sr, p["bandlimit_hz"], p["target_rms_db"]), sr)
        rows.append({"clip_id": clip_id, "segment": i, "start_s": round(start, 2), "path": path})
    return rows


def main():
    args = cli(__doc__).parse_args()
    cfg = load_config(args.config)
    p = cfg["preprocess"]
    clips_root = ensure(cfg["paths"]["clips"])
    forms = forms_by_id(cfg)
    rows = []

    meta = pd.read_csv(cfg["paths"]["real_meta"], dtype=str).fillna("")
    meta = meta[meta["form_id"].isin(forms)]
    for r in tqdm(meta.itertuples(), total=len(meta), desc="real"):
        src = Path(cfg["paths"]["real_raw"]) / r.file
        base = "real__" + Path(r.file).with_suffix("").as_posix().replace("/", "__")
        try:
            for c in process(src, ensure(clips_root / "real" / r.form_id), base, p):
                rows.append({**c, "source": "real", "model": "real", "condition": "real",
                             "form_id": r.form_id, "group_id": r.singer_id, "parent_file": r.file})
        except Exception as e:  # unreadable file: report and continue
            print(f"  skipped {src}: {e}")

    prompts_path = Path(cfg["paths"]["generated"]) / "prompts.csv"
    if prompts_path.exists():
        gen = pd.read_csv(prompts_path, dtype=str).drop_duplicates("file")
        for r in tqdm(gen.itertuples(), total=len(gen), desc="generated"):
            src = Path(cfg["paths"]["generated"]) / r.file
            base = "gen__" + Path(r.file).stem
            try:
                for c in process(src, ensure(clips_root / "generated" / r.model / r.form_id), base, p):
                    rows.append({**c, "source": "generated", "model": r.model, "condition": r.condition,
                                 "form_id": r.form_id, "group_id": r.file, "parent_file": r.file})
            except Exception as e:
                print(f"  skipped {src}: {e}")
    else:
        print("No generated/prompts.csv yet: only real clips processed.")

    manifest = pd.DataFrame(rows)
    manifest["path"] = manifest["path"].map(lambda x: Path(x).relative_to(clips_root).as_posix())
    manifest.to_csv(clips_root / "clips.csv", index=False)
    print(f"\n{len(manifest)} clips written. Counts:")
    print(manifest.groupby(["model", "form_id"]).size().unstack(0).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
