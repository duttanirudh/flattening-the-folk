"""Scan data/real_raw/<form_id>/ and create or update data/real_metadata.csv.

New files get a row with singer_id = 'UNKNOWN_<file>'. EDIT THE CSV and fill in the real singer
for every recording: the classifier test keeps each singer entirely in train OR test, so a
wrong singer_id leaks information and inflates the scores.

Usage: python scripts/01_prepare_real.py [--config config.yaml]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from ftf.audio import AUDIO_EXT
from ftf.config import cli, forms_by_id, load_config

COLUMNS = ["file", "form_id", "singer_id", "source", "consent", "notes"]


def main():
    args = cli(__doc__).parse_args()
    cfg = load_config(args.config)
    raw = Path(cfg["paths"]["real_raw"])
    meta_path = Path(cfg["paths"]["real_meta"])
    forms = forms_by_id(cfg)

    if not raw.exists():
        raw.mkdir(parents=True)
        for fid in forms:
            (raw / fid).mkdir(exist_ok=True)
        print(f"Created {raw} with one folder per form. Put recordings in them and run again.")
        return

    meta = pd.read_csv(meta_path, dtype=str).fillna("") if meta_path.exists() else pd.DataFrame(columns=COLUMNS)
    known = set(meta["file"])
    new_rows = []
    for folder in sorted(p for p in raw.iterdir() if p.is_dir()):
        if folder.name not in forms:
            print(f"WARNING: folder '{folder.name}' is not a form id in the config; ignored.")
            continue
        for f in sorted(folder.rglob("*")):
            if f.suffix.lower() in AUDIO_EXT:
                rel = f.relative_to(raw).as_posix()
                if rel not in known:
                    new_rows.append({"file": rel, "form_id": folder.name,
                                     "singer_id": f"UNKNOWN_{f.stem}", "source": "", "consent": "", "notes": ""})
    if new_rows:
        meta = pd.concat([meta, pd.DataFrame(new_rows)], ignore_index=True)
    missing = meta["file"].map(lambda r: not (raw / r).exists())
    if missing.any():
        print(f"Removed {missing.sum()} rows whose files were deleted, e.g. {list(meta.loc[missing, 'file'])[:3]}")
        meta = meta[~missing]
    meta[COLUMNS].to_csv(meta_path, index=False)

    print(f"\n{meta_path}: {len(meta)} recordings ({len(new_rows)} new)\n")
    summary = meta.groupby("form_id").agg(recordings=("file", "count"), singers=("singer_id", "nunique"))
    summary = summary.reindex(list(forms)).fillna(0).astype(int)
    print(summary.to_string())
    unknown = meta["singer_id"].str.startswith("UNKNOWN_").sum()
    print()
    if unknown:
        print(f"ACTION: {unknown} recordings have no singer_id yet. Edit {meta_path.name}.")
    thin = summary[(summary.recordings < 10) | (summary.singers < 3)]
    if len(thin):
        print("ACTION: these forms are below the target of >=10 recordings from >=3 singers:")
        print("   " + ", ".join(thin.index))
    no_consent = (meta["consent"].str.strip() == "").sum()
    if no_consent:
        print(f"NOTE: {no_consent} recordings have an empty 'consent' column "
              "(write e.g. 'written', 'archive-research-use').")


if __name__ == "__main__":
    main()
