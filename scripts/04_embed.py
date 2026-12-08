"""Compute CLAP (and MERT) embeddings for every clip. Writes outputs/features/<name>.npz.

Usage: python scripts/04_embed.py [--config config.yaml] [--only clap] [--force]
A GPU helps but is not required (CPU: roughly 0.5-2 s per clip).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from tqdm import tqdm

from ftf.audio import load_mono
from ftf.config import cli, ensure, load_config
from ftf.embed import EMBEDDERS


def main():
    parser = cli(__doc__)
    parser.add_argument("--only", choices=list(EMBEDDERS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    clips_root = Path(cfg["paths"]["clips"])
    manifest = pd.read_csv(clips_root / "clips.csv")
    out_dir = ensure(cfg["paths"]["features"])

    for name, ecfg in cfg["embedding"]["models"].items():
        if not ecfg.get("enabled") or (args.only and name != args.only):
            continue
        out = out_dir / f"{name}.npz"
        done_ids, done_X = [], []
        if out.exists() and not args.force:
            old = np.load(out, allow_pickle=True)
            done_ids, done_X = list(old["clip_ids"]), list(old["X"])
        todo = manifest[~manifest["clip_id"].isin(set(done_ids))]
        print(f"{name}: {len(done_ids)} cached, {len(todo)} to embed")
        if todo.empty:
            continue
        try:
            embedder = EMBEDDERS[name](ecfg["checkpoint"])
        except Exception as e:
            print(f"  could not load {name} ({e}); skipping it. Set enabled: false to silence this.")
            continue
        for r in tqdm(todo.itertuples(), total=len(todo), desc=name):
            y = load_mono(clips_root / r.path, embedder.sr)
            done_ids.append(r.clip_id)
            done_X.append(embedder.embed(y))
        np.savez(out, clip_ids=np.array(done_ids, dtype=object), X=np.stack(done_X).astype(np.float32))
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
