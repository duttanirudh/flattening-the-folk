"""RQ3 part 1: build the blind listening-test set.

Picks, per form, a few real clips (different singers where possible) and a few generated clips
(alternating models and prompt conditions), copies them under random names, and writes:
  listening_test/static/clips/<code>.wav   what listeners hear
  listening_test/clips.csv                 codes only (no answers) - used by the app
  listening_test/forms.json                choices for the 'which tradition?' question
  listening_test/key.csv                   THE ANSWERS - don't share it with listeners

Usage: python scripts/07_build_listening.py [--config config.yaml]
"""
import json
import secrets
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from ftf.config import cli, ensure, forms_by_id, load_config, rng


def pick_spread(df, n, by, r):
    """Pick n rows, cycling through distinct values of `by` (singers, or model/condition pairs)."""
    if df.empty:
        return df
    df = df.sample(frac=1, random_state=int(r.integers(10**9)))
    buckets = [g for _, g in df.groupby(by, sort=False)]
    picked, i = [], 0
    while len(picked) < n and any(len(b) for b in buckets):
        b = buckets[i % len(buckets)]
        if len(b):
            picked.append(b.iloc[0])
            buckets[i % len(buckets)] = b.iloc[1:]
        i += 1
    return pd.DataFrame(picked)


def main():
    args = cli(__doc__).parse_args()
    cfg = load_config(args.config)
    lc = cfg["listening"]
    forms = forms_by_id(cfg)
    clips_root = Path(cfg["paths"]["clips"])
    manifest = pd.read_csv(clips_root / "clips.csv")
    out = Path(cfg["paths"]["listening"])
    if (out / "responses.csv").exists():
        sys.exit(f"{out}/responses.csv exists: the test has started. Move it away before rebuilding.")
    if (out / "static").exists():
        shutil.rmtree(out / "static")
    clip_dir = ensure(out / "static" / "clips")
    r = rng(cfg, "listening")

    chosen = []
    for fid in forms:
        real = manifest[(manifest.source == "real") & (manifest.form_id == fid)]
        gen = manifest[(manifest.source == "generated") & (manifest.form_id == fid)].copy()
        gen["mc"] = gen["model"] + "/" + gen["condition"]
        chosen.append(pick_spread(real, lc["real_per_form"], "group_id", r))
        chosen.append(pick_spread(gen, lc["generated_per_form"], "mc", r))
    chosen = pd.concat([c for c in chosen if len(c)], ignore_index=True)

    codes = set()
    key_rows = []
    for row in chosen.itertuples():
        code = secrets.token_hex(3)
        while code in codes:
            code = secrets.token_hex(3)
        codes.add(code)
        shutil.copy(clips_root / row.path, clip_dir / f"{code}.wav")
        key_rows.append({"code": code, "clip_id": row.clip_id, "form_id": row.form_id,
                         "source": row.source, "model": row.model, "condition": row.condition})
    key = pd.DataFrame(key_rows)
    key.to_csv(out / "key.csv", index=False)
    key[["code"]].to_csv(out / "clips.csv", index=False)
    with open(out / "forms.json", "w", encoding="utf-8") as f:
        json.dump([{"id": fid, "name": forms[fid]["name"], "region": forms[fid]["region"]}
                   for fid in forms if fid in set(key["form_id"])], f, indent=2)
    print(f"{len(key)} clips ready in {clip_dir}")
    print(key.groupby(["form_id", "source"]).size().unstack(fill_value=0).to_string())
    print(f"\nAbout {len(key) * 25 // 60} minutes per listener. Start the app with scripts/08_listening_app.py")


if __name__ == "__main__":
    main()
