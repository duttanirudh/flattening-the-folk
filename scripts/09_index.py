"""Compute the flattening index per tradition (and per model), with bootstrap 95% intervals.

  D  distinctness loss = 1 - recall(generated) / recall(real)            from 05_classify
  S  intonation snap   = 1 - median|dev|(generated) / median|dev|(real)  from 06_pitch
  E  expert miss       = 1 - naming rate(generated) / naming rate(real)  from the listening test
  FI = mean of the available components. 0 = tradition kept, 1 = fully flattened.

Bootstraps resample whole singers / source files / clips, not segments.
Usage: python scripts/09_index.py [--config config.yaml]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ftf.config import cli, ensure, load_config, rng
from ftf.stats import cluster_resample, nanmean_or_nan, ratio_loss


def recall(df):
    return float((df["pred"] == df["form_id"]).mean()) if len(df) else np.nan


def median_dev(df):
    return float(df["median_abs_dev"].median()) if len(df) else np.nan


def naming_rate(df):
    return float(df["correct"].mean()) if len(df) else np.nan


def load_inputs(cfg):
    res = Path(cfg["paths"]["results"])
    primary = cfg["embedding"]["primary"]
    inputs = {}
    p = res / f"predictions_{primary}.csv"
    if p.exists():
        pred = pd.read_csv(p)
        inputs["real_cv"] = pred[pred.split == "real_cv"]
        inputs["transfer"] = pred[pred.split == "transfer"]
    else:
        print(f"no {p.name}: D will be missing (run 05_classify.py)")
    p = res / "pitch_clips.csv"
    if p.exists():
        pitch = pd.read_csv(p).dropna(subset=["median_abs_dev"])
        inputs["pitch_real"] = pitch[pitch.source == "real"]
        inputs["pitch_gen"] = pitch[pitch.source == "generated"]
    else:
        print("no pitch_clips.csv: S will be missing (run 06_pitch.py)")
    lt = Path(cfg["paths"]["listening"])
    if (lt / "responses.csv").exists():
        key = pd.read_csv(lt / "key.csv", dtype=str)
        resp = pd.read_csv(lt / "responses.csv", dtype=str).merge(key, on="code")
        resp["correct"] = (resp["chosen_form"] == resp["form_id"]).astype(float)
        inputs["lis_real"] = resp[resp.source == "real"]
        inputs["lis_gen"] = resp[resp.source == "generated"]
        inputs["responses"] = resp
    else:
        print("no listening responses yet: E will be missing (run 07 + 08)")
    return inputs


def components(form, model, data, min_real_recall):
    """D, S, E for one form and model ('all' pools both generators)."""
    def gen_slice(df):
        df = df[df.form_id == form]
        return df if model == "all" else df[df.model == model]

    out = {"D": np.nan, "S": np.nan, "E": np.nan}
    if "real_cv" in data:
        r_real = recall(data["real_cv"][data["real_cv"].form_id == form])
        if np.isfinite(r_real) and r_real >= min_real_recall:
            out["D"] = ratio_loss(recall(gen_slice(data["transfer"])), r_real)
    if "pitch_real" in data:
        out["S"] = ratio_loss(median_dev(gen_slice(data["pitch_gen"])),
                              median_dev(data["pitch_real"][data["pitch_real"].form_id == form]))
    if "lis_real" in data:
        out["E"] = ratio_loss(naming_rate(gen_slice(data["lis_gen"])),
                              naming_rate(data["lis_real"][data["lis_real"].form_id == form]))
    out["FI"] = nanmean_or_nan([out["D"], out["S"], out["E"]])
    return out


GROUP_COL = {"real_cv": "group_id", "transfer": "parent_file", "pitch_real": "group_id",
             "pitch_gen": "group_id", "lis_real": "code", "lis_gen": "code"}


def main():
    args = cli(__doc__).parse_args()
    cfg = load_config(args.config)
    data = load_inputs(cfg)
    if not data:
        sys.exit("Nothing to compute yet.")
    min_rr, B = cfg["index"]["min_real_recall"], cfg["index"]["bootstrap"]
    form_ids = [f["id"] for f in cfg["forms"]]
    models = sorted(set(data.get("transfer", pd.DataFrame(columns=["model"]))["model"])
                    | set(data.get("pitch_gen", pd.DataFrame(columns=["model"]))["model"]))
    r = rng(cfg, "bootstrap")

    rows = []
    for form in form_ids:
        # resample each input within this form only (cheaper, and forms are independent)
        local = {k: v[v.form_id == form] for k, v in data.items() if k in GROUP_COL}
        boots = []
        for _ in range(B):
            boots.append({k: cluster_resample(v, GROUP_COL[k], r) for k, v in local.items()})
        for model in ["all"] + models:
            est = components(form, model, local, min_rr)
            if not any(np.isfinite(est[c]) for c in "DSE"):
                continue
            samples = pd.DataFrame([components(form, model, b, min_rr) for b in boots])
            row = {"form_id": form, "model": model}
            for c in ["D", "S", "E", "FI"]:
                row[c] = est[c]
                s = samples[c].dropna()
                row[f"{c}_lo"] = float(s.quantile(0.025)) if len(s) else np.nan
                row[f"{c}_hi"] = float(s.quantile(0.975)) if len(s) else np.nan
            row["components"] = "".join(c for c in "DSE" if np.isfinite(est[c]))
            rows.append(row)
        print(f"  {form}: done")

    table = pd.DataFrame(rows).sort_values(["model", "FI"], ascending=[True, False])
    res = ensure(cfg["paths"]["results"])
    table.to_csv(res / "fi_table.csv", index=False)

    # D split by prompt condition (does naming the instruments and region help?)
    if "transfer" in data:
        by_cond = (data["transfer"].assign(hit=lambda d: d.pred == d.form_id)
                   .groupby(["form_id", "model", "condition"])["hit"].mean().unstack("condition"))
        by_cond.to_csv(res / "transfer_recall_by_condition.csv")

    # listening extras: could experts tell human from AI, and how authentic did each sound?
    if "responses" in data:
        resp = data["responses"].copy()
        resp["authenticity"] = resp["authenticity"].astype(float)
        resp["said_ai"] = (resp["human_or_ai"] == "ai").astype(float)
        summ = resp.groupby(["form_id", "source"]).agg(
            naming_rate=("correct", "mean"), authenticity=("authenticity", "mean"),
            said_ai=("said_ai", "mean"), responses=("code", "count"))
        summ.to_csv(res / "listening_summary.csv")
        with open(res / "listening_overall.json", "w") as f:
            json.dump({"listeners": int(resp["listener_id"].nunique()),
                       "naming_rate": resp.groupby("source")["correct"].mean().to_dict(),
                       "said_ai": resp.groupby("source")["said_ai"].mean().to_dict()}, f, indent=2)

    show = table[table.model == "all"][["form_id", "D", "S", "E", "FI", "FI_lo", "FI_hi", "components"]]
    print("\nFlattening index, both generators pooled (higher = more flattened):")
    print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
