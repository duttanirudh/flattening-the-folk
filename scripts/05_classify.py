"""RQ1: can a classifier trained on REAL recordings tell the GENERATED forms apart?

For each embedder:
  real_cv   out-of-fold predictions on real clips (no singer in both train and test)
  transfer  classifier trained on all real clips, applied to generated clips
  gen_cv    can each generator keep its OWN forms apart? (grouped CV on generated clips only)
Also: a real-vs-generated 'domain probe', silhouette scores, and the 'name gain' control
(are clips prompted with a form's name closer to that form than the generic-prompt clips?).

Usage: python scripts/05_classify.py [--config config.yaml]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, silhouette_score

from ftf.config import GENERIC_FORM, cli, ensure, load_config
from ftf.stats import grouped_oof_predictions, make_classifier


def safe_silhouette(X, labels):
    labels = np.asarray(labels)
    if len(set(labels)) < 2 or len(labels) <= len(set(labels)):
        return None
    return float(silhouette_score(X, labels, metric="cosine"))


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def run(name, cfg, manifest):
    feats = np.load(Path(cfg["paths"]["features"]) / f"{name}.npz", allow_pickle=True)
    index = {cid: i for i, cid in enumerate(feats["clip_ids"])}
    df = manifest[manifest["clip_id"].isin(index)].copy()
    X_all = feats["X"][[index[c] for c in df["clip_id"]]]
    df = df.reset_index(drop=True)
    seed, C, folds = cfg["seed"], cfg["classifier"]["C"], cfg["classifier"]["max_folds"]

    is_real = (df["source"] == "real").to_numpy()
    real_groups_per_form = df[is_real].groupby("form_id")["group_id"].nunique()
    real_forms = sorted(real_groups_per_form[real_groups_per_form >= 2].index)
    dropped = sorted(set(df.loc[is_real, "form_id"]) - set(real_forms))
    if dropped:
        print(f"  [{name}] forms with <2 real singers/recordings are excluded: {dropped}")
    real = df[is_real & df["form_id"].isin(real_forms)]
    Xr, yr = X_all[real.index], real["form_id"].to_numpy()

    summary = {"embedder": name, "forms": real_forms, "excluded_forms": dropped}
    pred_rows = []

    # real_cv: group by singer; fall back to recording if a form has only one singer
    try:
        pred, k = grouped_oof_predictions(Xr, yr, real["group_id"].to_numpy(), folds, seed, C)
        summary["real_cv_grouping"] = "singer"
    except ValueError as e:
        print(f"  [{name}] WARNING: {e}. Falling back to per-recording groups (weaker: same singer may "
              f"appear in train and test).")
        pred, k = grouped_oof_predictions(Xr, yr, real["parent_file"].to_numpy(), folds, seed, C)
        summary["real_cv_grouping"] = "recording"
    summary["real_cv_folds"] = k
    summary["real_cv_balanced_accuracy"] = float(balanced_accuracy_score(yr, pred))
    pred_rows.append(real.assign(split="real_cv", pred=pred))

    # transfer: train on all real, test on generated clips of the same forms
    clf = make_classifier(C).fit(Xr, yr)
    gen = df[(df["source"] == "generated") & df["form_id"].isin(real_forms)]
    summary["transfer_balanced_accuracy"] = {}
    summary["gen_cv_balanced_accuracy"] = {}
    if len(gen):
        tpred = clf.predict(X_all[gen.index])
        pred_rows.append(gen.assign(split="transfer", pred=tpred))
        for model, g in gen.assign(pred=tpred).groupby("model"):
            summary["transfer_balanced_accuracy"][model] = float(balanced_accuracy_score(g["form_id"], g["pred"]))
            try:
                gp, _ = grouped_oof_predictions(X_all[g.index], g["form_id"].to_numpy(),
                                                g["group_id"].to_numpy(), folds, seed, C)
                pred_rows.append(g.drop(columns="pred").assign(split="gen_cv", pred=gp))
                summary["gen_cv_balanced_accuracy"][model] = float(balanced_accuracy_score(g["form_id"], gp))
            except ValueError as e:
                print(f"  [{name}] gen_cv skipped for {model}: {e}")

    # domain probe: how easily can real and generated be told apart at all?
    both = df[df["form_id"].isin(real_forms)]
    if both["source"].nunique() == 2:
        dp, _ = grouped_oof_predictions(X_all[both.index], both["source"].to_numpy(),
                                        both["group_id"].to_numpy(), folds, seed, C)
        summary["domain_probe_balanced_accuracy"] = float(balanced_accuracy_score(both["source"], dp))

    # silhouettes: how well-separated are the forms, in real vs generated audio?
    summary["silhouette"] = {"real": safe_silhouette(Xr, yr)}
    for model, g in gen.groupby("model"):
        summary["silhouette"][model] = safe_silhouette(X_all[g.index], g["form_id"])

    # name gain: similarity to the real form's centroid, named prompt minus generic prompt
    centroids = {f: unit(Xr[yr == f].mean(axis=0)) for f in real_forms}
    gain_rows = []
    allgen = df[df["source"] == "generated"]
    for model, g in allgen.groupby("model"):
        generic = g[g["form_id"] == GENERIC_FORM]
        for f in real_forms:
            for cond in ["full", "name_only"]:
                named = g[(g["form_id"] == f) & (g["condition"] == cond)]
                if named.empty:
                    continue
                s_named = float((unit(X_all[named.index]) @ centroids[f]).mean())
                s_generic = float((unit(X_all[generic.index]) @ centroids[f]).mean()) if len(generic) else np.nan
                gain_rows.append({"model": model, "form_id": f, "condition": cond,
                                  "sim_named": s_named, "sim_generic": s_generic,
                                  "name_gain": s_named - s_generic})

    res = ensure(cfg["paths"]["results"])
    keep = ["clip_id", "split", "source", "model", "condition", "form_id", "group_id", "parent_file", "pred"]
    pd.concat(pred_rows)[keep].to_csv(res / f"predictions_{name}.csv", index=False)
    pd.DataFrame(gain_rows).to_csv(res / f"name_gain_{name}.csv", index=False)
    with open(res / f"summary_{name}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    args = cli(__doc__).parse_args()
    cfg = load_config(args.config)
    manifest = pd.read_csv(Path(cfg["paths"]["clips"]) / "clips.csv")
    for name, ecfg in cfg["embedding"]["models"].items():
        if ecfg.get("enabled") and (Path(cfg["paths"]["features"]) / f"{name}.npz").exists():
            print(f"\n=== {name} ===")
            run(name, cfg, manifest)


if __name__ == "__main__":
    main()
