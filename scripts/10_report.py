"""Make the figures and a results summary (outputs/figures/*.png, outputs/results/results.md).

Figures are sized for an A4/letter report page width (7.2 in) at 300 dpi.
Usage: python scripts/10_report.py [--config config.yaml]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ftf.config import cli, ensure, forms_by_id, load_config

# Okabe-Ito colours: safe for colour-blind readers. Real = the focal series.
COLORS = {"real": "#0072B2", "musicgen": "#E69F00", "stable_audio_open": "#CC79A7", "all": "#222222"}
LABELS = {"real": "Real recordings", "musicgen": "MusicGen", "stable_audio_open": "Stable Audio Open",
          "all": "Both generators"}
PAGE_W = 7.2


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def fig_fi(table, names, out):
    pooled = table[table.model == "all"].dropna(subset=["FI"]).sort_values("FI")
    if pooled.empty:
        return None
    models = [m for m in ["musicgen", "stable_audio_open"] if m in set(table.model)]
    y = np.arange(len(pooled))
    fig, ax = plt.subplots(figsize=(PAGE_W, 0.32 * len(pooled) + 1.3))
    lo = np.clip((pooled.FI - pooled.FI_lo).to_numpy(dtype=float), 0, None)   # a percentile CI can sit
    hi = np.clip((pooled.FI_hi - pooled.FI).to_numpy(dtype=float), 0, None)    # slightly off the estimate
    ax.errorbar(pooled.FI, y, xerr=[np.nan_to_num(lo), np.nan_to_num(hi)],
                fmt="o", color=COLORS["all"], ms=6, capsize=2, lw=1.2, label=LABELS["all"], zorder=3)
    for k, m in enumerate(models):
        sub = table[table.model == m].set_index("form_id").reindex(pooled.form_id)
        ax.plot(sub.FI, y + (0.22 if k == 0 else -0.22), marker="D" if k == 0 else "s", ls="none", ms=4,
                color=COLORS[m], label=LABELS[m], zorder=2)
    ax.set_yticks(y, [names.get(f, f) for f in pooled.form_id])
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Flattening index (0 = tradition kept, 1 = fully flattened)")
    top, low = pooled.iloc[-1], pooled.iloc[0]
    ax.set_title(f"{names.get(top.form_id, top.form_id)} is flattened most "
                 f"(FI {top.FI:.2f}), {names.get(low.form_id, low.form_id)} least (FI {low.FI:.2f})")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16 - 0.6 / len(pooled)), ncol=3)
    fig.savefig(out / "fi_ranked.png")
    plt.close(fig)
    return "fi_ranked.png"


def fig_components(table, names, out):
    pooled = table[table.model == "all"].dropna(subset=["FI"]).sort_values("FI", ascending=False)
    if pooled.empty:
        return None
    M = pooled[["D", "S", "E", "FI"]].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(4.2, 0.3 * len(pooled) + 1.2))
    im = ax.imshow(np.ma.masked_invalid(M), cmap="YlOrBr", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "–" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if np.isfinite(v) and v > 0.6 else "black")
    ax.set_xticks(range(4), ["D\ndistinctness", "S\nintonation", "E\nexperts", "FI"])
    ax.set_yticks(range(len(pooled)), [names.get(f, f) for f in pooled.form_id])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where each tradition loses its identity")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Loss (0 = like real, 1 = fully lost)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out / "fi_components.png")
    plt.close(fig)
    return "fi_components.png"


def confusion(df, forms):
    m = pd.crosstab(df.form_id, df.pred).reindex(index=forms, columns=forms, fill_value=0)
    return m.div(m.sum(axis=1).replace(0, np.nan), axis=0).to_numpy(dtype=float)


def fig_confusion(pred, forms, names, out, emb):
    real, gen = pred[pred.split == "real_cv"], pred[pred.split == "transfer"]
    if real.empty or gen.empty:
        return None
    ticks = [names.get(f, f) for f in forms]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, PAGE_W * 0.5), sharey=True)
    for ax, df, title in [(axes[0], real, f"Real recordings (held-out singers), n = {len(real)} clips"),
                          (axes[1], gen, f"Generated clips, both models, n = {len(gen)} clips")]:
        M = confusion(df, forms)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        if len(forms) <= 12:
            for i in range(len(forms)):
                for j in range(len(forms)):
                    if np.isfinite(M[i, j]) and M[i, j] >= 0.05:
                        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6,
                                color="white" if M[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(forms)), ticks, rotation=60, ha="right")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Classifier's answer")
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(forms)), ticks)
    axes[0].set_ylabel("True tradition")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Share of clips (row sums to 1)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"A classifier trained on real recordings ({emb.upper()} embeddings): "
                 "diagonal = recognised correctly", x=0.02, ha="left", fontsize=9)
    fig.savefig(out / f"confusion_{emb}.png")
    plt.close(fig)
    return f"confusion_{emb}.png"


def fig_intonation(pitch, forms, names, out):
    pitch = pitch.dropna(subset=["median_abs_dev"])
    pitch = pitch[pitch.form_id.isin(forms)]
    if pitch.empty:
        return None
    sources = ["real"] + [m for m in ["musicgen", "stable_audio_open"] if m in set(pitch.model)]
    order = (pitch[pitch.source == "real"].groupby("form_id")["median_abs_dev"].median()
             .reindex(forms).dropna().sort_values(ascending=False).index.tolist())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(PAGE_W, 3.0))
    w = 0.8 / len(sources)
    for k, s in enumerate(sources):
        col = "model" if s != "real" else "source"
        for i, f in enumerate(order):
            vals = pitch[(pitch.form_id == f) & (pitch[col] == s)]["median_abs_dev"].to_numpy()
            if not len(vals):
                continue
            x = i - 0.4 + w * (k + 0.5)
            ax.scatter(x + rng.uniform(-w * 0.3, w * 0.3, len(vals)), vals, s=6, alpha=0.45,
                       color=COLORS[s], lw=0, label=LABELS[s] if i == 0 else None)
            ax.plot([x - w * 0.4, x + w * 0.4], [np.median(vals)] * 2, color=COLORS[s], lw=2.2)
    ax.axhline(25, color="#999", lw=0.8, ls=":")
    ax.text(-0.45, 25.4, "25 = random pitch", ha="left", va="bottom", fontsize=7, color="#666")
    ax.set_xticks(range(len(order)), [names.get(f, f) for f in order], rotation=30, ha="right")
    ax.set_ylabel("Distance from nearest note\n(cents, median per clip)")
    ax.set_ylim(0, max(33, float(pitch["median_abs_dev"].max()) + 8))   # room above the 25 line for the legend
    ax.set_title("Do generated melodies sit closer to piano notes than real singing? (bar = median)")
    ax.legend(loc="upper right", ncol=len(sources), markerscale=2.5)
    fig.savefig(out / "intonation.png")
    plt.close(fig)
    return "intonation.png"


def md_table(df, floatfmt=".2f"):
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "_no data_"


def main():
    args = cli(__doc__).parse_args()
    cfg = load_config(args.config)
    style()
    names = {k: v["name"] for k, v in forms_by_id(cfg).items()}
    res, figs = Path(cfg["paths"]["results"]), ensure(cfg["paths"]["figures"])
    emb = cfg["embedding"]["primary"]
    made, lines = [], ["# Flattening the Folk: results\n",
                       "_Auto-generated by scripts/10_report.py. Check every number before quoting it._\n"]

    table = pd.read_csv(res / "fi_table.csv") if (res / "fi_table.csv").exists() else pd.DataFrame()
    if len(table):
        made += [fig_fi(table, names, figs), fig_components(table, names, figs)]
        show = table[table.model == "all"].copy()
        show["tradition"] = show.form_id.map(names)
        show["FI (95% CI)"] = show.apply(lambda r: f"{r.FI:.2f} ({r.FI_lo:.2f}–{r.FI_hi:.2f})", axis=1)
        lines += ["## Flattening index (both generators pooled)\n",
                  md_table(show[["tradition", "D", "S", "E", "FI (95% CI)", "components"]]), "",
                  "D = distinctness loss, S = intonation snap, E = expert miss. Each is 1 − generated ÷ real, "
                  "clipped to 0–1. Intervals: 95% cluster bootstrap over singers, source files and clips.\n"]
        per_model = table[table.model != "all"].copy()
        per_model["tradition"] = per_model.form_id.map(names)
        lines += ["## Per generator\n", md_table(per_model[["tradition", "model", "D", "S", "E", "FI"]]), ""]

    if (res / f"summary_{emb}.json").exists():
        s = json.loads((res / f"summary_{emb}.json").read_text())
        lines += ["## Classifier test (RQ1)\n",
                  f"- Real recordings, held-out singers ({s['real_cv_grouping']} grouping, {s['real_cv_folds']} folds): "
                  f"balanced accuracy **{s['real_cv_balanced_accuracy']:.2f}** (chance = {1 / len(s['forms']):.2f})"]
        for m, v in s.get("transfer_balanced_accuracy", {}).items():
            lines.append(f"- {LABELS.get(m, m)} clips, classified by the real-trained model: **{v:.2f}**")
        for m, v in s.get("gen_cv_balanced_accuracy", {}).items():
            lines.append(f"- {LABELS.get(m, m)} clips, classified among themselves: {v:.2f} "
                         "(can the generator keep its own forms apart?)")
        if "domain_probe_balanced_accuracy" in s:
            lines.append(f"- Real vs generated, told apart at all: {s['domain_probe_balanced_accuracy']:.2f} "
                         "(near 1.0 means a residual recording-quality difference; see Limits)")
        sil = {k: (round(v, 3) if v is not None else None) for k, v in s.get("silhouette", {}).items()}
        lines += [f"- Silhouette by tradition (higher = forms more separated): {sil}", ""]
        pred = pd.read_csv(res / f"predictions_{emb}.csv")
        made.append(fig_confusion(pred, s["forms"], names, figs, emb))

    if (res / "transfer_recall_by_condition.csv").exists():
        bc = pd.read_csv(res / "transfer_recall_by_condition.csv")
        bc["tradition"] = bc.form_id.map(names)
        cols = ["tradition", "model"] + [c for c in ["full", "name_only"] if c in bc]
        lines += ["## Recall on generated clips by prompt type\n", md_table(bc[cols]), ""]
    if (res / f"name_gain_{emb}.csv").exists():
        ng = pd.read_csv(res / f"name_gain_{emb}.csv")
        if len(ng):
            ng["tradition"] = ng.form_id.map(names)
            lines += ["## Name gain control\n",
                      "Similarity to the real tradition's centre, minus that of the generic "
                      "'Indian folk song' prompt. Near 0 = naming the tradition changed nothing.\n",
                      md_table(ng[["tradition", "model", "condition", "sim_named", "sim_generic", "name_gain"]],
                               ".3f"), ""]

    if (res / "pitch_clips.csv").exists():
        pitch = pd.read_csv(res / "pitch_clips.csv")
        forms = [f["id"] for f in cfg["forms"]]
        made.append(fig_intonation(pitch, forms, names, figs))
        summ = (pitch.dropna(subset=["median_abs_dev"]).groupby(["form_id", "model"])
                .agg(clips=("clip_id", "count"), median_dev=("median_abs_dev", "median"),
                     snap_rate=("snap_rate", "median")).reset_index())
        summ["tradition"] = summ.form_id.map(names).fillna(summ.form_id)
        lines += ["## Intonation (RQ2)\n", md_table(summ[["tradition", "model", "clips", "median_dev", "snap_rate"]]),
                  "", "median_dev: cents from the nearest note of the clip's own tuning grid. "
                  "snap_rate: share of frames within ±10 cents.\n"]

    if (res / "listening_summary.csv").exists():
        ls = pd.read_csv(res / "listening_summary.csv")
        ls["tradition"] = ls.form_id.map(names)
        overall = json.loads((res / "listening_overall.json").read_text())
        lines += ["## Listening test (RQ3)\n", f"{overall['listeners']} listeners.\n",
                  md_table(ls[["tradition", "source", "responses", "naming_rate", "authenticity", "said_ai"]]), ""]

    lines += ["## Figures\n"] + [f"![{f}](../figures/{f})" for f in made if f]
    (res / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {res / 'results.md'} and {len([f for f in made if f])} figures in {figs}")
    print("Open each figure and check that labels don't overlap before using it.")


if __name__ == "__main__":
    main()
