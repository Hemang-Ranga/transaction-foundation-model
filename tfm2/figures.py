"""Presentation figures from runs/results/*.json -> runs/figures/.

Usage: python -m tfm2.figures
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "runs" / "results", ROOT / "runs" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # reference categorical slots 1-3
INK, GRID = "#2b2b2b", "#e3e3e3"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)


def ap(name, key):
    return json.load(open(RES / f"{name}.json"))["results"][key]["ap_mean"]


def native_bars():
    feats = [("per-field surprisal", "nll"), ("mean-pooled emb.", "emb:mean"), ("<EOT> emb.", "emb:eot")]
    tr = [ap("native_open_dt_h4", k) for _, k in feats]
    rd = [ap("native_open_dt_rand_h4", k) for _, k in feats]
    raw = ap("baseline_native", "raw")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = range(len(feats))
    ax.barh([i + 0.2 for i in y], tr, 0.36, color=BLUE, label="pretrained TFM (open grammar)")
    ax.barh([i - 0.2 for i in y], rd, 0.36, color=ORANGE, label="random-init control")
    for i, (a, b) in enumerate(zip(tr, rd)):
        ax.text(a + 0.006, i + 0.2, f"{a:.3f}", va="center", fontsize=8, color=INK)
        ax.text(b + 0.006, i - 0.2, f"{b:.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(raw, color=INK, lw=1, ls="--")
    ax.text(raw - 0.005, len(feats) - 0.35, f"supervised XGBoost on raw columns = {raw:.3f}", ha="right", fontsize=8, color=INK)
    ax.set_ylim(-0.6, len(feats) - 0.1)
    ax.set_yticks(list(y)); ax.set_yticklabels([f for f, _ in feats])
    ax.set_xlabel("test average precision (IEEE-CIS, 3.7% fraud)", color=INK, fontsize=9)
    ax.set_title("Label-free TFM features on the native IEEE-CIS schema", color=INK, fontsize=10, loc="left")
    style(ax); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "native_label_free.png", dpi=170); plt.close(fig)


def schema_cost():
    rows = [("12-field mapped schema", ap("baseline_mapped", "raw")),
            ("mapped + history (uid2 key)", json.load(open(RES / "uid_probe_mapped.json"))["results"]["raw+hist_uid2"]["ap_mean"]),
            ("45 native columns", ap("baseline_native", "raw"))]
    fig, ax = plt.subplots(figsize=(7, 2.3))
    ax.barh(range(3), [v for _, v in rows], 0.5, color=BLUE)
    for i, (_, v) in enumerate(rows):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels([r for r, _ in rows])
    ax.set_xlabel("test average precision, raw-feature XGBoost", color=INK, fontsize=9)
    ax.set_title("Cost of forcing IEEE-CIS into a fixed schema", color=INK, fontsize=10, loc="left")
    style(ax); fig.tight_layout(); fig.savefig(FIG / "schema_cost.png", dpi=170); plt.close(fig)


def label_eff():
    c = json.load(open(RES / "le_open_h15_labeleff.json"))["curve"]
    fr = sorted(c, key=float)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name, col, lab in [("raw", BLUE, "raw features"), ("raw+emb", AQUA, "raw + TFM embedding"), ("emb", ORANGE, "TFM embedding only")]:
        ys = [c[f][name][0] for f in fr]
        ax.plot([float(f) * 100 for f in fr], ys, color=col, lw=2, marker="o", ms=5, label=lab)
        ax.text(118, ys[-1], lab, color=INK, fontsize=8, va="center")
    ax.set_xscale("log"); ax.set_xlim(0.8, 500); ax.minorticks_off()
    ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(["1%", "3%", "10%", "30%", "100%"])
    ax.set_xlabel("fraction of training labels", color=INK, fontsize=9); ax.set_ylabel("test AP", color=INK, fontsize=9)
    ax.set_title("Label efficiency (mapped view, frozen open-grammar TFM)", color=INK, fontsize=10, loc="left")
    style(ax); ax.grid(axis="y", color=GRID, lw=0.8); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "label_efficiency.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (schema_cost, native_bars, label_eff):
        f(); print("ok", f.__name__)
