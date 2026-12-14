"""Turn raw sweep results (results/raw/*.jsonl) into tables, figures and a summary.

    python experiments/analyze.py [--raw results/raw] [--out results]

Every number in the README / report is produced by this script.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ styling
# Validated categorical palette (fixed order; colour follows the entity, never its rank).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

FOCUS_AGGS = ["mean", "trimmed_mean", "cclip", "ncf+trimmed_mean", "ncf+cclip"]
CURVE_AGGS = ["mean", "trimmed_mean", "cclip", "ncf+cclip", "ncf+multikrum"]
AGG_COLOR = {"mean": SLOTS[0], "trimmed_mean": SLOTS[1], "cclip": SLOTS[2], "ncf+multikrum": SLOTS[3],
             "ncf+trimmed_mean": SLOTS[4], "ncf+cclip": SLOTS[6], "ncf(rig)+cclip": SLOTS[5]}
AGG_MARKER = {"mean": "o", "trimmed_mean": "s", "cclip": "^", "ncf+trimmed_mean": "D", "ncf+cclip": "P",
              "ncf+multikrum": "v", "ncf(rig)+cclip": "X"}

AGG_LABEL = {
    "mean": "FedAvg (mean)", "median": "Coord. median", "trimmed_mean": "Trimmed mean", "krum": "Krum",
    "multikrum": "Multi-Krum", "bulyan": "Bulyan", "geomed": "Geo. median (RFA)", "cclip": "Centered clip",
    "fltrust": "FLTrust", "bucket2+cclip": "Bucketing + CClip", "ncf+mean": "NCF + mean",
    "ncf+median": "NCF + median", "ncf+trimmed_mean": "NCF + trimmed mean", "ncf+cclip": "NCF + CClip",
    "ncf+multikrum": "NCF + Multi-Krum",
    "ncf(rig)+cclip": "NCF-rigorous + CClip",
}
ATK_LABEL = {
    "none": "No attack", "signflip": "Sign flip", "gaussian": "Gaussian", "labelflip": "Label flip",
    "alie": "ALIE", "ipm": "IPM", "minmax": "Min-Max", "minsum": "Min-Sum",
    "alie+mimic": "ALIE†", "ipm+mimic": "IPM†", "minmax+mimic": "Min-Max†", "minsum+mimic": "Min-Sum†",
}
STANDARD_ATTACKS = ["signflip", "gaussian", "labelflip", "alie", "ipm", "minmax", "minsum"]
ADAPTIVE_ATTACKS = ["alie+mimic", "ipm+mimic", "minmax+mimic", "minsum+mimic"]
BASELINES = ["mean", "median", "trimmed_mean", "krum", "multikrum", "bulyan", "geomed", "cclip", "fltrust",
             "bucket2+cclip"]
NCF_AGGS = ["ncf+mean", "ncf+median", "ncf+trimmed_mean", "ncf+cclip", "ncf+multikrum"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.titlesize": 10.5, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
        "savefig.bbox": "tight", "lines.linewidth": 2.0, "lines.markersize": 6,
    })
    return plt


# ------------------------------------------------------------------ loading
def agg_name(cfg: dict) -> str:
    name = cfg["aggregator"]
    if cfg.get("aggregator_kwargs", {}).get("ncf_lower_test") == "rigorous" and name.startswith("ncf+"):
        return name.replace("ncf+", "ncf(rig)+", 1)
    return name


def load(raw_dir: Path, name: str) -> list[dict]:
    path = raw_dir / f"{name}.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def group(rows: list[dict], *keys) -> dict:
    """Map key tuple -> list of results (one per seed)."""
    out: dict = defaultdict(list)
    for r in rows:
        c = r["config"]
        k = tuple(agg_name(c) if key == "aggregator" else c[key] for key in keys)
        out[k].append(r)
    return out


def stat(results: list[dict], field: str = "final_acc") -> tuple[float, float, int]:
    vals = np.array([r[field] for r in results], dtype=float)
    if len(vals) == 0:
        return math.nan, math.nan, 0
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def fmt(m: float, s: float) -> str:
    return "–" if math.isnan(m) else f"{100 * m:.1f} ± {100 * s:.1f}"


# ------------------------------------------------------------------ tables
def accuracy_table(rows, aggs, attacks, bold_best=True) -> tuple[str, dict]:
    g = group(rows, "aggregator", "attack")
    aggs = [a for a in aggs if any((a, t) in g for t in attacks)]  # only rules present in this sweep
    cells = {(a, t): stat(g.get((a, t), [])) for a in aggs for t in attacks}
    best = {t: max((cells[(a, t)][0] for a in aggs if not math.isnan(cells[(a, t)][0])), default=math.nan)
            for t in attacks}
    head = "| Aggregator | " + " | ".join(ATK_LABEL.get(t, t) for t in attacks) + " | Worst case |"
    sep = "|---|" + "---:|" * (len(attacks) + 1)
    lines = [head, sep]
    worst = {}
    for a in aggs:
        row = []
        for t in attacks:
            m, s, _ = cells[(a, t)]
            txt = fmt(m, s)
            if bold_best and not math.isnan(m) and abs(m - best[t]) < 1e-12:
                txt = f"**{txt}**"
            row.append(txt)
        attacked = [cells[(a, t)][0] for t in attacks if t != "none" and not math.isnan(cells[(a, t)][0])]
        worst[a] = min(attacked) if attacked else math.nan
        lines.append(f"| {AGG_LABEL.get(a, a)} | " + " | ".join(row) + f" | {100 * worst[a]:.1f} |")
    return "\n".join(lines), worst


def detection_table(rows, aggs, attacks) -> str:
    g = group(rows, "aggregator", "attack")
    lines = ["| Aggregator | Attack | Byzantine votes surviving / round (of 4) | Honest false-rejection rate |",
             "|---|---|---:|---:|"]
    for a in aggs:
        for t in attacks:
            res = [r for r in g.get((a, t), []) if "detection" in r]
            if not res:
                continue
            surv = np.mean([r["detection"]["mean_byz_surviving"] for r in res])
            fpr = np.mean([r["detection"]["fpr"] for r in res])
            lines.append(f"| {AGG_LABEL.get(a, a)} | {ATK_LABEL.get(t, t)} | {surv:.2f} | {100 * fpr:.3f}% |")
    return "\n".join(lines)


def headline_table(dp_rows) -> str:
    """Compact README table: selected rules, key attacks, worst case with and without adaptive attacks."""
    aggs = ["mean", "trimmed_mean", "cclip", "multikrum", "fltrust", "ncf+cclip", "ncf+multikrum"]
    cols = ["none", "alie", "ipm", "minmax", "minsum"]
    g = group(dp_rows, "aggregator", "attack")
    lines = ["| Aggregator (DP, ε = 2) | " + " | ".join(ATK_LABEL[c] for c in cols)
             + " | Worst case (7 attacks) | Worst case incl. adaptive† |",
             "|---|" + "---:|" * (len(cols) + 2)]
    for a in aggs:
        if not any((a, t) in g for t in cols):
            continue
        cells = [f"{100 * stat(g.get((a, t), []))[0]:.1f}" for t in cols]
        std_w = min(stat(g.get((a, t), []))[0] for t in STANDARD_ATTACKS)
        all_w = min(stat(g.get((a, t), []))[0] for t in STANDARD_ATTACKS + ADAPTIVE_ATTACKS)
        name = AGG_LABEL.get(a, a)
        if a.startswith("ncf"):
            name = f"**{name}** (ours)"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {100 * std_w:.1f} | {100 * all_w:.1f} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ figures
def fig_heatmap(rows, aggs, attacks, title, path):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    g = group(rows, "aggregator", "attack")
    M = np.array([[stat(g.get((a, t), []))[0] for t in attacks] for a in aggs])
    fig, ax = plt.subplots(figsize=(1.0 + 0.78 * len(attacks), 0.9 + 0.36 * len(aggs)))
    ax.grid(False)
    im = ax.pcolormesh(np.arange(len(attacks) + 1) - 0.5, np.arange(len(aggs) + 1) - 0.5,
                       np.ma.masked_invalid(100 * M), cmap=cmap, vmin=10, vmax=90,
                       edgecolors="white", linewidth=2)
    ax.set_xlim(-0.5, len(attacks) - 0.5)
    ax.set_ylim(len(aggs) - 0.5, -0.5)
    # separators: baselines | NCF rows, standard | adaptive attacks
    n_base = sum(1 for a in aggs if not a.startswith("ncf"))
    if 0 < n_base < len(aggs):
        ax.axhline(n_base - 0.5, color=TEXT, lw=1.2)
    n_std = sum(1 for t in attacks if "mimic" not in t)
    if 0 < n_std < len(attacks):
        ax.axvline(n_std - 0.5, color=TEXT, lw=1.2)
    for i in range(len(aggs)):
        for j in range(len(attacks)):
            v = 100 * M[i, j]
            if not math.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 55 else TEXT)
    ax.set_xticks(range(len(attacks)), [ATK_LABEL.get(t, t) for t in attacks], rotation=35, ha="right")
    ax.set_yticks(range(len(aggs)), [AGG_LABEL.get(a, a) for a in aggs])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("test accuracy (%)", color=TEXT2)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left")
    fig.savefig(path)
    plt.close(fig)


def fig_tension(worst_nodp, worst_dp, clean_nodp, clean_dp, path):
    """Dumbbell: worst-case accuracy without vs with DP, per baseline aggregator."""
    plt = _plt()
    aggs = [a for a in BASELINES if a in worst_nodp and a in worst_dp]
    aggs.sort(key=lambda a: worst_dp[a])
    fig, ax = plt.subplots(figsize=(7.2, 0.5 + 0.42 * len(aggs)))
    y = np.arange(len(aggs))
    for i, a in enumerate(aggs):
        ax.plot([100 * worst_dp[a], 100 * worst_nodp[a]], [i, i], color=GRID, lw=3, zorder=1)
    ax.scatter(100 * np.array([worst_nodp[a] for a in aggs]), y, s=64, color=SLOTS[0], zorder=3,
               edgecolor="white", linewidth=2, label=f"No DP (clean FedAvg {100 * clean_nodp:.1f}%)")
    ax.scatter(100 * np.array([worst_dp[a] for a in aggs]), y, s=64, color=SLOTS[1], marker="s", zorder=3,
               edgecolor="white", linewidth=2, label=f"DP-SGD, ε = 2 (clean FedAvg {100 * clean_dp:.1f}%)")
    ax.set_yticks(y, [AGG_LABEL[a] for a in aggs])
    ax.set_xlabel("worst-case test accuracy over 7 attacks (%)")
    ax.set_xlim(0, 90)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=9)
    ax.set_title("Privacy–robustness tension: every robust rule loses worst-case accuracy under DP",
                 loc="left", pad=28)
    fig.savefig(path)
    plt.close(fig)


def _line_panel(ax, xs, series, xlabel, title, logx=False, label_ends=True):
    for name, (means, stds) in series.items():
        means, stds = np.asarray(means), np.asarray(stds)
        ax.plot(xs, 100 * means, color=AGG_COLOR.get(name, TEXT2), marker=AGG_MARKER.get(name, "o"),
                markeredgecolor="white", markeredgewidth=1.5, markersize=7, label=AGG_LABEL.get(name, name))
        ax.fill_between(xs, 100 * (means - stds), 100 * (means + stds), color=AGG_COLOR.get(name, TEXT2),
                        alpha=0.12, lw=0)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(xs, [f"{x:g}" for x in xs])
        ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")


def fig_epsilon(eps_rows, dp_rows, path):
    plt = _plt()
    rows = eps_rows + [r for r in dp_rows if agg_name(r["config"]) in FOCUS_AGGS
                       and r["config"]["attack"] in ("none", "alie", "ipm", "minmax")]
    g = group(rows, "aggregator", "attack", "target_epsilon")
    eps = sorted({r["config"]["target_epsilon"] for r in rows})
    attacks = ["none", "alie", "minmax", "ipm"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, t in zip(axes, attacks):
        series = {}
        for a in FOCUS_AGGS:
            st = [stat(g.get((a, t, e), [])) for e in eps]
            if sum(s[2] > 0 for s in st) < 2:  # not part of the epsilon sweep
                continue
            series[a] = ([s[0] for s in st], [s[1] for s in st])
        _line_panel(ax, eps, series, "privacy budget ε (log scale)", ATK_LABEL[t], logx=True)
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Accuracy vs. privacy budget (Fashion-MNIST, 20 silos, 4 Byzantine, Dir(0.5))",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_curves(dp_rows, path):
    plt = _plt()
    g = group(dp_rows, "aggregator", "attack")
    attacks = ["alie", "minmax", "alie+mimic"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, t in zip(axes, attacks):
        for a in CURVE_AGGS:
            res = g.get((a, t), [])
            if not res:
                continue
            rounds = [h["round"] for h in res[0]["history"]]
            acc = np.array([[h["test_acc"] for h in r["history"]] for r in res if len(r["history"]) == len(rounds)])
            m, s = acc.mean(0), acc.std(0)
            ax.plot(rounds, 100 * m, color=AGG_COLOR[a], label=AGG_LABEL[a], marker=AGG_MARKER[a],
                    markevery=2, markeredgecolor="white", markeredgewidth=1.2)
            ax.fill_between(rounds, 100 * (m - s), 100 * (m + s), color=AGG_COLOR[a], alpha=0.12, lw=0)
        clean = g.get(("mean", "none"), [])
        if clean:
            ref = np.mean([r["final_acc"] for r in clean])
            ax.axhline(100 * ref, color=TEXT2, lw=1, ls="--")
            ax.text(rounds[0], 100 * ref + 1, "no-attack FedAvg", color=TEXT2, fontsize=8)
        ax.set_xlabel("communication round")
        ax.set_title(f"{ATK_LABEL[t]} under DP (ε = 2)" + (" — adaptive attacker" if "mimic" in t else ""),
                     loc="left")
    axes[0].set_ylabel("test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_sweep(rows, key, xlabel, title, path, attacks=("alie", "minmax"), logx=False):
    plt = _plt()
    g = group(rows, "aggregator", "attack", key)
    xs = sorted({r["config"][key] for r in rows})
    fig, axes = plt.subplots(1, len(attacks), figsize=(4.6 * len(attacks), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, attacks):
        series = {}
        for a in FOCUS_AGGS:
            st = [stat(g.get((a, t, x), [])) for x in xs]
            if sum(s[2] > 0 for s in st) < 2:
                continue
            series[a] = ([s[0] for s in st], [s[1] for s in st])
        _line_panel(ax, xs, series, xlabel, ATK_LABEL[t], logx=logx)
    axes[0].set_ylabel("test accuracy (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_fpr(fpr_rows, path) -> list[dict]:
    """Empirical per-client false-rejection rate vs the nominal bound alpha/n."""
    plt = _plt()
    pts = []
    for r in fpr_rows:
        c = r["config"]
        kw = c["aggregator_kwargs"]
        pts.append({"alpha": kw["ncf_alpha"], "mode": kw["ncf_lower_test"], "eps": c["target_epsilon"],
                    "nominal": 3 * kw["ncf_alpha"] / c["num_clients"], "fpr": r["detection"]["fpr"],
                    "tests": c["rounds"] * c["num_clients"]})
    if not pts:
        return []
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    lo, hi = 1e-4, 1e-1
    ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--")
    ax.text(hi * 0.6, hi * 0.33, "theoretical bound", color=TEXT2, fontsize=8, ha="right", rotation=36)
    floor = 1.0 / (pts[0]["tests"] * 2)   # half of the resolution of one run pair, for plotting zeros
    for (mode, marker, color) in (("heuristic", "o", SLOTS[0]), ("rigorous", "s", SLOTS[1])):
        sel = [p for p in pts if p["mode"] == mode]
        if not sel:
            continue
        ax.scatter([p["nominal"] for p in sel], [max(p["fpr"], floor) for p in sel], marker=marker, s=60,
                   color=color, edgecolor="white", linewidth=1.5, label=f"{mode} lower test", zorder=3)
    ax.axhline(floor, color=GRID, lw=1)
    ax.text(lo * 1.2, floor * 1.15, "0 rejections observed", color=TEXT2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(floor / 2, hi)
    ax.set_xlabel("per-client false-rejection bound 3α/n  (energy α/n + pairs 2α/n)")
    ax.set_ylabel("empirical false-rejection rate")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("Honest false rejections stay within the theoretical bound", loc="left")
    fig.savefig(path)
    plt.close(fig)
    return pts


def detection_eps_table(eps_rows, rig_rows, dp_rows) -> str:
    """Byzantine votes surviving NCF and honest false rejections, per privacy level and lower-test mode."""
    rows = ([r for r in eps_rows + dp_rows if r["config"]["aggregator"] == "ncf+cclip"
             and r["config"]["attack"] in ("none", "alie", "ipm", "minmax")] + rig_rows)
    g = group(rows, "aggregator", "attack", "target_epsilon")
    eps = sorted({r["config"]["target_epsilon"] for r in rows})
    lines = ["| Lower test | ε | ALIE: surviving (of 4) | IPM: surviving | Min-Max: surviving |"
             " Honest false rejections (all runs) |",
             "|---|---:|---:|---:|---:|---:|"]
    for a, label in (("ncf+cclip", "heuristic"), ("ncf(rig)+cclip", "rigorous")):
        for e in eps:
            cells, fprs = [], []
            for t in ("alie", "ipm", "minmax"):
                res = [r for r in g.get((a, t, e), []) if "detection" in r]
                cells.append(f"{np.mean([r['detection']['mean_byz_surviving'] for r in res]):.2f}" if res else "–")
            for t in ("none", "alie", "ipm", "minmax"):
                fprs += [r["detection"]["fpr"] for r in g.get((a, t, e), []) if "detection" in r]
            if all(c == "–" for c in cells):
                continue
            fpr_txt = f"{100 * np.mean(fprs):.3f}%" if fprs else "–"
            lines.append(f"| {label} | {e:g} | " + " | ".join(cells) + f" | {fpr_txt} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    nodp, dp = load(raw, "main_nodp"), load(raw, "main_dp")
    eps_rows, rig_rows = load(raw, "ablation_epsilon"), load(raw, "ablation_rigorous")
    het_rows, byz_rows, fpr_rows = load(raw, "ablation_heterogeneity"), load(raw, "ablation_byzfrac"), \
        load(raw, "ablation_fpr")
    summary: dict = {"num_runs": sum(map(len, (nodp, dp, eps_rows, rig_rows, het_rows, byz_rows, fpr_rows)))}
    attacks_all = ["none", *STANDARD_ATTACKS]

    if nodp:
        tbl, worst_nodp = accuracy_table(nodp, BASELINES, attacks_all)
        (out / "tables" / "main_nodp.md").write_text(tbl + "\n", encoding="utf-8")
        fig_heatmap(nodp, BASELINES, attacks_all, "Test accuracy (%) without DP", out / "figures" / "heatmap_nodp.png")
        summary["worst_nodp"] = worst_nodp
        summary["clean_nodp_mean"] = stat(group(nodp, "aggregator", "attack")[("mean", "none")])[0]
    if dp:
        aggs = BASELINES + NCF_AGGS
        tbl, worst_dp = accuracy_table(dp, aggs, attacks_all)
        (out / "tables" / "main_dp.md").write_text(tbl + "\n", encoding="utf-8")
        tbl_ad, worst_ad = accuracy_table(dp, aggs, ["none", *ADAPTIVE_ATTACKS])
        (out / "tables" / "adaptive_dp.md").write_text(tbl_ad + "\n", encoding="utf-8")
        (out / "tables" / "detection_dp.md").write_text(
            detection_table(dp, NCF_AGGS, attacks_all + ADAPTIVE_ATTACKS) + "\n", encoding="utf-8")
        fig_heatmap(dp, aggs, attacks_all + ADAPTIVE_ATTACKS,
                    "Test accuracy (%) under client-side DP-SGD (ε = 2, δ = 1e-5);  † = adaptive noise-mimicry",
                    out / "figures" / "heatmap_dp.png")
        fig_curves(dp, out / "figures" / "curves_dp.png")
        (out / "tables" / "headline.md").write_text(headline_table(dp) + "\n", encoding="utf-8")
        summary["worst_dp"] = worst_dp
        summary["worst_dp_adaptive"] = worst_ad
        summary["clean_dp_mean"] = stat(group(dp, "aggregator", "attack")[("mean", "none")])[0]
        det = [r["detection"] for r in dp if "detection" in r]
        summary["ncf_total_fpr_main_dp"] = float(np.mean([d["fpr"] for d in det])) if det else None
        summary["noise_multiplier_eps2"] = dp[0]["noise_multiplier"]
        summary["epsilon_achieved_eps2_max"] = max(r["epsilon"] for r in dp)
    if nodp and dp:
        fig_tension(summary["worst_nodp"], summary["worst_dp"], summary["clean_nodp_mean"], summary["clean_dp_mean"],
                    out / "figures" / "tension.png")
    if eps_rows:
        fig_epsilon(eps_rows, dp, out / "figures" / "epsilon.png")
        tbl, _ = accuracy_table([r for r in eps_rows if r["config"]["target_epsilon"] == 8.0], FOCUS_AGGS,
                                ["none", "alie", "ipm", "minmax"])
        (out / "tables" / "eps8.md").write_text(tbl + "\n", encoding="utf-8")
    if eps_rows or rig_rows:
        (out / "tables" / "detection_eps.md").write_text(detection_eps_table(eps_rows, rig_rows, dp) + "\n",
                                                          encoding="utf-8")
        (out / "figures" / "detection.png").unlink(missing_ok=True)
    if het_rows:
        rows = het_rows + [r for r in dp if agg_name(r["config"]) in FOCUS_AGGS
                           and r["config"]["attack"] in ("alie", "minmax")]
        fig_sweep(rows, "dirichlet_alpha", "Dirichlet α (log scale; small = more non-IID)",
                  "Effect of data heterogeneity under DP (ε = 2)", out / "figures" / "heterogeneity.png", logx=True)
    if byz_rows:
        rows = byz_rows + [r for r in dp if agg_name(r["config"]) in FOCUS_AGGS
                           and r["config"]["attack"] in ("alie", "minmax")]
        fig_sweep(rows, "num_byzantine", "number of Byzantine clients (of 20)",
                  "Effect of the Byzantine fraction under DP (ε = 2)", out / "figures" / "byzfrac.png")
    if fpr_rows:
        summary["fpr_calibration"] = fig_fpr(fpr_rows, out / "figures" / "fpr.png")

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (dict, list))}, indent=2))


if __name__ == "__main__":
    main()
