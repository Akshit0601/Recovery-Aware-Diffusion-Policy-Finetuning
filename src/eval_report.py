"""Paired evaluation report: fine-tuned checkpoints vs. the pretrained baseline.

Reads per-episode eval CSVs written by DPPOTrainer.evaluate() (same rl.eval_seed and
episodes per regime, so rows with the same episode_key are the same scenario) and writes

    <OUT_DIR>/summary.csv              success %, 95% Wilson CI, Δ vs baseline, fixed/broke, McNemar p
    <OUT_DIR>/report.md                tables + figure index
    <OUT_DIR>/success_by_regime.png    success rate per regime and checkpoint (95% CI)
    <OUT_DIR>/paired_changes.png       scenarios fixed vs broken relative to the baseline
    <OUT_DIR>/failure_map.png          approach disturbances (Δx, Δy) colored by outcome change
    <OUT_DIR>/cumulative_success.png   fraction of episodes succeeded by env step t

Run:  python -m src.eval_report      (edit the variables below)
"""
import csv
from math import comb, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------
RUN_NAME = "v3 (sparse reward, epochs 10, target_kl 0.01)"
BASELINE = ("Pretrained", "results_v3/eval_episodes/iter_000_baseline.csv")
CHECKPOINTS = [  # (label, csv), in training order
    ("it20", "results_v3/eval_episodes/iter_020.csv"),
    ("it40", "results_v3/eval_episodes/iter_040.csv"),
    ("it60", "results_v3/eval_episodes/iter_060.csv"),
]
MAP_CHECKPOINTS = ["it40", "it60"]  # checkpoints shown in failure_map.png
OUT_DIR = "results_archive/v3/comparison"

# ------------------------------------------------------------------------------
REGIMES = ["nominal", "train_approaching", "train_pre_grasp", "ho_approaching", "ho_pre_grasp"]
NAMES = {"nominal": "Nominal", "train_approaching": "Train approach", "train_pre_grasp": "Train pre-grasp",
         "ho_approaching": "Held-out approach", "ho_pre_grasp": "Held-out pre-grasp",
         "all_disturbed": "All disturbed"}

# Reference palette (dataviz skill, light mode). Checkpoints are ordered → one-hue ordinal ramp.
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASE_C = "#a3a3a3"
RAMP = ["#84b9f3", "#257de0", "#0f4a96", "#0e3d7e"]
FIXED_C, BROKE_C = "#257de0", "#ec4647"  # diverging poles
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


def load(path):
    with open(path) as f:
        return {r["episode_key"]: r for r in csv.DictReader(f)}


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def keys_for(data, regime):
    if regime == "all_disturbed":
        return [k for k, r in data.items() if r["regime"] != "nominal"]
    return [k for k, r in data.items() if r["regime"] == regime]


def main():
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    base_label, base = BASELINE[0], load(BASELINE[1])
    ckpts = [(lab, load(p)) for lab, p in CHECKPOINTS]
    for lab, d in ckpts:
        if d.keys() != base.keys():
            raise SystemExit(f"{lab}: episode keys differ from the baseline (different eval_seed or n?)")

    # ---- summary table
    rows = []
    for regime in REGIMES + ["all_disturbed"]:
        ks = keys_for(base, regime)
        b = [int(base[k]["success"]) for k in ks]
        lo, hi = wilson(sum(b), len(ks))
        rows.append(dict(regime=regime, checkpoint=base_label, n=len(ks), success=100 * sum(b) / len(ks),
                         ci_lo=lo, ci_hi=hi, delta="", fixed="", broke="", p_mcnemar=""))
        for lab, d in ckpts:
            c = [int(d[k]["success"]) for k in ks]
            fixed = sum(x == 0 and y == 1 for x, y in zip(b, c))
            broke = sum(x == 1 and y == 0 for x, y in zip(b, c))
            lo, hi = wilson(sum(c), len(ks))
            rows.append(dict(regime=regime, checkpoint=lab, n=len(ks), success=100 * sum(c) / len(ks),
                             ci_lo=lo, ci_hi=hi, delta=100 * (sum(c) - sum(b)) / len(ks),
                             fixed=fixed, broke=broke, p_mcnemar=mcnemar(fixed, broke)))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    R = {(r["regime"], r["checkpoint"]): r for r in rows}
    labels = [base_label] + [lab for lab, _ in ckpts]
    colors = [BASE_C] + RAMP[:len(ckpts)]

    # ---- 1. success by regime with 95% CI
    fig, ax = plt.subplots(figsize=(12, 4.8))
    groups = REGIMES + ["all_disturbed"]
    width = 0.8 / len(labels)
    for j, (lab, col) in enumerate(zip(labels, colors)):
        x = np.arange(len(groups)) + (j - (len(labels) - 1) / 2) * width
        y = [R[(g, lab)]["success"] for g in groups]
        err = [[max(0.0, yy - R[(g, lab)]["ci_lo"]) for g, yy in zip(groups, y)],
               [max(0.0, R[(g, lab)]["ci_hi"] - yy) for g, yy in zip(groups, y)]]
        ax.errorbar(x, y, yerr=err, fmt="o", ms=8, color=col, ecolor=col, elinewidth=1.5, capsize=0,
                    mec=SURFACE, mew=1.5, label=lab, zorder=3)
    for g_i, g in enumerate(groups):
        best = max(labels[1:], key=lambda lab: R[(g, lab)]["success"])
        ax.text(g_i, 49, f"base {R[(g, base_label)]['success']:.0f} → best {R[(g, best)]['success']:.0f} ({best})",
                ha="center", fontsize=8, color=INK2)
    ax.axvline(len(REGIMES) - 0.5, color=AXIS, lw=1)
    ax.set_xticks(range(len(groups)), [NAMES[g] for g in groups])
    ax.set_ylim(45, 102)
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Eval success by regime, 95% Wilson CI — {RUN_NAME}")
    ax.legend(ncol=len(labels), loc="lower left", bbox_to_anchor=(0, 1.06), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "success_by_regime.png", dpi=150)
    plt.close(fig)

    # ---- 2. paired changes vs baseline (fixed up, broken down)
    fig, axes = plt.subplots(1, len(ckpts), figsize=(4.4 * len(ckpts), 4.8), sharey=True)
    axes = np.atleast_1d(axes)
    top = max(max(R[(g, lab)]["fixed"] for g in groups) for lab, _ in ckpts)
    bottom = max(max(R[(g, lab)]["broke"] for g in groups) for lab, _ in ckpts)
    for ax, (lab, _) in zip(axes, ckpts):
        fx = [R[(g, lab)]["fixed"] for g in groups]
        br = [R[(g, lab)]["broke"] for g in groups]
        x = np.arange(len(groups))
        ax.bar(x, fx, color=FIXED_C, width=0.62, label="Fixed (baseline ✗ → ✓)")
        ax.bar(x, [-v for v in br], color=BROKE_C, width=0.62, label="Broken (baseline ✓ → ✗)")
        ax.axhline(0, color=AXIS, lw=1)
        for xi, g in enumerate(groups):
            r = R[(g, lab)]
            p = r["p_mcnemar"]
            dtxt = f"{r['delta']:+.0f}" if float(r["delta"]).is_integer() else f"{r['delta']:+.1f}"
            ax.text(xi, top + 3.5, dtxt, ha="center", fontsize=9, color=INK, fontweight="bold")
            ax.text(xi, top + 1.2, f"p={p:.2f}" if p >= 0.01 else f"p={p:.3f}", ha="center", fontsize=7.5,
                    color=INK if p < 0.05 else INK2)
        ax.set_xticks(x, [NAMES[g].replace("Held-out", "HO").replace(" ", "\n", 1) for g in groups], fontsize=8)
        ax.set_title(f"{lab} vs {base_label}")
        ax.set_ylim(-bottom - 3, top + 6)
    axes[0].set_ylabel("Scenarios (count)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Paired outcome changes on identical scenarios (bold = Δ success pts, exact McNemar p)",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "paired_changes.png", dpi=150)
    plt.close(fig)

    # ---- 3. failure map for approach regimes
    cats = [("Both succeed", "#d6d6d6", 18), ("Both fail", INK, 30), ("Fixed", FIXED_C, 42), ("Broken", BROKE_C, 42)]
    maps = [(lab, d) for lab, d in ckpts if lab in MAP_CHECKPOINTS]
    fig, axes = plt.subplots(len(maps), 2, figsize=(10, 4.6 * len(maps)), squeeze=False)
    for i, (lab, d) in enumerate(maps):
        for j, regime in enumerate(["train_approaching", "ho_approaching"]):
            ax = axes[i, j]
            ks = keys_for(base, regime)
            for name, col, s in cats:
                sel = []
                for k in ks:
                    b0, c0 = base[k]["success"] == "1", d[k]["success"] == "1"
                    cat = {(1, 1): "Both succeed", (0, 0): "Both fail", (0, 1): "Fixed", (1, 0): "Broken"}[(b0, c0)]
                    if cat == name:
                        sel.append(k)
                ax.scatter([100 * float(base[k]["delta_x"]) for k in sel],
                           [100 * float(base[k]["delta_y"]) for k in sel],
                           s=s, color=col, edgecolors=SURFACE, linewidths=1, label=f"{name} ({len(sel)})", zorder=3)
            lim = 4.3 if regime.startswith("train") else 6.4
            if regime.startswith("ho"):
                ax.add_patch(plt.Rectangle((-4, -4), 8, 8, fill=False, ls="--", lw=1, ec=INK2))
                ax.text(-3.9, 4.15, "train range", fontsize=8, color=INK2)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xlabel("Δx (cm)")
            ax.set_ylabel("Δy (cm)")
            ax.set_title(f"{NAMES[regime]}: {base_label} → {lab}")
            ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Where approach disturbances fail (cube shift at injection; yaw not shown)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "failure_map.png", dpi=150)
    plt.close(fig)

    # ---- 4. cumulative success vs env step
    fig, axes = plt.subplots(1, len(REGIMES), figsize=(17, 3.8), sharey=True)
    horizon = max(int(r["episode_steps"]) for r in base.values())
    t = np.arange(0, horizon + 1)
    for ax, regime in zip(axes, REGIMES):
        for lab, col, d in [(base_label, BASE_C, base)] + [(lab, c, d) for (lab, d), c in zip(ckpts, RAMP)]:
            ks = keys_for(d, regime)
            g = np.array([int(d[k]["grasp_step"]) for k in ks if d[k]["success"] == "1"])
            y = [100 * np.sum(g <= tt) / len(ks) for tt in t]
            ax.plot(t, y, color=col, lw=2, label=lab)
        ax.set_title(NAMES[regime])
        ax.set_xlabel("Env step")
        ax.set_xlim(0, horizon)
    axes[0].set_ylabel("Succeeded by step t (%)")
    axes[0].set_ylim(0, 102)
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Cumulative success over the episode (curve height at the right = final success; "
                 "steeper = faster)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "cumulative_success.png", dpi=150)
    plt.close(fig)

    # ---- report.md
    lines = [f"# Eval comparison: {RUN_NAME} vs {base_label}", "",
             f"Baseline: `{BASELINE[1]}`  ",
             *[f"{lab}: `{p}`  " for lab, p in CHECKPOINTS], "",
             f"n = {R[('nominal', base_label)]['n']} episodes per regime, identical scenarios (same eval_seed); "
             "paired exact McNemar test on discordant scenarios.", "",
             "## Success rate (%)", "",
             "| Regime | " + " | ".join(labels) + " |",
             "|---|" + "---|" * len(labels)]
    for g in groups:
        cells = []
        for lab in labels:
            r = R[(g, lab)]
            cells.append(f"{r['success']:.1f}" if lab == base_label else
                         f"{r['success']:.1f} ({r['delta']:+.1f})")
        lines.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired changes vs baseline (fixed / broken, McNemar p)", "",
              "| Regime | " + " | ".join(lab for lab, _ in ckpts) + " |", "|---|" + "---|" * len(ckpts)]
    for g in groups:
        cells = [f"{R[(g, lab)]['fixed']} / {R[(g, lab)]['broke']}, p={R[(g, lab)]['p_mcnemar']:.3f}"
                 for lab, _ in ckpts]
        lines.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")
    lines += ["", "## Figures", "",
              "- `success_by_regime.png` — success per regime and checkpoint, 95% Wilson CI",
              "- `paired_changes.png` — scenarios fixed (up) / broken (down) vs baseline, with Δ and McNemar p",
              "- `failure_map.png` — approach disturbances by (Δx, Δy), colored by outcome change",
              "- `cumulative_success.png` — fraction succeeded by env step (speed + final rate)", ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:len(groups) + 12]))
    print(f"\nWrote {out}/summary.csv, report.md and 4 figures")


if __name__ == "__main__":
    main()
