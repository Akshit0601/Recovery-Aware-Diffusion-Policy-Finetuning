import csv, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results_v3/replays/phi_check"
rows = list(csv.DictReader(open(f"{OUT}/phi_traces.csv")))
TERMS = ["phi", "phi_xy", "phi_tilt", "phi_yaw", "phi_lift"]
eps = defaultdict(list)
for r in rows:
    eps[r["scenario"]].append(r)
data = {}
for k, rs in eps.items():
    rs.sort(key=lambda r: int(r["chunk"]))
    d0 = next((i for i, r in enumerate(rs) if r["disturbed"] == "1"), None)
    data[k] = dict(success=int(rs[0]["success"]), d0=d0,
                   **{t: np.array([float(r[t]) for r in rs]) for t in TERMS})

S = {k: v for k, v in data.items() if v["success"]}
F = {k: v for k, v in data.items() if not v["success"]}
print(f"episodes: {len(S)} success, {len(F)} fail; disturbance never applied in "
      f"{sum(v['d0'] is None for v in data.values())}")


def at(v, t, off):
    i = (v["d0"] or 0) + off
    return v[t][i] if i < len(v[t]) else np.nan


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    return np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])


print("\nΦ terms k chunks after the disturbance chunk: mean success | mean fail | AUC(success>fail)")
for off in [0, 1, 2, 4, 6]:
    line = f"k={off:>2}: "
    for t in TERMS:
        s = [at(v, t, off) for v in S.values()]
        f = [at(v, t, off) for v in F.values()]
        line += f"{t[4:] or 'Φ':>5} {np.nanmean(s):+.3f}|{np.nanmean(f):+.3f} ({auc(s, f):.2f})  "
    print(line)

print("\nSuccess: Φ terms at the last chunk before success  vs  Fail: mean over chunks 10..end after disturbance")
for t in TERMS:
    s = [v[t][-2] for v in S.values() if len(v[t]) >= 2]
    f = [np.mean(v[t][(v["d0"] or 0) + 10:]) for v in F.values()]
    print(f"  {t:<9} success pre-grasp {np.mean(s):+.3f} ± {np.std(s):.3f}   fail tail {np.mean(f):+.3f} ± {np.std(f):.3f}")

print("\nFail tail diagnostics (chunks 10..end after disturbance):")
for k, v in sorted(F.items()):
    i = (v["d0"] or 0) + 10
    tilt_deg = np.degrees(np.arccos(np.clip(1 - (-v["phi_tilt"][i:] / 0.25), -1, 1)))  # angle from pointing down
    xy_cm = -v["phi_xy"][i:] / 2.0 * 100
    sh = np.diff(v["phi"]).std()
    print(f"  {k:<30} Φ mean {v['phi'][i:].mean():+.3f}  xy {xy_cm.mean():4.1f}cm (min {xy_cm.min():.1f})  "
          f"tilt {tilt_deg.mean():5.1f}° (max {tilt_deg.max():5.1f}°)  yaw term {v['phi_yaw'][i:].mean():+.3f}  ΔΦ std {sh:.3f}")
print("\nSuccess diagnostics (whole episode):")
for k, v in sorted(S.items()):
    tilt_deg = np.degrees(np.arccos(np.clip(1 - (-v["phi_tilt"] / 0.25), -1, 1)))
    print(f"  {k:<30} chunks {len(v['phi'])-1:>3}  Φ0 {v['phi'][0]:+.3f}  max tilt {tilt_deg.max():5.1f}°  "
          f"min Φ {v['phi'].min():+.3f}")

# Plot: mean term trajectories aligned at the disturbance chunk
BLUE, ORANGE, INK2, GRID, SURFACE = "#2a78d6", "#eb6834", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "font.size": 10})
fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True)
L = 40
for ax, t, title in zip(axes, ["phi", "phi_xy", "phi_tilt", "phi_yaw"],
                        ["Φ (total)", "xy term (−2·dist)", "tilt term (−0.25·(1+ẑ·z))", "yaw term"]):
    for grp, c, name in [(F, ORANGE, f"Fail (n={len(F)})"), (S, BLUE, f"Success (n={len(S)})")]:
        for v in grp.values():
            y = v[t][(v["d0"] or 0):][:L]
            ax.plot(range(len(y)), y, color=c, alpha=0.18, lw=0.8)
        M = np.full((len(grp), L), np.nan)
        for j, v in enumerate(grp.values()):
            y = v[t][(v["d0"] or 0):][:L]
            M[j, :len(y)] = y
        ax.plot(range(L), np.nanmean(M, 0), color=c, lw=2.2, label=name)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Chunks after disturbance (8 steps each)")
axes[0].legend()
fig.suptitle("Shaping potential along v3 iter-40 approach replays (faint = episode, bold = mean while running)",
             fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT}/phi_traces.png", dpi=140)
print(f"\nplot: {OUT}/phi_traces.png")
