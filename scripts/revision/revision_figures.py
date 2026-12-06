"""New figures of the revised manuscript (validation, network study, sensitivity, assimilation).

Same style as scripts/paper_charts.py. Writes docs/figures/revision/*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "docs" / "revision"
RT = ROOT / "data_revision" / "routing"
OUT = ROOT / "docs" / "figures" / "revision"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.4, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.45, "axes.axisbelow": True,
})
C = {"delhi": "#b2432f", "vellore": "#2f6f9f", "ink": "#222222", "grey": "#8a8a8a"}
PAL = ["#2f6f9f", "#b2432f", "#3f8a55", "#8a6d2f", "#6a5aa8", "#c07a2c", "#4c9ca0"]
MODES = {"walking": "Walk", "two_wheeler": "Two-wheeler", "auto": "Auto-rickshaw"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=450, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def tag(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=8, weight="bold", ha="right")


# ------------------------------------------------------------------ validation
def validation():
    v = json.loads((REV / "monitor_validation.json").read_text())["results"]
    seasons = [("winter_DJF", "Dec–Feb"), ("premonsoon_MAM", "Mar–May"), ("monsoon_JJAS", "Jun–Sep"), ("postmonsoon_ON", "Oct–Nov")]
    fields = [("raw", "CAMS", "#9a9a9a"), ("submitted_chain", "Submitted chain", C["delhi"]), ("bc_ds", "Revised", C["vellore"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.1))
    for ax, (pol, title) in zip(axes, (("delhi_pm2_5", "Delhi PM$_{2.5}$"), ("delhi_pm10", "Delhi PM$_{10}$"))):
        x = np.arange(len(seasons) + 1)
        w = 0.26
        for j, (f, lab, col) in enumerate(fields):
            vals = [v[pol]["season"][s][f]["nmb_pct"] for s, _ in seasons] + [v[pol][f]["nmb_pct"]]
            ax.bar(x + (j - 1) * w, vals, w, color=col, label=lab, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        obs = [v[pol]["season"][s]["raw"]["mean_obs"] for s, _ in seasons] + [v[pol]["raw"]["mean_obs"]]
        ax.set_xticks(x, [f"{lab}\n({o:.0f})" for lab, o in zip([s for _, s in seasons] + ["Year"], obs)])
        ax.set_ylabel("Normalized mean bias (%)")
        ax.set_title(title, pad=3)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=5.8)
    axes[1].text(0.99, 0.92, "(observed mean, µg m$^{-3}$)", transform=axes[1].transAxes, ha="right", fontsize=5.8)
    for i, a in enumerate(axes):
        tag(a, "ab"[i])
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_validation.png")


# ------------------------------------------------------------------ network study
def load_rows(city, mode, variant="revised"):
    d = json.loads((RT / f"{city}_{mode}_{variant}.json").read_text())
    R = d["rows"]
    get = lambda k: np.array([r[k] for r in R])  # noqa: E731
    return {k: get(k) for k in ("time", "conc", "exposure", "dose", "dose_l1", "cand_best")}


def network():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35))
    ls = {"walking": ":", "two_wheeler": "-", "auto": "--"}
    for city in ("delhi", "vellore"):
        for mode in MODES:
            f = RT / f"{city}_{mode}_revised.json"
            if not f.exists():
                continue
            a = load_rows(city, mode)
            Df, Tf = a["time"][:, 2], a["time"][:, 0]
            S = 100 * (1 - a["dose"][:, 2] / Df)
            dT = a["dose"][:, 0] - Tf
            xs = np.sort(S)
            axes[0].plot(xs, 1 - np.arange(xs.size) / xs.size, color=C[city], ls=ls[mode], lw=1.0,
                         label=f"{city.capitalize()} {MODES[mode].lower()}")
            m = S > 3
            xs = np.sort(dT[m])
            axes[1].plot(xs, np.arange(xs.size) / max(xs.size, 1), color=C[city], ls=ls[mode], lw=1.0)
    axes[0].axvline(3, color=C["grey"], lw=0.6)
    axes[0].set_xlim(0, 40)
    axes[0].set_xlabel("Saving of the exact dose-optimal route (%)")
    axes[0].set_ylabel("Share of trips with saving ≥ x")
    axes[0].set_title("Attainable saving", pad=3)
    axes[0].legend(loc="upper right", fontsize=5.5, handlelength=1.8)
    axes[1].set_xlim(0, 15)
    axes[1].set_xlabel("Extra travel time (min)")
    axes[1].set_ylabel("Cumulative share (trips with saving > 3%)")
    axes[1].set_title("Cost of the saving", pad=3)
    # baselines: extra dose over the dose-optimal route
    ax = axes[2]
    data, labels, cols = [], [], []
    for city in ("delhi", "vellore"):
        for mode in ("two_wheeler", "auto"):
            f = RT / f"{city}_{mode}_revised.json"
            if not f.exists():
                continue
            a = load_rows(city, mode)
            for base, nm in (("conc", "C"), ("exposure", "E"), ("time", "T")):
                data.append(100 * (a[base][:, 2] / a["dose"][:, 2] - 1))
                labels.append(f"{nm}")
                cols.append(C[city])
    if data:
        bp = ax.boxplot(data, whis=(10, 90), showfliers=False, widths=0.6, patch_artist=True,
                        medianprops={"color": "k", "lw": 0.8})
        for b, c in zip(bp["boxes"], cols):
            b.set_facecolor(c); b.set_alpha(0.55); b.set_lw(0.4)
        ax.set_xticks(np.arange(1, len(labels) + 1), labels)
        n = len(data) // 3
        for g in range(n):
            ax.axvline(3 * g + 3.5, color="#cccccc", lw=0.5)
        ax.set_ylabel("Extra dose over dose-optimal route (%)")
        ax.set_title("C conc.-min., E exp.-min., T fastest", pad=3)
        groups = [f"{c[:1].upper()} {m}" for c in ("delhi", "vellore") for m in ("2W", "auto")]
        for g, lab in enumerate(groups[:n]):
            ax.text(3 * g + 2, ax.get_ylim()[1] * 0.95, lab, ha="center", fontsize=5.8)
    for i, a in enumerate(axes):
        tag(a, "abc"[i])
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_network.png")


# ------------------------------------------------------------------ sensitivity
def sensitivity():
    files = sorted(REV.glob("sensitivity_*_two_wheeler.json"))
    if not files:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    for k, f in enumerate(files):
        d = json.loads(f.read_text())
        names = list(d["params"])
        city = d["city"]
        for ax, out in zip(axes, ("log_D_fast", "saving")):
            st = np.array(d["sobol"][out]["ST"])
            ci = np.array(d["sobol"][out]["ST_conf"])
            y = np.arange(len(names)) + (k - 0.5) * 0.38
            ax.barh(y, st, 0.36, xerr=ci, color=C[city], alpha=0.8, label=city.capitalize(),
                    error_kw={"lw": 0.5, "capsize": 1.2})
    axes[0].set_yticks(np.arange(len(names)), [json.loads(files[0].read_text())["params"][n][2] for n in names], fontsize=6)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Total Sobol index, log fastest-route dose")
    axes[1].set_xlabel("Total Sobol index, relative saving")
    axes[0].legend(loc="lower right", fontsize=6)
    for i, a in enumerate(axes):
        tag(a, "ab"[i], x=-0.01 if i else -0.45)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_sensitivity.png")


# ------------------------------------------------------------------ assimilation
def assimilation():
    d = json.loads((REV / "da_identical_twin.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4))
    cols = {"healthy": PAL[0], "mild_asthma": PAL[2], "moderate_asthma": PAL[3], "copd": PAL[1]}
    from matplotlib.lines import Line2D
    ax = axes[0]
    for r in d["runs"]:
        col = cols[r["phenotype"]]
        ax.errorbar(r["theta_true"], r["theta_final_mean"], yerr=r["theta_final_sd"], fmt="o", ms=3, color=col,
                    elinewidth=0.6, capsize=1.2)
        ax.plot(r["theta_true"], r["theta_prior"], marker="_", ms=7, color=col, mew=1.0, alpha=0.6)
    lim = [0.4, 4.2]
    ax.plot(lim, lim, color="k", lw=0.6, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"True sensitivity $\theta$")
    ax.set_ylabel("Estimate after 90 days")
    h = [Line2D([], [], color=c, marker="o", ls="", ms=3) for c in cols.values()]
    h += [Line2D([], [], color="grey", marker="_", ls="", ms=7), Line2D([], [], color="k", ls="--", lw=0.6)]
    ax.legend(h, ["healthy", "mild asthma", "mod.-severe asthma", "COPD"] + ["prior mean", "1:1"], fontsize=5.6, loc="upper left", ncol=2)
    ax = axes[1]
    for name, col in cols.items():
        r = next(x for x in d["runs"] if x["phenotype"] == name and x["deviation"] == 1.4 and x["seed"] % 2 == 0)
        t = np.arange(len(r["theta_trajectory"]))
        m, sd = np.array(r["theta_trajectory"]), np.array(r["theta_sd_trajectory"])
        ax.plot(t, m, color=col, lw=0.9)
        ax.fill_between(t, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.axhline(r["theta_true"], color=col, lw=0.6, ls=":")
    ax.set_xlabel("Day of assimilation (one FEV$_1$ reading per day)")
    ax.set_ylabel(r"$\theta$, mean $\pm$ 1 sd")
    for i, a in enumerate(axes):
        tag(a, "ab"[i])
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_assimilation.png")


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["validation", "network", "sensitivity", "assimilation"]):
        globals()[name]()
