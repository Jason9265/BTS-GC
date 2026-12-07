"""
Generates IEEE GRSL Publication Figures (400-DPI PNG + Vector PDF, Okabe-Ito colorblind-safe palette)
directly from results/bts_gc_grsl_results.json. Zero hardcoded absolute paths.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "figure.dpi": 400,
    "pdf.fonttype": 42,
})


def save_both(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_dir / stem}.png & .pdf")


def main():
    parser = argparse.ArgumentParser(description="Plot IEEE GRSL figures from results JSON.")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "bts_gc_grsl_results.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "paper" / "figures")
    args = parser.parse_args()

    rev = json.loads(args.results.read_text(encoding="utf-8"))
    pairs = rev["pairs"]
    disj = rev["disjoint_hsi"]
    abl = rev["ablation_ladder"]
    gsens = rev["gamma_sensitivity"]

    # Fig 1: Universal Spectral Collapse & Boundary-Orthogonal Safeguard
    rep_keys = [
        ("OpenSARShip_LT__dofa_base", "DOFA-B\n(Ship 768D)"),
        ("OpenSARShip_LT__ssl4eo_s1", "SSL4EO-S1\n(Ship 2048D)"),
        ("OpenSARShip_LT__decur_sar", "DeCUR\n(Ship 2048D)"),
        ("MSTAR_SOC_LT__dofa_large", "DOFA-L\n(MSTAR 1024D)"),
        ("IndianPines_LT__hyperfree_base", "HyperFree\n(IP 768D)"),
        ("PaviaU_LT__hyperfree_base", "HyperFree\n(PaviaU 768D)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6))
    x = np.arange(len(rep_keys))
    w = 0.36

    top10 = [pairs[k]["anisotropy_raw"]["top10pct_var_pct"] for k, _ in rep_keys]
    eff_r = [
        pairs[k]["anisotropy_raw"]["effective_dim"] / pairs[k]["anisotropy_raw"]["ambient_dim"] * 100.0
        for k, _ in rep_keys
    ]
    axes[0].bar(x - w / 2, top10, w, color="#D55E00", alpha=0.90, label="Variance in Top-10% PCs (%)")
    axes[0].bar(x + w / 2, eff_r, w, color="#0072B2", alpha=0.90, label="Effective Rank Ratio $d_{\\mathrm{eff}}/D$ (%)")
    for xi, v1, v2 in zip(x, top10, eff_r):
        axes[0].text(xi - w / 2, v1 + 1.5, f"{v1:.1f}%", ha="center", fontsize=7.2)
        axes[0].text(xi + w / 2, v2 + 1.5, f"{v2:.2f}%", ha="center", fontsize=7.2, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in rep_keys])
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("(a) Universal Singular-Value Collapse Across 5 Frozen RSFMs")
    axes[0].legend(loc="center right", frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.32)

    bnd_pre = [abs(pairs[k]["diag"]["bnd_before_pct"]) for k, _ in rep_keys]
    bnd_post = [abs(pairs[k]["diag"]["bnd_after_pct"]) for k, _ in rep_keys]
    axes[1].bar(x - w / 2, bnd_pre, w, color="#E69F00", alpha=0.92, label="Naive Tangent CovTrans")
    axes[1].bar(x + w / 2, bnd_post, w, color="#009E73", alpha=0.92, label="BTS-GC ($P_{U_k^\\perp}$ Safeguard)")
    for xi, v1, v2 in zip(x, bnd_pre, bnd_post):
        axes[1].text(xi - w / 2, v1 + max(bnd_pre) * 0.03, f"{v1:.2f}%", ha="center", fontsize=7.2)
        axes[1].text(xi + w / 2, v2 + max(bnd_pre) * 0.03, f"{v2:.2f}%", ha="center", fontsize=7.2, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in rep_keys])
    axes[1].set_ylim(0, max(bnd_pre) * 1.24 + 0.5)
    axes[1].set_ylabel("Rival-Boundary Directed Variance (%)")
    axes[1].set_title("(b) Cross-Boundary Covariance Contamination on Sphere $S^{r-1}$")
    axes[1].legend(loc="upper left", frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.32)

    fig.tight_layout()
    save_both(fig, args.out_dir, "fig1_spectrum_collapse_multibackbone")

    # Fig 2: Cross-Domain Multi-Backbone Bar Comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    bar_methods = [
        ("Best Awais Oversampler (2-Layer MLP)", "BEST_AWAIS", "#CC79A7"),
        ("Full-Dim Emp. ZCA+LA (q=0)", "FullDim_ZCA_LA", "#E69F00"),
        ("Naive Tangent CovTrans (q=0)", "CV_Naive_Tangent", "#56B4E9"),
        ("BTS-GC-MGF (Proposed, q=0)", "TS_BOGC_MGF", "#009E73"),
        ("BTS-GC-Sample (Proposed, q=0)", "TS_BOGC_Sample", "#0072B2"),
    ]
    panels = [
        (
            axes[0],
            "(a) OpenSARShip-LT (Sentinel-1 Dual-Pol)",
            [
                (pairs["OpenSARShip_LT__dofa_base"], "DOFA-B"),
                (pairs["OpenSARShip_LT__dofa_large"], "DOFA-L"),
                (pairs["OpenSARShip_LT__ssl4eo_s1"], "SSL4EO"),
                (pairs["OpenSARShip_LT__decur_sar"], "DeCUR"),
            ],
        ),
        (
            axes[1],
            "(b) MSTAR-EOC1 ($17^\\circ \\rightarrow 30^\\circ$ Shift)",
            [
                (pairs["MSTAR_EOC1_30deg_LT__dofa_base"], "DOFA-B"),
                (pairs["MSTAR_EOC1_30deg_LT__dofa_large"], "DOFA-L"),
                (pairs["MSTAR_EOC1_30deg_LT__ssl4eo_s1"], "SSL4EO"),
                (pairs["MSTAR_EOC1_30deg_LT__decur_sar"], "DeCUR"),
            ],
        ),
        (
            axes[2],
            "(c) Spatially Disjoint HSI (Guard=7px)",
            [
                (disj["IndianPines_Disjoint__dofa_base"], "IP\nDOFA-B"),
                (disj["IndianPines_Disjoint__dofa_large"], "IP\nDOFA-L"),
                (disj["IndianPines_Disjoint__hyperfree_base"], "IP\nHyperFree"),
                (disj["PaviaU_Disjoint__hyperfree_base"], "PaviaU\nHyperFree"),
            ],
        ),
    ]

    bw = 0.155
    for ax, title, p_items in panels:
        xp = np.arange(len(p_items))
        all_vals = []
        for mi, (mlbl, mkey, col) in enumerate(bar_methods):
            means, stds = [], []
            for item, _ in p_items:
                ms = item["methods"]
                if mkey == "BEST_AWAIS":
                    ak = max(["Awais_SMOTE", "Awais_ADASYN", "Awais_SVMSMOTE"], key=lambda k: ms[k]["macro_f1_mean"])
                    means.append(ms[ak]["macro_f1_mean"])
                    stds.append(ms[ak]["macro_f1_std"])
                else:
                    means.append(ms[mkey]["macro_f1_mean"])
                    stds.append(ms[mkey]["macro_f1_std"])
            all_vals.extend(means)
            offset = (mi - 2.0) * bw
            ax.bar(xp + offset, means, bw, yerr=stds, capsize=2.0, color=col, alpha=0.92, label=mlbl, error_kw={"lw": 0.8})
        ax.set_xticks(xp)
        ax.set_xticklabels([lbl for _, lbl in p_items])
        ax.set_ylim(max(0.0, min(all_vals) - 8.0), min(100.0, max(all_vals) + 7.5))
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.32)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.05), fontsize=7.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, args.out_dir, "fig2_multibackbone_sar_hsi_comparison")

    # Fig 3: Tempered Exponent Sensitivity & De-Bundled Ablation
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3))
    gammas = gsens["gammas"]
    axes[0].plot(gammas, gsens["IP_HyperFree"], "-o", color="#009E73", lw=1.8, ms=4.5, label="Indian Pines (HyperFree)")
    axes[0].plot(gammas, gsens["EOC1_DOFA_L"], "-s", color="#0072B2", lw=1.8, ms=4.5, label="MSTAR-EOC1 $30^\\circ$ (DOFA-L)")
    axes[0].plot(gammas, gsens["OpenSARShip_DeCUR"], "-^", color="#D55E00", lw=1.8, ms=4.5, label="OpenSARShip-LT (DeCUR)")
    axes[0].axvline(0.70, color="#333333", linestyle="--", lw=1.1, label="Tempered $\\gamma = 0.70$")
    axes[0].set_xlabel("Tempered Whitening Exponent $\\gamma$")
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_title("(a) Tempered Whitening Exponent $\\gamma$")
    axes[0].legend(loc="best", fontsize=7.0, frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.32)

    deb = rev.get("ablation_debundled", abl)
    step_keys = [
        ("S1_Raw_Sphere_LA", "S1:Sphere"),
        ("S2_FullDim_EmpZCA_LA", "S2:FullZCA"),
        ("S3_ThinSVD_EmpZCA_LA", "S3:SubZCA"),
        ("S4_BaryTempered_Wiener_LA", "S4:+Bary/Wien"),
        ("S5_Balanced_Cosine_NoCov", "S5:+BalCos"),
        ("S7_BTS_GC_Linear_q0", "S7:BTS-GC"),
    ]
    xs = np.arange(len(step_keys))
    for ds_key, lbl, col, mk in [
        ("IndianPines_Disjoint_HyperFree", "IP-Disjoint (HyperFree)", "#009E73", "o"),
        ("MSTAR_EOC1_DOFAL", "EOC1-$30^\\circ$ (DOFA-L)", "#0072B2", "s"),
        ("OpenSARShip_DeCUR", "OpenSARShip (DeCUR)", "#D55E00", "^"),
    ]:
        ys = [deb[ds_key][sk]["macro_f1_mean"] for sk, _ in step_keys]
        axes[1].plot(xs, ys, f"-{mk}", color=col, lw=1.8, ms=4.5, label=lbl)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([sl for _, sl in step_keys], rotation=22, ha="right", fontsize=7.2)
    axes[1].set_ylabel("Macro-F1 (%, Fixed Linear $q=0$)")
    axes[1].set_title("(b) Unconfounded Additive Ablation ($q=0$)")
    axes[1].legend(loc="best", fontsize=7.0, frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.32)

    fig.tight_layout()
    save_both(fig, args.out_dir, "fig3_subspace_and_imbalance_sensitivity")


if __name__ == "__main__":
    main()
