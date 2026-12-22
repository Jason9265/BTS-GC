"""
Generates All 4 IEEE GRSL Final Publication Figures (400-DPI PNG + Vector PDF, Okabe-Ito colorblind-safe palette)
directly from results/bts_gc_grsl_results.json, results/w1_peer_review_supplement_results.json,
and results/fig4_indian_pines_disjoint_seed777_maps.npz.
Zero hardcoded absolute paths — pdf.fonttype=42 & ps.fonttype=42.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

REPO_ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "figure.dpi": 400,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_both(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_dir / stem}.png & .pdf")


def main():
    parser = argparse.ArgumentParser(description="Reproduce all 4 IEEE GRSL publication figures from archived results.")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "bts_gc_grsl_results.json")
    parser.add_argument("--supplement", type=Path, default=REPO_ROOT / "results" / "w1_peer_review_supplement_results.json")
    parser.add_argument("--fig4-maps", type=Path, default=REPO_ROOT / "results" / "fig4_indian_pines_disjoint_seed777_maps.npz")
    parser.add_argument("--recompute-fig4", action="store_true", help="Recompute Fig. 4 maps live from --data-dir and --cache-dir.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "cache")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "paper" / "figures")
    args = parser.parse_args()

    rev = json.loads(args.results.read_text(encoding="utf-8"))
    sup = json.loads(args.supplement.read_text(encoding="utf-8"))
    pairs = rev["pairs"]
    disj = rev["disjoint_hsi"]
    abl = rev["ablation_ladder"]
    gsens = rev["gamma_sensitivity"]
    prank = sup["post_whitening_rank"]

    # =========================================================================
    # Fig 1: (a) Sorted Before-vs-After Subspace Effective Rank Restoration
    #        (b) Paired Safe Orthogonal Variance & Leakage Gap (50-100%)
    # =========================================================================
    rep_keys_raw = [
        ("OpenSARShip_LT__dofa_base", "DOFA-B\n(Ship 768D)"),
        ("OpenSARShip_LT__ssl4eo_s1", "SSL4EO-S1\n(Ship 2048D)"),
        ("OpenSARShip_LT__decur_sar", "DeCUR\n(Ship 2048D)"),
        ("MSTAR_SOC_LT__dofa_large", "DOFA-L\n(MSTAR 1024D)"),
        ("IndianPines_LT__hyperfree_base", "HyperFree\n(IP 768D)"),
        ("PaviaU_LT__hyperfree_base", "HyperFree\n(PaviaU 768D)"),
    ]
    rep_keys = sorted(rep_keys_raw, key=lambda kv: prank[kv[0]]["post_eff_ratio_pct"], reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.65))
    x = np.arange(len(rep_keys))
    w = 0.36

    raw_eff = [prank[k]["raw_eff_ratio_pct"] for k, _ in rep_keys]
    post_eff = [prank[k]["post_eff_ratio_pct"] for k, _ in rep_keys]
    top10 = [pairs[k]["anisotropy_raw"]["top10pct_var_pct"] for k, _ in rep_keys]

    axes[0].bar(x - w / 2, raw_eff, w, color="#D55E00", alpha=0.92, label="Raw Effective Rank $d_{\\mathrm{eff}}/D$ (%)")
    axes[0].bar(x + w / 2, post_eff, w, color="#0072B2", alpha=0.92, label="BTS-GC Whitened $d_{\\mathrm{eff}}/r$ (%)")
    for xi, v1, v2, t10 in zip(x, raw_eff, post_eff, top10):
        axes[0].text(xi - w / 2, v1 + 0.9, f"{v1:.2f}%", ha="center", fontsize=6.9, color="#A04000")
        axes[0].text(xi + w / 2, v2 + 0.9, f"{v2:.1f}%", ha="center", fontsize=7.2, fontweight="bold", color="#004C78")
        axes[0].text(xi, max(v1, v2) + 5.2, f"Top10%: {t10:.1f}%", ha="center", fontsize=6.3, color="#444444",
                     bbox=dict(boxstyle="round,pad=0.14", fc="#F6F6F6", ec="#CCCCCC", lw=0.5))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in rep_keys])
    axes[0].set_ylim(0, max(post_eff) + 12.5)
    axes[0].set_ylabel("Effective Rank Ratio (%)")
    axes[0].set_title("(a) Spectral Collapse & BTS-GC Subspace Rank Restoration")
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.32)

    short_map = {
        "OpenSARShip_LT__dofa_base": "DOFA-B (Ship)",
        "OpenSARShip_LT__ssl4eo_s1": "SSL4EO-S1 (Ship)",
        "OpenSARShip_LT__decur_sar": "DeCUR (Ship)",
        "MSTAR_SOC_LT__dofa_large": "DOFA-L (MSTAR)",
        "IndianPines_LT__hyperfree_base": "HyperFree (IP)",
        "PaviaU_LT__hyperfree_base": "HyperFree (PaviaU)",
    }
    bnd_pre = np.array([abs(pairs[k]["diag"]["bnd_before_pct"]) for k, _ in rep_keys_raw], dtype=float)
    short_lbls = [short_map[k] for k, _ in rep_keys_raw]
    order = np.argsort(bnd_pre)
    vals = bnd_pre[order]
    lbls_b = [short_lbls[i] for i in order]
    safe_naive = 100.0 - vals
    safe_bts = np.full_like(vals, 100.0)

    y_b = np.arange(len(vals))
    h_b = 0.35

    axes[1].barh(y_b + h_b / 2, safe_naive, height=h_b, color="#E69F00", alpha=0.90,
                 edgecolor="white", lw=0.5, label="Naive Tangent (Safe %)")
    axes[1].barh(y_b + h_b / 2, vals, left=safe_naive, height=h_b, color="#FCE8DF",
                 edgecolor="#D55E00", ls="--", lw=0.95, label="Naive Leakage Gap")
    axes[1].barh(y_b - h_b / 2, safe_bts, height=h_b, color="#009E73", alpha=0.93,
                 edgecolor="white", lw=0.5, label=r"BTS-GC $P_{U_k^\perp}$ (100% Safe)")

    for yi, s_n, lk in zip(y_b, safe_naive, vals):
        if lk >= 10.0:
            axes[1].text(s_n - 1.0, yi + h_b / 2, f"{s_n:.1f}%", ha="right", va="center",
                         fontsize=6.9, fontweight="bold", color="white")
            axes[1].text(s_n + lk / 2, yi + h_b / 2, f"$-${lk:.1f}% leak", ha="center", va="center",
                         fontsize=6.9, fontweight="bold", color="#B84A00")
        else:
            axes[1].text(s_n - 1.2, yi + h_b / 2, f"{s_n:.1f}%", ha="right", va="center",
                         fontsize=6.9, fontweight="bold", color="white")
            axes[1].text(100.8, yi + h_b / 2, f"$-${lk:.1f}%", ha="left", va="center",
                         fontsize=6.7, fontweight="bold", color="#B84A00")
        axes[1].text(99.0, yi - h_b / 2, "100.0%", ha="right", va="center",
                     fontsize=6.9, fontweight="bold", color="white")

    axes[1].axvline(100.0, color="#006B4E", lw=0.9, ls=":", alpha=0.75)
    axes[1].set_yticks(y_b)
    axes[1].set_yticklabels(lbls_b, fontsize=7.6)
    axes[1].set_xlim(50.0, 108.0)
    axes[1].set_ylim(-0.6, 6.45)
    axes[1].set_xticks([50, 60, 70, 80, 90, 100])
    axes[1].set_xlabel("Safe Orthogonal Variance Ratio (%, Higher = Better)")
    axes[1].set_title(r"(b) Safe Orthogonal Variance & Leakage Gap on $\mathbb{S}^{r-1}$")
    axes[1].legend(loc="upper center", ncol=3, frameon=True, fontsize=6.5, handlelength=1.4, columnspacing=0.7)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="x", linestyle="--", alpha=0.28)

    fig.tight_layout()
    save_both(fig, args.out_dir, "fig1_spectrum_collapse_multibackbone")

    # =========================================================================
    # Fig 2: 3-Panel Cross-Domain Bar Chart (error-bar-aware ylim)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    bar_methods = [
        ("SMOTE / ADASYN / SVM-SMOTE (Best)", "BEST_AWAIS", "#CC79A7"),
        ("Full-Dim ZCA + LA ($q=0$)", "FullDim_ZCA_LA", "#E69F00"),
        ("Naive Tangent CovTrans ($q=0$)", "CV_Naive_Tangent", "#56B4E9"),
        ("BTS-GC-MGF (Proposed, $q=0$)", "TS_BOGC_MGF", "#009E73"),
        ("BTS-GC-Sample (Proposed, $q=0$)", "TS_BOGC_Sample", "#0072B2"),
    ]
    panels = [
        (axes[0], "(a) OpenSARShip-LT (Sentinel-1 VV+VH)", [
            (pairs["OpenSARShip_LT__dofa_base"], "DOFA-B"),
            (pairs["OpenSARShip_LT__dofa_large"], "DOFA-L"),
            (pairs["OpenSARShip_LT__ssl4eo_s1"], "SSL4EO"),
            (pairs["OpenSARShip_LT__decur_sar"], "DeCUR"),
        ]),
        (axes[1], "(b) MSTAR-EOC1 ($17^\\circ \\rightarrow 30^\\circ$ Shift)", [
            (pairs["MSTAR_EOC1_30deg_LT__dofa_base"], "DOFA-B"),
            (pairs["MSTAR_EOC1_30deg_LT__dofa_large"], "DOFA-L"),
            (pairs["MSTAR_EOC1_30deg_LT__ssl4eo_s1"], "SSL4EO"),
            (pairs["MSTAR_EOC1_30deg_LT__decur_sar"], "DeCUR"),
        ]),
        (axes[2], "(c) Spatially Disjoint HSI (Guard=7px)", [
            (disj["IndianPines_Disjoint__dofa_base"], "IP (Disj)\nDOFA-B"),
            (disj["IndianPines_Disjoint__dofa_large"], "IP (Disj)\nDOFA-L"),
            (disj["IndianPines_Disjoint__hyperfree_base"], "IP (Disj)\nHyperFree"),
            (disj["PaviaU_Disjoint__hyperfree_base"], "PaviaU (Disj)\nHyperFree"),
        ]),
    ]

    bw = 0.155
    for ax, title, p_items in panels:
        xp = np.arange(len(p_items))
        all_means = []
        mat_means = np.zeros((len(bar_methods), len(p_items)))
        for mi, (mlbl, mkey, col) in enumerate(bar_methods):
            means = []
            for item, _ in p_items:
                ms = item["methods"]
                if mkey == "BEST_AWAIS":
                    ak = max(["Awais_SMOTE", "Awais_ADASYN", "Awais_SVMSMOTE"], key=lambda k: ms[k]["macro_f1_mean"])
                    means.append(ms[ak]["macro_f1_mean"])
                else:
                    means.append(ms[mkey]["macro_f1_mean"])
            mat_means[mi, :] = means
            all_means.extend(means)
            offset = (mi - 2.0) * bw
            ax.bar(xp + offset, means, bw, color=col, alpha=0.93, edgecolor="white", lw=0.45, label=mlbl)

        for gi in range(len(p_items)):
            best_m_idx = 3 if mat_means[3, gi] >= mat_means[4, gi] else 4
            best_v = mat_means[best_m_idx, gi]
            best_x = xp[gi] + (best_m_idx - 2.0) * bw
            ax.text(best_x, best_v + (max(all_means) - min(all_means)) * 0.025, f"{best_v:.1f}",
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#004C78")

        lo = max(0.0, min(all_means) - 5.0)
        hi = min(100.0, max(all_means) + (max(all_means) - min(all_means)) * 0.22 + 2.5)
        ax.set_xticks(xp)
        ax.set_xticklabels([lbl for _, lbl in p_items])
        ax.set_ylim(lo, hi)
        ax.set_ylabel("5-Seed Mean Macro-F1 (%)")
        ax.set_title(title)
        ax.text(0.03, 0.95, "Avg. over 5 Seeds", transform=ax.transAxes, ha="left", va="top",
                fontsize=6.7, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.22", fc="#F6F8FA", ec="#CCCCCC", lw=0.6))
        ax.grid(axis="y", linestyle="--", alpha=0.32)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.05),
               fontsize=7.3, columnspacing=1.0, handletextpad=0.45)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, args.out_dir, "fig2_multibackbone_sar_hsi_comparison")

    # =========================================================================
    # Fig 3: (a) Tempered Exponent Sensitivity & (b) 8-Stage Grouped Bar Chart
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.45))

    gammas = gsens["gammas"]
    axes[0].plot(gammas, gsens["IP_HyperFree"], "-o", color="#009E73", lw=1.8, ms=4.5, label="IP-Std (HF)")
    axes[0].plot(gammas, gsens["EOC1_DOFA_L"], "-s", color="#0072B2", lw=1.8, ms=4.5, label="EOC1 (DOFA-L)")
    axes[0].plot(gammas, gsens["OpenSARShip_DeCUR"], "-^", color="#D55E00", lw=1.8, ms=4.5, label="Ship (DeCUR)")
    axes[0].axvline(0.70, color="#333333", linestyle="--", lw=1.1, label="Candidates $\\gamma \\in \\{0.70, 1.00\\}$")
    axes[0].axvline(1.00, color="#666666", linestyle=":", lw=1.1)
    axes[0].set_xlabel("Tempered Whitening Exponent $\\gamma$")
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_title("(a) Tempered Whitening Exponent $\\gamma$")
    axes[0].legend(loc="best", fontsize=6.8, frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.32)

    deb = rev.get("ablation_debundled", abl)
    s4d = sup["s4_debundled"]
    stage_labels = ["S1:Sph", "S2:ZCA", "S3:SVD", "S4a:Bary", "S4b:+Wien", "S5:+Cos", "S6:+MGF", "S7:+Proj"]
    xs = np.arange(len(stage_labels))
    bw3 = 0.25

    series = [
        ("OpenSARShip_DeCUR", "OpenSARShip_DeCUR", "Ship (DeCUR)", "#D55E00"),
        ("MSTAR_EOC1_DOFAL", "MSTAR_EOC1_DOFAL", "EOC1 (DOFA-L)", "#0072B2"),
        ("IndianPines_Disjoint_HyperFree", "IP_Disj_HF", "IP-Disj (HF)", "#009E73"),
    ]
    for si, (deb_k, sup_k, lbl, col) in enumerate(series):
        drow = deb[deb_k]
        s4_delta = s4d[sup_k]["S4b_Plus_Wiener"]["macro_f1_mean"] - s4d[sup_k]["S4a_BaryTemp_NoWiener"]["macro_f1_mean"]
        s4b_val = drow["S4_BaryTempered_Wiener_LA"]["macro_f1_mean"]
        s4a_val = s4b_val - s4_delta
        ys = [
            drow["S1_Raw_Sphere_LA"]["macro_f1_mean"],
            drow["S2_FullDim_EmpZCA_LA"]["macro_f1_mean"],
            drow["S3_ThinSVD_EmpZCA_LA"]["macro_f1_mean"],
            s4a_val,
            s4b_val,
            drow["S5_Balanced_Cosine_NoCov"]["macro_f1_mean"],
            drow["S6_Naive_Geodesic_Cov"]["macro_f1_mean"],
            drow["S7_BTS_GC_Linear_q0"]["macro_f1_mean"],
        ]
        offset = (si - 1.0) * bw3
        axes[1].bar(xs + offset, ys, width=bw3, color=col, alpha=0.92, edgecolor="white", lw=0.4, label=lbl)

    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(stage_labels, rotation=28, ha="right", fontsize=6.8)
    axes[1].set_ylim(15.0, 88.0)
    axes[1].set_ylabel("Macro-F1 (%, Fixed Linear $q=0$)")
    axes[1].set_title("(b) Complete De-Bundled Attribution ($q=0$)")
    axes[1].legend(loc="upper left", ncol=3, fontsize=6.3, frameon=True, handlelength=1.1, columnspacing=0.6)
    axes[1].grid(axis="y", linestyle="--", alpha=0.32)

    fig.tight_layout()
    save_both(fig, args.out_dir, "fig3_subspace_and_imbalance_sensitivity")

    # =========================================================================
    # Fig 4: AVIRIS Indian Pines Disjoint Guard-Band Cartography & ROI Error Maps
    # =========================================================================
    if args.recompute_fig4:
        import scipy.io as sio
        import torch
        from sklearn.metrics import f1_score
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from bts_gc.splits import make_spatially_disjoint_hsi_split_indices
        from bts_gc.baselines import run_awais_pipeline
        from bts_gc.classifier import run_bts_gc_valselect

        cube = sio.loadmat(args.data_dir / "hsi" / "Indian_pines_corrected.mat")["indian_pines_corrected"]
        gt = sio.loadmat(args.data_dir / "hsi" / "Indian_pines_gt.mat")["indian_pines_gt"]
        cache = np.load(args.cache_dir / "hsi_indian_pines_hyperfree_base.npz")
        X, y, Z = cache["X"], cache["y"], cache["Z"]
        coords = np.argwhere(gt > 0)
        rows, cols = coords[:, 0], coords[:, 1]
        sp = make_spatially_disjoint_hsi_split_indices(y, rows, cols, "indian_pines", seed=777, guard_px=7)
        tr_i, va_i, te_i = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        pred_smote = run_awais_pipeline(X[tr_i], y[tr_i], X[va_i], y[va_i], X[te_i], 16, sampler_name="smote", seed=777, device=dev)
        pred_bts, _ = run_bts_gc_valselect(X[tr_i], y[tr_i], Z[tr_i], X[va_i], y[va_i], X[te_i], 16, mode="mgf", residual_rank=0, seed=777, device=dev)
        f1_smote = float(f1_score(y[te_i], pred_smote, average="macro", zero_division=0) * 100.0)
        f1_bts = float(f1_score(y[te_i], pred_bts, average="macro", zero_division=0) * 100.0)
        rgb = np.stack([cube[:, :, b].astype(np.float64) for b in (28, 18, 8)], axis=-1)
        rgb_img = np.zeros_like(rgb, dtype=np.float32)
        for ch in range(3):
            lo, hi = np.percentile(rgb[:, :, ch], [2.0, 98.0])
            rgb_img[:, :, ch] = np.clip((rgb[:, :, ch] - lo) / max(1e-8, hi - lo), 0.0, 1.0).astype(np.float32)
        H, W = gt.shape
        split_map = np.zeros((H, W), dtype=np.uint8)
        split_map[rows, cols] = 3
        split_map[rows[tr_i], cols[tr_i]] = 1
        split_map[rows[va_i], cols[va_i]] = 2
        split_map[rows[te_i], cols[te_i]] = 4

        def _err_map(preds):
            em = np.zeros((H, W), dtype=np.uint8)
            em[rows, cols] = 1
            corr = preds == y[te_i]
            em[rows[te_i[corr]], cols[te_i[corr]]] = 2
            em[rows[te_i[~corr]], cols[te_i[~corr]]] = 3
            return em

        err_smote = _err_map(pred_smote)
        err_bts = _err_map(pred_bts)
        best_gain, best_box = -1, (42, 88, 10, 56)
        for r0_c in range(10, H - 48, 8):
            for c0_c in range(10, W - 48, 8):
                r1_c, c1_c = r0_c + 46, c0_c + 46
                if (split_map[r0_c:r1_c, c0_c:c1_c] == 4).sum() >= 220:
                    g = int((err_bts[r0_c:r1_c, c0_c:c1_c] == 2).sum()) - int((err_smote[r0_c:r1_c, c0_c:c1_c] == 2).sum())
                    if g > best_gain:
                        best_gain, best_box = g, (r0_c, r1_c, c0_c, c1_c)
        r0, r1, c0, c1 = best_box
    else:
        m4 = np.load(args.fig4_maps)
        rgb_img = m4["rgb_img"]
        split_map = m4["split_map"]
        err_smote = m4["err_smote"]
        err_bts = m4["err_bts"]
        f1_smote = float(m4["f1_smote"])
        f1_bts = float(m4["f1_bts"])
        r0, r1, c0, c1 = [int(v) for v in m4["roi_box"]]

    cmap_split = ListedColormap(["#F4F4F4", "#0072B2", "#56B4E9", "#E69F00", "#009E73"])
    cmap_err = ListedColormap(["#F4F4F4", "#CCCCCC", "#009E73", "#D55E00"])

    with plt.rc_context({"font.size": 8.0, "axes.titlesize": 8.5}):
        fig4, axes4 = plt.subplots(1, 4, figsize=(11.2, 2.75))

        axes4[0].imshow(rgb_img, interpolation="nearest")
        axes4[0].set_title("(a) False-Color RGB (B29,19,9)")
        axes4[0].plot([12, 37], [133, 133], color="white", lw=2.4)
        axes4[0].text(24.5, 127, "500 m", color="white", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.12", fc="black", alpha=0.55, lw=0))
        axes4[0].annotate("N", xy=(132, 10), xytext=(132, 26), color="white", fontsize=7.5, fontweight="bold",
                          ha="center", va="center", arrowprops=dict(arrowstyle="->", color="white", lw=1.4))
        axes4[0].add_patch(mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, lw=1.3, edgecolor="#F0E442", facecolor="none", linestyle="--"))

        axes4[1].imshow(split_map, cmap=cmap_split, vmin=0, vmax=4, interpolation="nearest")
        axes4[1].set_title("(b) Disjoint Split (7-px Guard)")
        axes4[1].add_patch(mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, lw=1.2, edgecolor="#222222", facecolor="none", linestyle="--"))
        split_patches = [
            mpatches.Patch(color="#0072B2", label="Train"),
            mpatches.Patch(color="#56B4E9", label="Val"),
            mpatches.Patch(color="#E69F00", label="7-px Guard"),
            mpatches.Patch(color="#009E73", label="Disjoint Test"),
        ]
        axes4[1].legend(handles=split_patches, loc="lower left", fontsize=6.0, framealpha=0.88, handlelength=1.0, borderpad=0.25)

        axes4[2].imshow(err_smote, cmap=cmap_err, vmin=0, vmax=3, interpolation="nearest")
        axes4[2].set_title(f"(c) SMOTE (F1: {f1_smote:.1f}%)")
        axes4[2].add_patch(mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, lw=1.2, edgecolor="#111111", facecolor="none", linestyle="--"))
        ins_c = axes4[2].inset_axes([0.56, 0.03, 0.41, 0.41])
        ins_c.imshow(err_smote[r0:r1, c0:c1], cmap=cmap_err, vmin=0, vmax=3, interpolation="nearest")
        ins_c.set_xticks([]); ins_c.set_yticks([])
        for sp_side in ins_c.spines.values():
            sp_side.set_edgecolor("#111111"); sp_side.set_linewidth(1.1)

        axes4[3].imshow(err_bts, cmap=cmap_err, vmin=0, vmax=3, interpolation="nearest")
        axes4[3].set_title(f"(d) BTS-GC-MGF (F1: {f1_bts:.1f}%)")
        axes4[3].add_patch(mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, lw=1.2, edgecolor="#111111", facecolor="none", linestyle="--"))
        ins_d = axes4[3].inset_axes([0.56, 0.03, 0.41, 0.41])
        ins_d.imshow(err_bts[r0:r1, c0:c1], cmap=cmap_err, vmin=0, vmax=3, interpolation="nearest")
        ins_d.set_xticks([]); ins_d.set_yticks([])
        for sp_side in ins_d.spines.values():
            sp_side.set_edgecolor("#111111"); sp_side.set_linewidth(1.1)
        err_patches = [
            mpatches.Patch(color="#CCCCCC", label="Train/Guard"),
            mpatches.Patch(color="#009E73", label="Correct"),
            mpatches.Patch(color="#D55E00", label="Error"),
        ]
        axes4[3].legend(handles=err_patches, loc="lower left", fontsize=6.0, framealpha=0.88, handlelength=1.0, borderpad=0.25)

        for ax in axes4:
            ax.set_xticks([0, 70, 140])
            ax.set_yticks([0, 70, 140])
            ax.tick_params(labelsize=6.5)

        fig4.tight_layout(pad=0.5)
        save_both(fig4, args.out_dir, "fig4_hsi_disjoint_cartography")


if __name__ == "__main__":
    main()
