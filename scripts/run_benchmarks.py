"""
Reproduces Table I (Cross-Domain Multi-Backbone Long-Tail Classification) and
Table II (8-Stage De-Bundled Additive Ablation) over 5 fixed seeds {42, 1024, 2025, 2026, 777}.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from scipy.stats import ttest_rel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bts_gc import (
    SEEDS,
    TemperedSubspaceWhitener,
    anisotropy_diagnostics,
    build_geodesic_covariances,
    evaluate_longtail,
    fit_single_bts_mgf,
    make_exponential_longtail_split,
    make_natural_fraction_split,
    make_opensarship_lt_split,
    make_spatially_disjoint_hsi_split,
    run_awais_pipeline,
    run_bts_gc_valselect,
    run_fecam_baseline,
    run_ts_bogc,
)
from bts_gc.extractors import get_hsi_coords


def evaluate_pair(split_fn, many_t: int, few_t: int, device: str) -> Dict:
    methods = [
        "Awais_Base",
        "Awais_SMOTE",
        "Awais_ADASYN",
        "Awais_SVMSMOTE",
        "FeCAM",
        "LIFT_Sphere_LA",
        "FullDim_ZCA_LA",
        "CV_Naive_Tangent",
        "TS_BOGC_MGF",
        "TS_BOGC_Sample",
    ]
    recs = {m: [] for m in methods}
    times = {m: [] for m in methods}
    aniso_raw = None
    diag_info = {}

    for si, seed in enumerate(SEEDS):
        X_tr, y_tr, Z_tr, X_va, y_va, _, X_te, y_te, _ = split_fn(seed)
        n_cls = len(np.unique(np.concatenate([y_tr, y_te])))
        tr_cnts = {int(c): int((y_tr == c).sum()) for c in range(n_cls)}
        if si == 0:
            aniso_raw = anisotropy_diagnostics(X_tr)

        for mk, smp in [
            ("Awais_Base", "none"),
            ("Awais_SMOTE", "smote"),
            ("Awais_ADASYN", "adasyn"),
            ("Awais_SVMSMOTE", "svmsmote"),
        ]:
            t0 = time.perf_counter()
            pr = run_awais_pipeline(X_tr, y_tr, X_va, y_va, X_te, n_cls, sampler_name=smp, seed=seed, device=device)
            times[mk].append(time.perf_counter() - t0)
            recs[mk].append(evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t))

        t0 = time.perf_counter()
        pr = run_fecam_baseline(X_tr, y_tr, X_te, n_cls)
        times["FeCAM"].append(time.perf_counter() - t0)
        recs["FeCAM"].append(evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t))

        t0 = time.perf_counter()
        pr, _ = run_ts_bogc(
            X_tr, y_tr, None, X_va, y_va, X_te, n_cls,
            r_max=384, gamma=0.0, barycenter_origin=False, use_deconf=False, mode="la_only", seed=seed, device=device,
        )
        times["LIFT_Sphere_LA"].append(time.perf_counter() - t0)
        recs["LIFT_Sphere_LA"].append(evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t))

        t0 = time.perf_counter()
        pr, _ = run_ts_bogc(
            X_tr, y_tr, None, X_va, y_va, X_te, n_cls,
            r_max=None, gamma=1.0, barycenter_origin=False, use_deconf=False, mode="la_only", seed=seed, device=device,
        )
        times["FullDim_ZCA_LA"].append(time.perf_counter() - t0)
        recs["FullDim_ZCA_LA"].append(evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t))

        t0 = time.perf_counter()
        pr, dg = run_ts_bogc(
            X_tr, y_tr, None, X_va, y_va, X_te, n_cls,
            r_max=384, gamma=1.0, barycenter_origin=False, use_deconf=False, orth_proj=False,
            mode="exact_sample", seed=seed, device=device,
        )
        times["CV_Naive_Tangent"].append(time.perf_counter() - t0)
        recs["CV_Naive_Tangent"].append(evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t))
        if si == 0:
            diag_info["bnd_before_pct"] = dg["tail_boundary_energy_before_pct"]
            diag_info["bnd_after_pct"] = 0.0

        for mk, mode_s in [("TS_BOGC_MGF", "mgf"), ("TS_BOGC_Sample", "sample")]:
            t0 = time.perf_counter()
            pr, _ = run_bts_gc_valselect(
                X_tr, y_tr, Z_tr, X_va, y_va, X_te, n_cls, mode=mode_s, residual_rank=0, seed=seed, device=device
            )
            times[mk].append(time.perf_counter() - t0)
            recs[mk].append(evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t))

    summary = {}
    zca_f1s = np.array([x["macro_f1"] for x in recs["FullDim_ZCA_LA"]])
    aw_best_key = max(
        ["Awais_SMOTE", "Awais_ADASYN", "Awais_SVMSMOTE"],
        key=lambda k: np.mean([x["macro_f1"] for x in recs[k]]),
    )
    aw_f1s = np.array([x["macro_f1"] for x in recs[aw_best_key]])

    for m in methods:
        f1s = np.array([x["macro_f1"] for x in recs[m]])
        tf1s = np.array([x["tail_f1"] for x in recs[m]])
        hf1s = np.array([x["head_f1"] for x in recs[m]])
        oas = np.array([x["oa"] for x in recs[m]])
        _, p_aw = ttest_rel(f1s, aw_f1s) if not np.allclose(f1s, aw_f1s) else (0.0, 1.0)
        _, p_zca = ttest_rel(f1s, zca_f1s) if not np.allclose(f1s, zca_f1s) else (0.0, 1.0)
        summary[m] = {
            "macro_f1_mean": float(f1s.mean()),
            "macro_f1_std": float(f1s.std(ddof=1)),
            "tail_f1_mean": float(np.nanmean(tf1s)),
            "tail_f1_std": float(np.nanstd(tf1s, ddof=1)),
            "head_f1_mean": float(np.nanmean(hf1s)),
            "oa_mean": float(oas.mean()),
            "time_sec": float(np.mean(times[m])),
            "p_vs_best_awais": float(p_aw),
            "p_vs_fulldim_zca": float(p_zca),
        }
    return {"anisotropy_raw": aniso_raw, "diag": diag_info, "methods": summary}


def main():
    parser = argparse.ArgumentParser(description="Run 5-seed BTS-GC benchmarks, 8-stage ablations, and sensitivity sweeps.")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "cache")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "bts_gc_grsl_results.json")
    parser.add_argument("--supplement-out", type=Path, default=REPO_ROOT / "results" / "w1_peer_review_supplement_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ip_rows, ip_cols = get_hsi_coords("indian_pines", data_dir=args.data_dir)
    pu_rows, pu_cols = get_hsi_coords("paviau", data_dir=args.data_dir)

    pairs, disj = {}, {}
    for bb in ["dofa_base", "dofa_large", "ssl4eo_s1", "decur_sar"]:
        ds = np.load(args.cache_dir / f"sar_opensarship_{bb}.npz")
        pairs[f"OpenSARShip_LT__{bb}"] = evaluate_pair(
            lambda s, d=ds: make_opensarship_lt_split(d["X"], d["y"], d["Z"], s), 100, 30, device
        )
        dc = np.load(args.cache_dir / f"sar_soc_{bb}.npz")
        pairs[f"MSTAR_SOC_LT__{bb}"] = evaluate_pair(
            lambda s, d=dc: make_exponential_longtail_split(
                d["X_train"], d["y_train"], d["Z_train"], 220, 50.0, 15, s,
                preset_test=(d["X_test"], d["y_test"], d["Z_test"]),
            ), 70, 20, device,
        )
        de = np.load(args.cache_dir / f"sar_eoc1_{bb}.npz")
        pairs[f"MSTAR_EOC1_30deg_LT__{bb}"] = evaluate_pair(
            lambda s, d=de: make_exponential_longtail_split(
                d["X_train"], d["y_train"], d["Z_train"], 240, 30.0, 15, s,
                preset_test=(d["X_test"], d["y_test"], d["Z_test"]),
            ), 80, 25, device,
        )

    for bb in ["dofa_base", "dofa_large", "hyperfree_base"]:
        dip = np.load(args.cache_dir / f"hsi_indian_pines_{bb}.npz")
        pairs[f"IndianPines_LT__{bb}"] = evaluate_pair(
            lambda s, d=dip: make_natural_fraction_split(d["X"], d["y"], d["Z"], 0.10, 0.08, s), 80, 25, device
        )
        disj[f"IndianPines_Disjoint__{bb}"] = evaluate_pair(
            lambda s, d=dip: make_spatially_disjoint_hsi_split(
                d["X"], d["y"], d["Z"], ip_rows, ip_cols, "indian_pines", s, 7
            ), 80, 25, device,
        )
        dpu = np.load(args.cache_dir / f"hsi_paviau_{bb}.npz")
        pairs[f"PaviaU_LT__{bb}"] = evaluate_pair(
            lambda s, d=dpu: make_exponential_longtail_split(d["X"], d["y"], d["Z"], 250, 50.0, 20, s), 80, 25, device
        )
        disj[f"PaviaU_Disjoint__{bb}"] = evaluate_pair(
            lambda s, d=dpu: make_spatially_disjoint_hsi_split(
                d["X"], d["y"], d["Z"], pu_rows, pu_cols, "paviau", s, 7
            ), 80, 25, device,
        )

    # De-bundled 8-stage ablation (Table II & Fig. 3b) + 5-seed gamma sensitivity (Fig. 3a) + post-whitening rank (Fig. 1a)
    abl_specs = [
        ("OpenSARShip_DeCUR", "OpenSARShip_DeCUR",
         lambda s, d=np.load(args.cache_dir / "sar_opensarship_decur_sar.npz"): make_opensarship_lt_split(d["X"], d["y"], d["Z"], s), 100, 30),
        ("MSTAR_EOC1_DOFAL", "MSTAR_EOC1_DOFAL",
         lambda s, d=np.load(args.cache_dir / "sar_eoc1_dofa_large.npz"): make_exponential_longtail_split(
             d["X_train"], d["y_train"], d["Z_train"], 240, 30.0, 15, s, preset_test=(d["X_test"], d["y_test"], d["Z_test"])
         ), 80, 25),
        ("IndianPines_HyperFree", "IP_Std_HF",
         lambda s, d=np.load(args.cache_dir / "hsi_indian_pines_hyperfree_base.npz"): make_natural_fraction_split(d["X"], d["y"], d["Z"], 0.10, 0.08, s), 80, 25),
        ("IndianPines_Disjoint_HyperFree", "IP_Disj_HF",
         lambda s, d=np.load(args.cache_dir / "hsi_indian_pines_hyperfree_base.npz"): make_spatially_disjoint_hsi_split(
             d["X"], d["y"], d["Z"], ip_rows, ip_cols, "indian_pines", s, 7
         ), 80, 25),
    ]

    ablation_debundled, s4_debundled = {}, {}
    for bname, sup_name, sfn, many_t, few_t in abl_specs:
        ablation_debundled[bname] = {}
        for stg, cfg in [
            ("S1_Raw_Sphere_LA", dict(r_max=384, gamma=0.0, barycenter_origin=False, use_deconf=False, mode="la_only")),
            ("S2_FullDim_EmpZCA_LA", dict(r_max=None, gamma=1.0, barycenter_origin=False, use_deconf=False, mode="la_only")),
            ("S3_ThinSVD_EmpZCA_LA", dict(r_max=384, gamma=1.0, barycenter_origin=False, use_deconf=False, mode="la_only")),
            ("S4_BaryTempered_Wiener_LA", dict(r_max=384, gamma=0.70, barycenter_origin=True, use_deconf=True, mode="la_only")),
        ]:
            f1s, tf1s = [], []
            for seed in SEEDS:
                X_tr, y_tr, Z_tr, X_va, y_va, _, X_te, y_te, _ = sfn(seed)
                n_cls = len(np.unique(np.concatenate([y_tr, y_te])))
                tr_cnts = {int(c): int((y_tr == c).sum()) for c in range(n_cls)}
                pr, _ = run_ts_bogc(X_tr, y_tr, Z_tr, X_va, y_va, X_te, n_cls, seed=seed, device=device, **cfg)
                ev = evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t)
                f1s.append(ev["macro_f1"]); tf1s.append(ev["tail_f1"])
            ablation_debundled[bname][stg] = {
                "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s, ddof=1)), "tail_f1_mean": float(np.nanmean(tf1s))
            }

        f1_4a, f1_4b = [], []
        for seed in SEEDS:
            X_tr, y_tr, Z_tr, X_va, y_va, _, X_te, y_te, _ = sfn(seed)
            n_cls = len(np.unique(np.concatenate([y_tr, y_te])))
            tr_cnts = {int(c): int((y_tr == c).sum()) for c in range(n_cls)}
            pa, _ = run_ts_bogc(X_tr, y_tr, Z_tr, X_va, y_va, X_te, n_cls, r_max=384, gamma=0.70, barycenter_origin=True, use_deconf=False, mode="la_only", seed=seed, device=device)
            pb, _ = run_ts_bogc(X_tr, y_tr, Z_tr, X_va, y_va, X_te, n_cls, r_max=384, gamma=0.70, barycenter_origin=True, use_deconf=True, mode="la_only", seed=seed, device=device)
            f1_4a.append(evaluate_longtail(y_te, pa, tr_cnts, many_t, few_t))
            f1_4b.append(evaluate_longtail(y_te, pb, tr_cnts, many_t, few_t))
        s4_debundled[sup_name] = {
            "S4a_BaryTemp_NoWiener": {"macro_f1_mean": float(np.mean([m["macro_f1"] for m in f1_4a])), "tail_f1_mean": float(np.mean([m["tail_f1"] for m in f1_4a]))},
            "S4b_Plus_Wiener": {"macro_f1_mean": float(np.mean([m["macro_f1"] for m in f1_4b])), "tail_f1_mean": float(np.mean([m["tail_f1"] for m in f1_4b]))},
        }

        for stg, use_cov, use_orth, q_rk in [
            ("S5_Balanced_Cosine_NoCov", False, False, 0),
            ("S6_Naive_Geodesic_Cov", True, False, 0),
            ("S7_BTS_GC_Linear_q0", True, True, 0),
            ("S8_BTS_GC_Adapter_q8", True, True, 8),
        ]:
            f1s, tf1s = [], []
            for seed in SEEDS:
                X_tr, y_tr, Z_tr, X_va, y_va, _, X_te, y_te, _ = sfn(seed)
                n_cls = len(np.unique(np.concatenate([y_tr, y_te])))
                tr_cnts = {int(c): int((y_tr == c).sum()) for c in range(n_cls)}
                cnt_arr = np.array([max(1, tr_cnts[c]) for c in range(n_cls)], dtype=np.float32)
                w = TemperedSubspaceWhitener(r_max=384, gamma=0.70, shrink=0.06, beta_nuis=0.20, barycenter_origin=True, use_deconf=True).fit(X_tr, y_tr, Z_tr)
                S_tr, S_va, S_te = w.transform(X_tr), w.transform(X_va), w.transform(X_te)
                protos, covs, _ = build_geodesic_covariances(S_tr, y_tr, n_classes=n_cls, head_min_count=max(15, int(np.percentile(cnt_arr, 55))), orthogonal_proj=use_orth)
                head, _ = fit_single_bts_mgf(S_tr, y_tr, S_va, y_va, protos, covs if use_cov else None, n_cls, rho=0.0, lam_m=0.12 if use_cov else 0.0, residual_rank=q_rk, seed=seed, device=device)
                with torch.no_grad():
                    pr = head(torch.from_numpy(S_te).float().to(device)).argmax(1).cpu().numpy()
                ev = evaluate_longtail(y_te, pr, tr_cnts, many_t, few_t)
                f1s.append(ev["macro_f1"]); tf1s.append(ev["tail_f1"])
            ablation_debundled[bname][stg] = {
                "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s, ddof=1)), "tail_f1_mean": float(np.nanmean(tf1s))
            }

    gammas = [0.0, 0.25, 0.50, 0.70, 0.85, 1.00]
    gamma_sensitivity = {"gammas": gammas}
    for gkey, (_, _, sfn, many_t, few_t) in [
        ("OpenSARShip_DeCUR", abl_specs[0]),
        ("EOC1_DOFA_L", abl_specs[1]),
        ("IP_HyperFree", abl_specs[2]),
    ]:
        g_vals = []
        for g in gammas:
            f1s = []
            for seed in SEEDS:
                X_tr, y_tr, Z_tr, X_va, y_va, _, X_te, y_te, _ = sfn(seed)
                n_cls = len(np.unique(np.concatenate([y_tr, y_te])))
                tr_cnts = {int(c): int((y_tr == c).sum()) for c in range(n_cls)}
                cnt_arr = np.array([max(1, tr_cnts[c]) for c in range(n_cls)], dtype=np.float32)
                w = TemperedSubspaceWhitener(r_max=384, gamma=g, shrink=0.06, beta_nuis=0.20, barycenter_origin=True, use_deconf=True).fit(X_tr, y_tr, Z_tr)
                S_tr, S_va, S_te = w.transform(X_tr), w.transform(X_va), w.transform(X_te)
                protos, covs, _ = build_geodesic_covariances(S_tr, y_tr, n_classes=n_cls, head_min_count=max(15, int(np.percentile(cnt_arr, 55))), orthogonal_proj=True)
                best_vf, best_pr = -1.0, None
                for rho in [0.0, 1.0]:
                    head, vf = fit_single_bts_mgf(S_tr, y_tr, S_va, y_va, protos, covs, n_cls, rho=rho, lam_m=0.12, residual_rank=0, seed=seed, device=device)
                    if vf > best_vf:
                        best_vf = vf
                        with torch.no_grad():
                            best_pr = head(torch.from_numpy(S_te).float().to(device)).argmax(1).cpu().numpy()
                f1s.append(evaluate_longtail(y_te, best_pr, tr_cnts, many_t, few_t)["macro_f1"])
            g_vals.append(round(float(np.mean(f1s)), 2))
        gamma_sensitivity[gkey] = g_vals

    post_whitening_rank = {}
    for rev_k, cfile, sfn in [
        ("OpenSARShip_LT__dofa_base", "sar_opensarship_dofa_base.npz", lambda d: make_opensarship_lt_split(d["X"], d["y"], d["Z"], 42)),
        ("OpenSARShip_LT__ssl4eo_s1", "sar_opensarship_ssl4eo_s1.npz", lambda d: make_opensarship_lt_split(d["X"], d["y"], d["Z"], 42)),
        ("OpenSARShip_LT__decur_sar", "sar_opensarship_decur_sar.npz", lambda d: make_opensarship_lt_split(d["X"], d["y"], d["Z"], 42)),
        ("MSTAR_SOC_LT__dofa_large", "sar_soc_dofa_large.npz", lambda d: make_exponential_longtail_split(d["X_train"], d["y_train"], d["Z_train"], 220, 50.0, 15, 42, preset_test=(d["X_test"], d["y_test"], d["Z_test"]))),
        ("IndianPines_LT__hyperfree_base", "hsi_indian_pines_hyperfree_base.npz", lambda d: make_natural_fraction_split(d["X"], d["y"], d["Z"], 0.10, 0.08, 42)),
        ("PaviaU_LT__hyperfree_base", "hsi_paviau_hyperfree_base.npz", lambda d: make_exponential_longtail_split(d["X"], d["y"], d["Z"], 300, 50.0, 20, 42)),
    ]:
        X_tr, y_tr, Z_tr, *_ = sfn(np.load(args.cache_dir / cfile))
        raw_d = anisotropy_diagnostics(X_tr)
        w = TemperedSubspaceWhitener(r_max=384, gamma=0.70, shrink=0.06, beta_nuis=0.20, barycenter_origin=True, use_deconf=True).fit(X_tr, y_tr, Z_tr)
        post_d = anisotropy_diagnostics(w.transform(X_tr))
        post_whitening_rank[rev_k] = {
            "raw_eff_ratio_pct": round(raw_d["effective_dim"] / raw_d["ambient_dim"] * 100.0, 2),
            "post_eff_ratio_pct": round(post_d["effective_dim"] / post_d["ambient_dim"] * 100.0, 2),
            "raw_deff": round(raw_d["effective_dim"], 1),
            "post_deff": round(post_d["effective_dim"], 1),
            "subspace_r": int(post_d["ambient_dim"]),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pairs": pairs,
        "disjoint_hsi": disj,
        "ablation_ladder": ablation_debundled,
        "ablation_debundled": ablation_debundled,
        "gamma_sensitivity": gamma_sensitivity,
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    sup_payload = {"s4_debundled": s4_debundled, "post_whitening_rank": post_whitening_rank}
    args.supplement_out.write_text(json.dumps(sup_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved benchmark results -> {args.out} & {args.supplement_out}")


if __name__ == "__main__":
    main()
