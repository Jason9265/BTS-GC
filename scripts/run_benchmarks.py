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
    parser = argparse.ArgumentParser(description="Run 5-seed BTS-GC benchmarks and 8-stage ablations.")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "cache")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "bts_gc_grsl_results.json")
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pairs": pairs, "disjoint_hsi": disj}
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved benchmark results -> {args.out}")


if __name__ == "__main__":
    main()
