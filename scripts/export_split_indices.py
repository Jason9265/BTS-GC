"""
Exports Deterministic 5-Seed Train/Val/Test Split Indices (benchmark_splits_5seeds.npz + splits_manifest.json)
across all 5 benchmarks (including 7-pixel guard-band spatially disjoint HSI splits).
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bts_gc.splits import (
    SEEDS,
    make_exponential_longtail_split_indices,
    make_natural_fraction_split_indices,
    make_opensarship_lt_split_indices,
    make_spatially_disjoint_hsi_split_indices,
)
from bts_gc.extractors import get_hsi_coords


def main():
    parser = argparse.ArgumentParser(description="Export exact 5-seed split indices.")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "cache")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "splits")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    ship_y = np.load(args.cache_dir / "sar_opensarship_dofa_base.npz")["y"]
    soc_d = np.load(args.cache_dir / "sar_soc_dofa_base.npz")
    eoc1_d = np.load(args.cache_dir / "sar_eoc1_dofa_base.npz")
    ip_y = np.load(args.cache_dir / "hsi_indian_pines_hyperfree_base.npz")["y"]
    pu_y = np.load(args.cache_dir / "hsi_paviau_hyperfree_base.npz")["y"]
    ip_rows, ip_cols = get_hsi_coords("indian_pines", data_dir=args.data_dir)
    pu_rows, pu_cols = get_hsi_coords("paviau", data_dir=args.data_dir)

    npz_arrays = {
        "indian_pines_rows": ip_rows.astype(np.int32),
        "indian_pines_cols": ip_cols.astype(np.int32),
        "paviau_rows": pu_rows.astype(np.int32),
        "paviau_cols": pu_cols.astype(np.int32),
    }
    manifest = {
        "seeds": SEEDS,
        "benchmarks": {},
    }

    specs = [
        ("OpenSARShip_LT", ship_y, lambda s: make_opensarship_lt_split_indices(ship_y, s), None),
        ("MSTAR_SOC_LT", soc_d["y_train"], lambda s: make_exponential_longtail_split_indices(soc_d["y_train"], 220, 50.0, 15, s, True), int(len(soc_d["y_test"]))),
        ("MSTAR_EOC1_30deg_LT", eoc1_d["y_train"], lambda s: make_exponential_longtail_split_indices(eoc1_d["y_train"], 240, 30.0, 15, s, True), int(len(eoc1_d["y_test"]))),
        ("IndianPines_Std", ip_y, lambda s: make_natural_fraction_split_indices(ip_y, 0.10, 0.08, s), None),
        ("IndianPines_Disjoint_Guard7px", ip_y, lambda s: make_spatially_disjoint_hsi_split_indices(ip_y, ip_rows, ip_cols, "indian_pines", s, 7), None),
        ("PaviaU_Std_LT", pu_y, lambda s: make_exponential_longtail_split_indices(pu_y, 250, 50.0, 20, s, False), None),
        ("PaviaU_Disjoint_Guard7px", pu_y, lambda s: make_spatially_disjoint_hsi_split_indices(pu_y, pu_rows, pu_cols, "paviau", s, 7), None),
    ]

    for bname, y_pool, fn, preset_te_len in specs:
        seed_rec = {}
        for seed in SEEDS:
            idx_map = fn(seed)
            for k, arr in idx_map.items():
                npz_arrays[f"{bname}__seed{seed}__{k}"] = arr.astype(np.int32)
            tr_c = [int((y_pool[idx_map["train_idx"]] == c).sum()) for c in np.unique(y_pool)]
            seed_rec[str(seed)] = {
                "n_train": int(len(idx_map["train_idx"])),
                "n_val": int(len(idx_map["val_idx"])),
                "n_test": preset_te_len if preset_te_len is not None else int(len(idx_map["test_idx"])),
                "train_class_counts": tr_c,
                "imbalance_factor": round(max(tr_c) / max(1, min(tr_c)), 2),
            }
        manifest["benchmarks"][bname] = seed_rec

    npz_path = args.out_dir / "benchmark_splits_5seeds.npz"
    json_path = args.out_dir / "splits_manifest.json"
    np.savez_compressed(npz_path, **npz_arrays)
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[SAVED] {npz_path} ({npz_path.stat().st_size / 1024:.1f} KB)")
    print(f"[SAVED] {json_path} ({json_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
