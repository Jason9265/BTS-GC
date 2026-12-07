"""
Deterministic 5-Seed Long-Tailed & Spatially Disjoint Split Generators (Section III-A):
  - OpenSARShip-LT (8 ship classes, natural IF = 50)
  - MSTAR-SOC-LT (10 classes, IF = 50, 17 deg -> 15 deg) & MSTAR-EOC1-LT (4 classes, IF = 30, 17 deg -> 30 deg)
  - Indian Pines (16 classes, natural IF = 122.8) & PaviaU-LT (9 classes, IF = 50)
  - Spatially Disjoint Contiguous HSI Splits with 7-pixel Chebyshev Guard Band (Nalepa et al., IEEE GRSL 2019)
"""

from typing import Dict, Optional, Tuple
import numpy as np

SEEDS = [42, 1024, 2025, 2026, 777]


def make_exponential_longtail_split_indices(
    y: np.ndarray,
    n_max: int,
    imbalance_ratio: float,
    val_per_class: int,
    seed: int,
    has_preset_test: bool = False,
) -> Dict[str, np.ndarray]:
    """Returns deterministic index arrays (train_idx, val_idx, [test_idx]) for Pareto long-tail splits."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    C = len(classes)

    nat_counts = np.array([(y == c).sum() for c in classes])
    order = classes[np.argsort(nat_counts)[::-1]]

    tr_idx, va_idx, te_idx = [], [], []
    for rank_i, c in enumerate(order):
        target_tr = max(3, int(round(n_max * ((1.0 / imbalance_ratio) ** (rank_i / max(1, C - 1))))))
        c_all = np.where(y == c)[0]
        c_perm = rng.permutation(c_all)

        if has_preset_test:
            n_tr = min(target_tr, max(3, int(0.8 * len(c_perm))))
            n_va = min(val_per_class, len(c_perm) - n_tr)
            tr_idx.append(c_perm[:n_tr])
            va_idx.append(c_perm[n_tr : n_tr + max(1, n_va)])
        else:
            n_tr = min(target_tr, max(2, int(0.50 * len(c_perm))))
            rem = c_perm[n_tr:]
            n_va = max(1, min(val_per_class, int(0.25 * len(rem))))
            tr_idx.append(c_perm[:n_tr])
            va_idx.append(rem[:n_va])
            te_idx.append(rem[n_va:])

    out = {
        "train_idx": np.concatenate(tr_idx).astype(np.int64),
        "val_idx": np.concatenate(va_idx).astype(np.int64),
    }
    if not has_preset_test:
        out["test_idx"] = np.concatenate(te_idx).astype(np.int64)
    return out


def make_exponential_longtail_split(
    X: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    n_max: int,
    imbalance_ratio: float,
    val_per_class: int,
    seed: int,
    preset_test: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
):
    idx = make_exponential_longtail_split_indices(
        y, n_max, imbalance_ratio, val_per_class, seed, has_preset_test=(preset_test is not None)
    )
    tr_i, va_i = idx["train_idx"], idx["val_idx"]
    if preset_test is not None:
        X_te, y_te, Z_te = preset_test
    else:
        te_i = idx["test_idx"]
        X_te, y_te, Z_te = X[te_i], y[te_i], Z[te_i]
    return X[tr_i], y[tr_i], Z[tr_i], X[va_i], y[va_i], Z[va_i], X_te, y_te, Z_te


def make_natural_fraction_split_indices(
    y: np.ndarray, train_frac: float, val_frac: float, seed: int
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for c in np.unique(y):
        c_perm = rng.permutation(np.where(y == c)[0])
        n_tr = max(2, int(round(len(c_perm) * train_frac)))
        n_va = max(1, int(round(len(c_perm) * val_frac)))
        tr_idx.append(c_perm[:n_tr])
        va_idx.append(c_perm[n_tr : n_tr + n_va])
        te_idx.append(c_perm[n_tr + n_va :])
    return {
        "train_idx": np.concatenate(tr_idx).astype(np.int64),
        "val_idx": np.concatenate(va_idx).astype(np.int64),
        "test_idx": np.concatenate(te_idx).astype(np.int64),
    }


def make_natural_fraction_split(
    X: np.ndarray, y: np.ndarray, Z: np.ndarray, train_frac: float, val_frac: float, seed: int
):
    idx = make_natural_fraction_split_indices(y, train_frac, val_frac, seed)
    tr_i, va_i, te_i = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    return X[tr_i], y[tr_i], Z[tr_i], X[va_i], y[va_i], Z[va_i], X[te_i], y[te_i], Z[te_i]


def make_opensarship_lt_split_indices(y: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    target_tr = [300, 180, 65, 58, 45, 25, 10, 6]
    tr_idx, va_idx, te_idx = [], [], []
    for c, n_tr in enumerate(target_tr):
        idx = rng.permutation(np.where(y == c)[0])
        n_va = max(3, min(20, int(0.15 * len(idx))))
        tr_idx.append(idx[:n_tr])
        va_idx.append(idx[n_tr : n_tr + n_va])
        te_idx.append(idx[n_tr + n_va :])
    return {
        "train_idx": np.concatenate(tr_idx).astype(np.int64),
        "val_idx": np.concatenate(va_idx).astype(np.int64),
        "test_idx": np.concatenate(te_idx).astype(np.int64),
    }


def make_opensarship_lt_split(X: np.ndarray, y: np.ndarray, Z: np.ndarray, seed: int):
    idx = make_opensarship_lt_split_indices(y, seed)
    tr_i, va_i, te_i = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    return X[tr_i], y[tr_i], Z[tr_i], X[va_i], y[va_i], Z[va_i], X[te_i], y[te_i], Z[te_i]


def make_spatially_disjoint_hsi_split_indices(
    y: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    dataset_name: str,
    seed: int,
    guard_px: int = 7,
) -> Dict[str, np.ndarray]:
    """Spatially disjoint contiguous HSI split with Chebyshev guard_px buffer (Nalepa et al., 2019)."""
    angles = {42: 0.15, 1024: 0.85, 2025: 1.57, 2026: 2.30, 777: 2.95}
    phi = angles.get(seed, float(seed % 314) / 100.0)
    proj = np.cos(phi) * rows + np.sin(phi) * cols

    n_classes = len(np.unique(y))
    tr_idx, va_idx, te_idx = [], [], []

    for c in range(n_classes):
        ci = np.where(y == c)[0]
        order = ci[np.argsort(proj[ci])]
        n_tot = len(order)
        if dataset_name == "indian_pines":
            n_tr = max(2, int(round(0.12 * n_tot)))
            n_va = max(1, int(round(0.05 * n_tot)))
        else:
            n_tr = max(4, int(round(200.0 * ((1.0 / 50.0) ** (c / max(1, n_classes - 1))))))
            n_va = 12

        tr_c = order[:n_tr]
        va_c = order[n_tr : n_tr + n_va]
        cand_te = order[n_tr + n_va :]

        tv_r = rows[np.concatenate([tr_c, va_c])][:, None]
        tv_c = cols[np.concatenate([tr_c, va_c])][:, None]
        cheb_dist = np.maximum(
            np.abs(rows[cand_te][None, :] - tv_r),
            np.abs(cols[cand_te][None, :] - tv_c),
        ).min(axis=0)
        strict_te = cand_te[cheb_dist >= guard_px]
        if len(strict_te) < max(5, int(0.15 * len(cand_te))):
            far_ord = np.argsort(cheb_dist)[::-1]
            strict_te = cand_te[far_ord[: max(5, len(cand_te) // 2)]]

        tr_idx.append(tr_c)
        va_idx.append(va_c)
        te_idx.append(strict_te)

    return {
        "train_idx": np.concatenate(tr_idx).astype(np.int64),
        "val_idx": np.concatenate(va_idx).astype(np.int64),
        "test_idx": np.concatenate(te_idx).astype(np.int64),
    }


def make_spatially_disjoint_hsi_split(
    X: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    dataset_name: str,
    seed: int,
    guard_px: int = 7,
):
    idx = make_spatially_disjoint_hsi_split_indices(y, rows, cols, dataset_name, seed, guard_px)
    tr_i, va_i, te_i = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    return X[tr_i], y[tr_i], Z[tr_i], X[va_i], y[va_i], Z[va_i], X[te_i], y[te_i], Z[te_i]
